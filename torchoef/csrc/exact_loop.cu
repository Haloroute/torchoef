#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef USE_CUDA
#define USE_CUDA 1
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <type_traits>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/shim_utils.h>

namespace {

#define EXACT_LOOP_CUDA_CHECK(expr)                                               \
    do {                                                                          \
        const cudaError_t _cuda_err = (expr);                                     \
        STD_TORCH_CHECK(                                                          \
            _cuda_err == cudaSuccess,                                             \
            "CUDA error: ",                                                       \
            cudaGetErrorString(_cuda_err)                                         \
        );                                                                        \
    } while (0)

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ float el_bf16_bits_to_float(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

__device__ __forceinline__ uint16_t el_float_to_bf16_bits_rn(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    const uint32_t rounding_bias = 0x7fffU + ((u >> 16) & 1U);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}
#endif

// Tile configuration per dtype:
// kTileT = 8 gives 100% DRAM sector coalescing (32B/row for fp32, 64B/row for fp64)
// with tiny per-warp shared memory so 4-warp blocks achieve 28-32 warps/SM (87.5%-100% occupancy).
template <typename scalar_t>
struct ExactLoopTraits;

template <>
struct ExactLoopTraits<__half> {
    using acc_t = float;
    static constexpr int kTileT = 8;
    static constexpr int kScalarPad = 10; // 20B = 5 words -> gcd(5, 32) = 1
    static constexpr int kAccPad = 9;     // 36B = 9 words -> gcd(9, 32) = 1
    static constexpr int kFlagPad = 12;   // 12B = 3 words -> gcd(3, 32) = 1
};

template <>
struct ExactLoopTraits<__nv_bfloat16> {
    using acc_t = float;
    static constexpr int kTileT = 8;
    static constexpr int kScalarPad = 10;
    static constexpr int kAccPad = 9;
    static constexpr int kFlagPad = 12;
};

template <>
struct ExactLoopTraits<float> {
    using acc_t = float;
    static constexpr int kTileT = 8;
    static constexpr int kScalarPad = 9;  // 36B = 9 words -> gcd(9, 32) = 1
    static constexpr int kAccPad = 9;
    static constexpr int kFlagPad = 12;   // 12B = 3 words -> gcd(3, 32) = 1
};

template <>
struct ExactLoopTraits<double> {
    using acc_t = double;
    static constexpr int kTileT = 8;
    static constexpr int kScalarPad = 9;
    static constexpr int kAccPad = 9;
    static constexpr int kFlagPad = 12;
};

template <typename scalar_t>
using AccType = typename ExactLoopTraits<scalar_t>::acc_t;

template <typename scalar_t>
__device__ __forceinline__ AccType<scalar_t> to_acc(scalar_t x);

template <>
__device__ __forceinline__ float to_acc<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ double to_acc<double>(double x) {
    return x;
}

template <>
__device__ __forceinline__ float to_acc<__half>(__half x) {
    return __half2float(x);
}

template <>
__device__ __forceinline__ float to_acc<__nv_bfloat16>(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat162float(x);
#else
    uint16_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return el_bf16_bits_to_float(bits);
#endif
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t from_acc(AccType<scalar_t> x);

template <>
__device__ __forceinline__ float from_acc<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ double from_acc<double>(double x) {
    return x;
}

template <>
__device__ __forceinline__ __half from_acc<__half>(float x) {
    return __float2half_rn(x);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_acc<__nv_bfloat16>(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __float2bfloat16_rn(x);
#else
    const uint16_t bits = el_float_to_bf16_bits_rn(x);
    __nv_bfloat16 out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

// Fast math helpers:
// - For float32: explicit fmaf() and __fdividef() (matching Triton's fma.rn.f32 + div.full.f32,
//   cutting serial recurrence latency by >2x even when compiled with --fmad=false).
// - For float64: IEEE fma() and exact division/sqrt so float64 gradcheck stays exact to ~1e-12.
template <typename acc_t>
__device__ __forceinline__ acc_t acc_fma(acc_t a, acc_t b, acc_t c);

template <>
__device__ __forceinline__ float acc_fma<float>(float a, float b, float c) {
    return fmaf(a, b, c);
}

template <>
__device__ __forceinline__ double acc_fma<double>(double a, double b, double c) {
    return fma(a, b, c);
}

template <typename acc_t>
__device__ __forceinline__ acc_t acc_div(acc_t a, acc_t b);

template <>
__device__ __forceinline__ float acc_div<float>(float a, float b) {
    return __fdividef(a, b);
}

template <>
__device__ __forceinline__ double acc_div<double>(double a, double b) {
    return a / b;
}

template <typename acc_t>
__device__ __forceinline__ acc_t acc_hypot(acc_t v, acc_t eps, acc_t eps_sq);

template <>
__device__ __forceinline__ float acc_hypot<float>(float v, float eps, float eps_sq) {
    const float av = fabsf(v);
    if (av < 1e18f && eps >= 1e-18f && eps < 1e18f) {
        return sqrtf(fmaf(v, v, eps_sq));
    }
    const float mx = fmaxf(av, eps);
    const float mn = fminf(av, eps);
    const float r = __fdividef(mn, mx);
    return mx * sqrtf(fmaf(r, r, 1.0f));
}

template <>
__device__ __forceinline__ double acc_hypot<double>(double v, double eps, double eps_sq) {
    const double av = fabs(v);
    if (av < 1e150 && eps >= 1e-150 && eps < 1e150) {
        return sqrt(fma(v, v, eps_sq));
    }
    const double mx = fmax(av, eps);
    const double mn = fmin(av, eps);
    const double r = mn / mx;
    return mx * sqrt(fma(r, r, 1.0));
}

template <typename acc_t>
__device__ __forceinline__ acc_t two_pi_const();

template <>
__device__ __forceinline__ float two_pi_const<float>() {
    return 6.283185307179586476925286766559f;
}

template <>
__device__ __forceinline__ double two_pi_const<double>() {
    return 6.283185307179586476925286766559;
}

// Single-tile transpose buffer per warp for Forward:
//   float:  1,152 B/warp -> 4 warps = 4,608 B/block -> 32 warps/SM (100% occupancy!)
//   half/bf16: 1,152 B/warp (union of scalar_t[32][10] (640B) and float[32][9] (1152B))
//   double: 2,304 B/warp -> 4 warps = 9,216 B/block -> 28 warps/SM (87.5% occupancy!)
template <typename scalar_t>
union WarpFwdBuf {
    static constexpr int kSP = ExactLoopTraits<scalar_t>::kScalarPad;
    static constexpr int kAP = ExactLoopTraits<scalar_t>::kAccPad;
    static constexpr int kFP = ExactLoopTraits<scalar_t>::kFlagPad;
    scalar_t          s[32][kSP];
    AccType<scalar_t> v[32][kAP];
    uint8_t           f[32][kFP];
};

// Two-tile transpose buffer per warp for Backward:
//   float:     2,304 B/warp -> 4 warps = 9,216 B/block -> 28 warps/SM (87.5% occupancy!)
//   half/bf16: 1,792 B/warp -> 4 warps = 7,168 B/block -> 32 warps/SM (100% occupancy!)
//   double:    4,608 B/warp -> 4 warps = 18,432 B/block
template <typename scalar_t>
struct WarpBwdBuf {
    static constexpr int kSP = ExactLoopTraits<scalar_t>::kScalarPad;
    static constexpr int kAP = ExactLoopTraits<scalar_t>::kAccPad;
    static constexpr int kFP = ExactLoopTraits<scalar_t>::kFlagPad;
    scalar_t a[32][kSP];
    union {
        scalar_t          s[32][kSP];
        AccType<scalar_t> v[32][kAP];
        uint8_t           f[32][kFP];
    } b;
};

// Coalesced warp-cooperative load of a 32 x 8 tile of `T` into `smem[32][kPad]`,
// using 128-bit vectorized loads for float (float4) and double (double2) when aligned.
template <typename T, int kPad>
__device__ __forceinline__ void coop_load_tile8(
    T (&dst)[32][kPad],
    const T* __restrict__ src,
    int64_t s_base,
    int64_t num_seqs,
    int64_t T_len,
    int64_t t0,
    int tile_len,
    bool full_warp,
    bool full_tile,
    bool vec_aligned,
    int lane
) {
    if (full_warp && full_tile && vec_aligned) {
        if constexpr (sizeof(T) == 4) {
            // 16 pairs of 2 threads; each thread loads 1 float4 (16B) -> 32B/row = 1 full sector.
            const int pair = lane >> 1;
            const int half = lane & 1;
            const int col4 = half * 4;
            #pragma unroll
            for (int r_base = 0; r_base < 32; r_base += 16) {
                const int r = r_base + pair;
                const float4 v = *reinterpret_cast<const float4*>(src + (s_base + r) * T_len + t0 + col4);
                dst[r][col4 + 0] = v.x;
                dst[r][col4 + 1] = v.y;
                dst[r][col4 + 2] = v.z;
                dst[r][col4 + 3] = v.w;
            }
            return;
        } else if constexpr (sizeof(T) == 8) {
            // 8 quads of 4 threads; each thread loads 1 double2 (16B) -> 64B/row = 2 full sectors.
            const int quad = lane >> 2;
            const int q = lane & 3;
            const int col2 = q * 2;
            #pragma unroll
            for (int r_base = 0; r_base < 32; r_base += 8) {
                const int r = r_base + quad;
                const double2 v = *reinterpret_cast<const double2*>(src + (s_base + r) * T_len + t0 + col2);
                dst[r][col2 + 0] = v.x;
                dst[r][col2 + 1] = v.y;
            }
            return;
        } else if constexpr (sizeof(T) == 2) {
            // 8 quads of 4 threads; each thread loads uint32_t (2 half/bf16 = 4B) -> 16B/row.
            const int quad = lane >> 2;
            const int q = lane & 3;
            const int col2 = q * 2;
            #pragma unroll
            for (int r_base = 0; r_base < 32; r_base += 8) {
                const int r = r_base + quad;
                const uint32_t raw = *reinterpret_cast<const uint32_t*>(src + (s_base + r) * T_len + t0 + col2);
                T tmp[2];
                std::memcpy(tmp, &raw, sizeof(raw));
                dst[r][col2 + 0] = tmp[0];
                dst[r][col2 + 1] = tmp[1];
            }
            return;
        }
    }

    const int grp = lane >> 3;
    const int col = lane & 7;
    const int64_t t_col = t0 + col;
    if (full_warp && full_tile) {
        #pragma unroll
        for (int r_base = 0; r_base < 32; r_base += 4) {
            const int r = r_base + grp;
            dst[r][col] = src[(s_base + r) * T_len + t_col];
        }
    } else {
        const bool col_ok = (col < tile_len);
        #pragma unroll
        for (int r_base = 0; r_base < 32; r_base += 4) {
            const int r = r_base + grp;
            const int64_t row_s = s_base + r;
            if (row_s < num_seqs && col_ok) {
                dst[r][col] = src[row_s * T_len + t_col];
            }
        }
    }
}

template <typename T, int kPad>
__device__ __forceinline__ void coop_store_tile8(
    T* __restrict__ dst,
    const T (&src)[32][kPad],
    int64_t s_base,
    int64_t num_seqs,
    int64_t T_len,
    int64_t t0,
    int tile_len,
    bool full_warp,
    bool full_tile,
    bool vec_aligned,
    int lane
) {
    if (full_warp && full_tile && vec_aligned) {
        if constexpr (sizeof(T) == 4) {
            const int pair = lane >> 1;
            const int half = lane & 1;
            const int col4 = half * 4;
            #pragma unroll
            for (int r_base = 0; r_base < 32; r_base += 16) {
                const int r = r_base + pair;
                float4 v;
                v.x = src[r][col4 + 0];
                v.y = src[r][col4 + 1];
                v.z = src[r][col4 + 2];
                v.w = src[r][col4 + 3];
                *reinterpret_cast<float4*>(dst + (s_base + r) * T_len + t0 + col4) = v;
            }
            return;
        } else if constexpr (sizeof(T) == 8) {
            const int quad = lane >> 2;
            const int q = lane & 3;
            const int col2 = q * 2;
            #pragma unroll
            for (int r_base = 0; r_base < 32; r_base += 8) {
                const int r = r_base + quad;
                double2 v;
                v.x = src[r][col2 + 0];
                v.y = src[r][col2 + 1];
                *reinterpret_cast<double2*>(dst + (s_base + r) * T_len + t0 + col2) = v;
            }
            return;
        } else if constexpr (sizeof(T) == 2) {
            const int quad = lane >> 2;
            const int q = lane & 3;
            const int col2 = q * 2;
            #pragma unroll
            for (int r_base = 0; r_base < 32; r_base += 8) {
                const int r = r_base + quad;
                T tmp[2] = {src[r][col2 + 0], src[r][col2 + 1]};
                uint32_t raw;
                std::memcpy(&raw, tmp, sizeof(raw));
                *reinterpret_cast<uint32_t*>(dst + (s_base + r) * T_len + t0 + col2) = raw;
            }
            return;
        }
    }

    const int grp = lane >> 3;
    const int col = lane & 7;
    const int64_t t_col = t0 + col;
    if (full_warp && full_tile) {
        #pragma unroll
        for (int r_base = 0; r_base < 32; r_base += 4) {
            const int r = r_base + grp;
            dst[(s_base + r) * T_len + t_col] = src[r][col];
        }
    } else {
        const bool col_ok = (col < tile_len);
        #pragma unroll
        for (int r_base = 0; r_base < 32; r_base += 4) {
            const int r = r_base + grp;
            const int64_t row_s = s_base + r;
            if (row_s < num_seqs && col_ok) {
                dst[row_s * T_len + t_col] = src[r][col];
            }
        }
    }
}

// Single forward recurrence step (branchless for fp32/fp16/bf16, exact math for all dtypes).
template <typename acc_t>
__device__ __forceinline__ void step_forward(
    acc_t& x_hat,
    acc_t& v_hat,
    acc_t x_t,
    acc_t ad,
    acc_t inv_dt,
    acc_t two_pi_dt,
    bool is_f,
    bool is_u,
    acc_t f_min_c,
    acc_t beta_c,
    acc_t eps,
    acc_t eps_sq
) {
    if (is_f) {
        x_hat = x_t;
    } else if (is_u) {
        const acc_t v_raw = (x_t - x_hat) * inv_dt;
        v_hat = acc_fma(ad, v_raw - v_hat, v_hat);
        const acc_t h = acc_hypot(v_hat, eps, eps_sq);
        const acc_t f_c = acc_fma(beta_c, h, f_min_c);
        const acc_t u_x = f_c * two_pi_dt;
        const acc_t alpha_x = acc_div(u_x, static_cast<acc_t>(1) + u_x);
        x_hat = acc_fma(alpha_x, x_t - x_hat, x_hat);
    }
}

// Mask broadcast modes:
//   0: All 3D (M_first == C && M_update == C && M_dt == C)
//   1: All 2D broadcast, non-uniform within warp (M == 1 && C % 32 != 0)
//   2: General mixed broadcast
//   3: All 2D broadcast, warp-uniform (M == 1 && C % 32 == 0) — separate kernel for zero register spills!
template <typename scalar_t, int kMaskMode, int kWarpsPerBlock, bool kSaveVHat>
__global__ void __launch_bounds__(
    kWarpsPerBlock * 32,
    (kWarpsPerBlock == 4
        ? (sizeof(scalar_t) == 8 ? 4 : (kSaveVHat ? 6 : 8))
        : 16)
)
exact_loop_forward_kernel(
    const scalar_t* __restrict__ x_clean,
    const uint8_t* __restrict__ i_first,
    const uint8_t* __restrict__ i_update,
    const scalar_t* __restrict__ delta_t,
    const scalar_t* __restrict__ alpha_d,
    const scalar_t* __restrict__ f_min,
    const scalar_t* __restrict__ beta,
    scalar_t* __restrict__ x_hat_out,
    AccType<scalar_t>* __restrict__ v_hat_out,
    const int64_t num_seqs,
    const int64_t C,
    const int64_t T,
    const int64_t M_first,
    const int64_t M_update,
    const int64_t M_dt,
    const AccType<scalar_t> eps,
    const bool vec_aligned_s,
    const bool vec_aligned_v
) {
    using Traits = ExactLoopTraits<scalar_t>;
    using acc_t = typename Traits::acc_t;
    constexpr int kTileT = Traits::kTileT;

    __shared__ WarpFwdBuf<scalar_t> block_smem[kWarpsPerBlock];

    const int warp_id = (kWarpsPerBlock == 1) ? 0 : static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int grp = lane >> 3;
    const int col = lane & 7;

    const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
    const int64_t s_base = global_warp * 32;
    if (s_base >= num_seqs) {
        return;
    }

    WarpFwdBuf<scalar_t>& ws = block_smem[warp_id];

    const int64_t s_mine = s_base + lane;
    const bool valid_mine = (s_mine < num_seqs);
    const bool full_warp = (s_base + 32 <= num_seqs);

    const int64_t my_n = valid_mine ? (s_mine / C) : 0;
    const int64_t my_c = valid_mine ? (s_mine - my_n * C) : 0;

    const acc_t f_min_c = valid_mine ? to_acc(f_min[my_c]) : static_cast<acc_t>(0);
    const acc_t beta_c = valid_mine ? to_acc(beta[my_c]) : static_cast<acc_t>(0);
    const acc_t kTwoPi = two_pi_const<acc_t>();
    const acc_t eps_sq = eps * eps;

    acc_t x_hat = static_cast<acc_t>(0);
    acc_t v_hat = static_cast<acc_t>(0);

    // Dedicated warp-uniform path (kMaskMode == 3: M == 1 && C % 32 == 0)
    if constexpr (kMaskMode == 3) {
        const int64_t uniform_off = (s_base / C) * T;
        for (int64_t t0 = 0; t0 < T; t0 += kTileT) {
            if (t0 > 0) {
                __syncwarp();
            }
            const int tile_len = static_cast<int>((T - t0 < kTileT) ? (T - t0) : kTileT);
            const bool full_tile = (tile_len == kTileT);

            const bool in_tile = (lane < tile_len);
            const acc_t dt_lane = in_tile ? to_acc(delta_t[uniform_off + t0 + lane]) : static_cast<acc_t>(1);
            const acc_t inv_dt_lane = acc_div(static_cast<acc_t>(1), dt_lane);
            const acc_t two_pi_dt_lane = kTwoPi * dt_lane;
            const uint32_t first_bits = __ballot_sync(0xffffffff, in_tile && (i_first[uniform_off + t0 + lane] != 0));
            const uint32_t update_bits = __ballot_sync(0xffffffff, in_tile && (i_update[uniform_off + t0 + lane] != 0));

            coop_load_tile8(ws.s, x_clean, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
            __syncwarp();
            scalar_t x_reg[kTileT];
            #pragma unroll
            for (int k = 0; k < kTileT; ++k) {
                x_reg[k] = ws.s[lane][k];
            }
            __syncwarp();

            coop_load_tile8(ws.s, alpha_d, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
            __syncwarp();
            scalar_t ad_reg[kTileT];
            #pragma unroll
            for (int k = 0; k < kTileT; ++k) {
                ad_reg[k] = ws.s[lane][k];
            }

            acc_t v_reg[kSaveVHat ? kTileT : 1];
            #pragma unroll
            for (int k = 0; k < kTileT; ++k) {
                const acc_t inv_dt = __shfl_sync(0xffffffff, inv_dt_lane, k);
                const acc_t two_pi_dt = __shfl_sync(0xffffffff, two_pi_dt_lane, k);
                if (k < tile_len && valid_mine) {
                    step_forward(
                        x_hat, v_hat,
                        to_acc(x_reg[k]), to_acc(ad_reg[k]),
                        inv_dt, two_pi_dt,
                        ((first_bits >> k) & 1u) != 0,
                        ((update_bits >> k) & 1u) != 0,
                        f_min_c, beta_c, eps, eps_sq
                    );
                    x_reg[k] = from_acc<scalar_t>(x_hat);
                    if constexpr (kSaveVHat) {
                        v_reg[k] = v_hat;
                    }
                }
            }

            __syncwarp();
            #pragma unroll
            for (int k = 0; k < kTileT; ++k) {
                ws.s[lane][k] = x_reg[k];
            }
            __syncwarp();
            coop_store_tile8(x_hat_out, ws.s, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);

            if constexpr (kSaveVHat) {
                __syncwarp();
                #pragma unroll
                for (int k = 0; k < kTileT; ++k) {
                    ws.v[lane][k] = v_reg[k];
                }
                __syncwarp();
                coop_store_tile8(v_hat_out, ws.v, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_v, lane);
            }
        }
        return;
    }

    // General path (kMaskMode == 0: 3D mask, kMaskMode == 1: non-uniform 2D mask, kMaskMode == 2: mixed)
    const int64_t my_off_n = valid_mine ? (my_n * T) : 0;
    const int64_t my_off_f = (kMaskMode == 2 && valid_mine) ? ((M_first == 1 ? my_n : s_mine) * T) : 0;
    const int64_t my_off_u = (kMaskMode == 2 && valid_mine) ? ((M_update == 1 ? my_n : s_mine) * T) : 0;
    const int64_t my_off_d = (kMaskMode == 2 && valid_mine) ? ((M_dt == 1 ? my_n : s_mine) * T) : 0;

    for (int64_t t0 = 0; t0 < T; t0 += kTileT) {
        if (t0 > 0) {
            __syncwarp();
        }
        const int tile_len = static_cast<int>((T - t0 < kTileT) ? (T - t0) : kTileT);
        const bool full_tile = (tile_len == kTileT);
        const bool col_ok = (col < tile_len);
        const int64_t t_col = t0 + col;

        // 1. Load x_clean -> registers
        coop_load_tile8(ws.s, x_clean, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
        __syncwarp();
        scalar_t x_reg[kTileT];
        #pragma unroll
        for (int k = 0; k < kTileT; ++k) {
            x_reg[k] = ws.s[lane][k];
        }
        __syncwarp();

        // 2. Load alpha_d -> registers
        coop_load_tile8(ws.s, alpha_d, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
        __syncwarp();
        scalar_t ad_reg[kTileT];
        #pragma unroll
        for (int k = 0; k < kTileT; ++k) {
            ad_reg[k] = ws.s[lane][k];
        }
        __syncwarp();

        // 3. Load delta_t -> registers (precompute inv_dt outside recurrence!)
        if constexpr (kMaskMode == 0) {
            coop_load_tile8(ws.s, delta_t, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
        } else {
            #pragma unroll
            for (int r_base = 0; r_base < 32; r_base += 4) {
                const int r = r_base + grp;
                const int64_t row_s = s_base + r;
                const int64_t off_d = __shfl_sync(0xffffffff, (kMaskMode == 1 ? my_off_n : my_off_d), r);
                if (row_s < num_seqs && col_ok) {
                    ws.s[r][col] = delta_t[off_d + t_col];
                }
            }
        }
        __syncwarp();
        scalar_t dt_reg[kTileT];
        #pragma unroll
        for (int k = 0; k < kTileT; ++k) {
            dt_reg[k] = ws.s[lane][k];
        }
        __syncwarp();

        // 4. Load packed flags -> single uint32_t register
        #pragma unroll
        for (int r_base = 0; r_base < 32; r_base += 4) {
            const int r = r_base + grp;
            const int64_t row_s = s_base + r;
            int64_t off_f = 0, off_u = 0;
            if constexpr (kMaskMode == 1) {
                off_f = __shfl_sync(0xffffffff, my_off_n, r);
            } else if constexpr (kMaskMode == 2) {
                off_f = __shfl_sync(0xffffffff, my_off_f, r);
                off_u = __shfl_sync(0xffffffff, my_off_u, r);
            }
            if (row_s < num_seqs && col_ok) {
                if constexpr (kMaskMode == 0) {
                    const int64_t idx = row_s * T + t_col;
                    ws.f[r][col] = (i_first[idx] != 0 ? 1u : 0u) | (i_update[idx] != 0 ? 2u : 0u);
                } else if constexpr (kMaskMode == 1) {
                    const int64_t idx = off_f + t_col;
                    ws.f[r][col] = (i_first[idx] != 0 ? 1u : 0u) | (i_update[idx] != 0 ? 2u : 0u);
                } else {
                    ws.f[r][col] = (i_first[off_f + t_col] != 0 ? 1u : 0u) | (i_update[off_u + t_col] != 0 ? 2u : 0u);
                }
            }
        }
        __syncwarp();
        uint32_t fl_mask = 0;
        if (valid_mine) {
            #pragma unroll
            for (int k = 0; k < kTileT; ++k) {
                if (k < tile_len) {
                    fl_mask |= (static_cast<uint32_t>(ws.f[lane][k]) << (2 * k));
                }
            }
        }

        // 5. Compute 8 timesteps in registers
        acc_t v_reg[kSaveVHat ? kTileT : 1];
        if (valid_mine) {
            #pragma unroll
            for (int k = 0; k < kTileT; ++k) {
                if (k < tile_len) {
                    const uint32_t fl = (fl_mask >> (2 * k)) & 3u;
                    const acc_t dt = to_acc(dt_reg[k]);
                    step_forward(
                        x_hat, v_hat,
                        to_acc(x_reg[k]), to_acc(ad_reg[k]),
                        acc_div(static_cast<acc_t>(1), dt), kTwoPi * dt,
                        (fl & 1u) != 0,
                        (fl & 2u) != 0,
                        f_min_c, beta_c, eps, eps_sq
                    );
                    x_reg[k] = from_acc<scalar_t>(x_hat);
                    if constexpr (kSaveVHat) {
                        v_reg[k] = v_hat;
                    }
                }
            }
        }

        // 6. Store x_hat_out (and v_hat_out if training)
        __syncwarp();
        #pragma unroll
        for (int k = 0; k < kTileT; ++k) {
            ws.s[lane][k] = x_reg[k];
        }
        __syncwarp();
        coop_store_tile8(x_hat_out, ws.s, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);

        if constexpr (kSaveVHat) {
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < kTileT; ++k) {
                ws.v[lane][k] = v_reg[k];
            }
            __syncwarp();
            coop_store_tile8(v_hat_out, ws.v, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_v, lane);
        }
    }
}

template <typename acc_t>
__device__ __forceinline__ void step_backward(
    acc_t& adj_x,
    acc_t& adj_v,
    acc_t& acc_f_min,
    acc_t& acc_beta,
    acc_t& d_x,
    acc_t& d_ad,
    acc_t grad_out,
    acc_t x_t,
    acc_t ad,
    acc_t inv_dt,
    acc_t two_pi_dt,
    acc_t x_prev,
    acc_t v_curr,
    acc_t v_prev,
    bool is_f,
    bool is_u,
    acc_t f_min_c,
    acc_t beta_c,
    acc_t eps,
    acc_t eps_sq
) {
    const acc_t g_x = adj_x + grad_out;
    const acc_t g_v = adj_v;
    d_x = static_cast<acc_t>(0);
    d_ad = static_cast<acc_t>(0);

    if (is_f) {
        d_x = g_x;
        adj_x = static_cast<acc_t>(0);
        adj_v = g_v;
    } else if (is_u) {
        const acc_t h = acc_hypot(v_curr, eps, eps_sq);
        const acc_t f_c = acc_fma(beta_c, h, f_min_c);
        const acc_t u_x = f_c * two_pi_dt;
        const acc_t inv_1pux = acc_div(static_cast<acc_t>(1), static_cast<acc_t>(1) + u_x);
        const acc_t alpha_x = u_x * inv_1pux;

        const acc_t dx_diff = x_t - x_prev;
        const acc_t d_alpha_x = g_x * dx_diff;
        const acc_t d_x_direct = g_x * alpha_x;
        const acc_t d_x_prev_direct = g_x - d_x_direct;
        const acc_t d_f_c = (d_alpha_x * inv_1pux) * (inv_1pux * two_pi_dt);

        acc_f_min += d_f_c;
        acc_beta = acc_fma(d_f_c, h, acc_beta);

        const acc_t g_v_total = acc_fma(d_f_c * beta_c, acc_div(v_curr, h), g_v);
        const acc_t v_raw = dx_diff * inv_dt;
        d_ad = g_v_total * (v_raw - v_prev);

        const acc_t d_x_from_v = (g_v_total * ad) * inv_dt;
        d_x = d_x_direct + d_x_from_v;
        adj_x = d_x_prev_direct - d_x_from_v;
        adj_v = g_v_total * (static_cast<acc_t>(1) - ad);
    } else {
        adj_x = g_x;
        adj_v = g_v;
    }
}

template <typename scalar_t, int kMaskMode, int kWarpsPerBlock>
__global__ void __launch_bounds__(
    kWarpsPerBlock * 32,
    (kWarpsPerBlock == 4 ? (sizeof(scalar_t) == 8 ? 4 : 6) : 16)
)
exact_loop_backward_kernel(
    const scalar_t* __restrict__ x_clean,
    const uint8_t* __restrict__ i_first,
    const uint8_t* __restrict__ i_update,
    const scalar_t* __restrict__ delta_t,
    const scalar_t* __restrict__ alpha_d,
    const scalar_t* __restrict__ f_min,
    const scalar_t* __restrict__ beta,
    const scalar_t* __restrict__ x_hat_out,
    const AccType<scalar_t>* __restrict__ v_hat_out,
    const scalar_t* __restrict__ grad_output,
    scalar_t* __restrict__ d_x_clean,
    scalar_t* __restrict__ d_alpha_d,
    AccType<scalar_t>* __restrict__ d_f_min_nc,
    AccType<scalar_t>* __restrict__ d_beta_nc,
    const int64_t num_seqs,
    const int64_t C,
    const int64_t T,
    const int64_t M_first,
    const int64_t M_update,
    const int64_t M_dt,
    const AccType<scalar_t> eps,
    const bool vec_aligned_s,
    const bool vec_aligned_v
) {
    using Traits = ExactLoopTraits<scalar_t>;
    using acc_t = typename Traits::acc_t;
    constexpr int kTileT = Traits::kTileT;

    __shared__ WarpBwdBuf<scalar_t> block_smem[kWarpsPerBlock];

    const int warp_id = (kWarpsPerBlock == 1) ? 0 : static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int grp = lane >> 3;
    const int col = lane & 7;

    const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
    const int64_t s_base = global_warp * 32;
    if (s_base >= num_seqs) {
        return;
    }

    WarpBwdBuf<scalar_t>& ws = block_smem[warp_id];

    const int64_t s_mine = s_base + lane;
    const bool valid_mine = (s_mine < num_seqs);
    const bool full_warp = (s_base + 32 <= num_seqs);

    const int64_t my_n = valid_mine ? (s_mine / C) : 0;
    const int64_t my_c = valid_mine ? (s_mine - my_n * C) : 0;

    const acc_t f_min_c = valid_mine ? to_acc(f_min[my_c]) : static_cast<acc_t>(0);
    const acc_t beta_c = valid_mine ? to_acc(beta[my_c]) : static_cast<acc_t>(0);
    const acc_t kTwoPi = two_pi_const<acc_t>();
    const acc_t eps_sq = eps * eps;

    acc_t adj_x = static_cast<acc_t>(0);
    acc_t adj_v = static_cast<acc_t>(0);
    acc_t acc_f_min = static_cast<acc_t>(0);
    acc_t acc_beta = static_cast<acc_t>(0);
    // Carry v_hat_out[t0 + tile_len - 1] across tiles so v_hat_out is loaded shifted -1
    // (100% coalesced, zero uncoalesced boundary loads per tile!).
    acc_t v_carry = valid_mine ? v_hat_out[s_mine * T + (T - 1)] : static_cast<acc_t>(0);

    const int64_t last_t0 = ((T - 1) / kTileT) * kTileT;

    // Dedicated warp-uniform path (kMaskMode == 3: M == 1 && C % 32 == 0) — separate kernel for zero spills!
    if constexpr (kMaskMode == 3) {
        const int64_t uniform_off = (s_base / C) * T;
        for (int64_t t0 = last_t0; t0 >= 0; t0 -= kTileT) {
            if (t0 < last_t0) {
                __syncwarp();
            }
            const int tile_len = static_cast<int>((T - t0 < kTileT) ? (T - t0) : kTileT);
            const bool full_tile = (tile_len == kTileT);
            const bool col_ok = (col < tile_len);
            const int64_t t_col = t0 + col;

            const bool in_tile = (lane < tile_len);
            const acc_t dt_lane = in_tile ? to_acc(delta_t[uniform_off + t0 + lane]) : static_cast<acc_t>(1);
            const acc_t inv_dt_lane = acc_div(static_cast<acc_t>(1), dt_lane);
            const acc_t two_pi_dt_lane = kTwoPi * dt_lane;
            const uint32_t first_bits = __ballot_sync(0xffffffff, in_tile && (i_first[uniform_off + t0 + lane] != 0));
            const uint32_t update_bits = __ballot_sync(0xffffffff, in_tile && (i_update[uniform_off + t0 + lane] != 0));

            // Phase 1: x_clean -> a, alpha_d -> b.s
            coop_load_tile8(ws.a, x_clean, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
            coop_load_tile8(ws.b.s, alpha_d, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
            __syncwarp();
            scalar_t x_reg[kTileT];
            scalar_t ad_reg[kTileT];
            #pragma unroll
            for (int k = 0; k < kTileT; ++k) {
                x_reg[k] = ws.a[lane][k];
                ad_reg[k] = ws.b.s[lane][k];
            }
            __syncwarp();

            // Phase 2: grad_output -> a
            coop_load_tile8(ws.a, grad_output, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
            __syncwarp();
            scalar_t go_reg[kTileT];
            #pragma unroll
            for (int k = 0; k < kTileT; ++k) {
                go_reg[k] = ws.a[lane][k];
            }
            __syncwarp();

            // Phase 3: x_hat_out & v_hat_out shifted -1 -> a, b.v (100% coalesced!)
            const int64_t t_prev = t_col - 1;
            if (full_warp && full_tile && t0 > 0) {
                #pragma unroll
                for (int r_base = 0; r_base < 32; r_base += 4) {
                    const int r = r_base + grp;
                    const int64_t idx = (s_base + r) * T + t_prev;
                    ws.a[r][col] = x_hat_out[idx];
                    ws.b.v[r][col] = v_hat_out[idx];
                }
            } else {
                #pragma unroll
                for (int r_base = 0; r_base < 32; r_base += 4) {
                    const int r = r_base + grp;
                    const int64_t row_s = s_base + r;
                    if (row_s < num_seqs && col_ok) {
                        if (t_prev >= 0) {
                            const int64_t idx = row_s * T + t_prev;
                            ws.a[r][col] = x_hat_out[idx];
                            ws.b.v[r][col] = v_hat_out[idx];
                        } else {
                            ws.a[r][col] = from_acc<scalar_t>(static_cast<acc_t>(0));
                            ws.b.v[r][col] = static_cast<acc_t>(0);
                        }
                    }
                }
            }
            __syncwarp();

            // Phase 4: reverse recurrence (overwrite ws.a with d_alpha_d, go_reg with d_x_clean)
            #pragma unroll
            for (int k = kTileT - 1; k >= 0; --k) {
                const acc_t inv_dt = __shfl_sync(0xffffffff, inv_dt_lane, k);
                const acc_t two_pi_dt = __shfl_sync(0xffffffff, two_pi_dt_lane, k);
                if (k < tile_len && valid_mine) {
                    const acc_t v_prev = ws.b.v[lane][k];
                    const acc_t v_curr = (k == tile_len - 1) ? v_carry : ws.b.v[lane][k + 1];
                    acc_t d_x, d_ad;
                    step_backward(
                        adj_x, adj_v, acc_f_min, acc_beta, d_x, d_ad,
                        to_acc(go_reg[k]), to_acc(x_reg[k]), to_acc(ad_reg[k]),
                        inv_dt, two_pi_dt,
                        to_acc(ws.a[lane][k]), v_curr, v_prev,
                        ((first_bits >> k) & 1u) != 0,
                        ((update_bits >> k) & 1u) != 0,
                        f_min_c, beta_c, eps, eps_sq
                    );
                    go_reg[k] = from_acc<scalar_t>(d_x);
                    ws.a[lane][k] = from_acc<scalar_t>(d_ad);
                }
            }
            if (valid_mine) {
                v_carry = ws.b.v[lane][0];
            }

            // Phase 5: coalesced store d_alpha_d & d_x_clean
            __syncwarp();
            coop_store_tile8(d_alpha_d, ws.a, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < kTileT; ++k) {
                ws.a[lane][k] = go_reg[k];
            }
            __syncwarp();
            coop_store_tile8(d_x_clean, ws.a, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
        }

        if (valid_mine) {
            d_f_min_nc[s_mine] = acc_f_min;
            d_beta_nc[s_mine] = acc_beta;
        }
        return;
    }

    // General path (kMaskMode == 0, non-uniform kMaskMode == 1, or kMaskMode == 2)
    const int64_t my_off_n = valid_mine ? (my_n * T) : 0;
    const int64_t my_off_f = (kMaskMode == 2 && valid_mine) ? ((M_first == 1 ? my_n : s_mine) * T) : 0;
    const int64_t my_off_u = (kMaskMode == 2 && valid_mine) ? ((M_update == 1 ? my_n : s_mine) * T) : 0;
    const int64_t my_off_d = (kMaskMode == 2 && valid_mine) ? ((M_dt == 1 ? my_n : s_mine) * T) : 0;

    for (int64_t t0 = last_t0; t0 >= 0; t0 -= kTileT) {
        if (t0 < last_t0) {
            __syncwarp();
        }
        const int tile_len = static_cast<int>((T - t0 < kTileT) ? (T - t0) : kTileT);
        const bool full_tile = (tile_len == kTileT);
        const bool col_ok = (col < tile_len);
        const int64_t t_col = t0 + col;

        // Phase 1: x_clean -> a, alpha_d -> b.s
        coop_load_tile8(ws.a, x_clean, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
        coop_load_tile8(ws.b.s, alpha_d, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
        __syncwarp();
        scalar_t x_reg[kTileT];
        scalar_t ad_reg[kTileT];
        #pragma unroll
        for (int k = 0; k < kTileT; ++k) {
            x_reg[k] = ws.a[lane][k];
            ad_reg[k] = ws.b.s[lane][k];
        }
        __syncwarp();

        // Phase 2: delta_t -> a, flags -> b.f
        if constexpr (kMaskMode == 0) {
            coop_load_tile8(ws.a, delta_t, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
        } else {
            #pragma unroll
            for (int r_base = 0; r_base < 32; r_base += 4) {
                const int r = r_base + grp;
                const int64_t row_s = s_base + r;
                const int64_t off_d = __shfl_sync(0xffffffff, (kMaskMode == 1 ? my_off_n : my_off_d), r);
                if (row_s < num_seqs && col_ok) {
                    ws.a[r][col] = delta_t[off_d + t_col];
                }
            }
        }
        #pragma unroll
        for (int r_base = 0; r_base < 32; r_base += 4) {
            const int r = r_base + grp;
            const int64_t row_s = s_base + r;
            int64_t off_f = 0, off_u = 0;
            if constexpr (kMaskMode == 1) {
                off_f = __shfl_sync(0xffffffff, my_off_n, r);
            } else if constexpr (kMaskMode == 2) {
                off_f = __shfl_sync(0xffffffff, my_off_f, r);
                off_u = __shfl_sync(0xffffffff, my_off_u, r);
            }
            if (row_s < num_seqs && col_ok) {
                if constexpr (kMaskMode == 0) {
                    const int64_t idx = row_s * T + t_col;
                    ws.b.f[r][col] = (i_first[idx] != 0 ? 1u : 0u) | (i_update[idx] != 0 ? 2u : 0u);
                } else if constexpr (kMaskMode == 1) {
                    const int64_t idx = off_f + t_col;
                    ws.b.f[r][col] = (i_first[idx] != 0 ? 1u : 0u) | (i_update[idx] != 0 ? 2u : 0u);
                } else {
                    ws.b.f[r][col] = (i_first[off_f + t_col] != 0 ? 1u : 0u) | (i_update[off_u + t_col] != 0 ? 2u : 0u);
                }
            }
        }
        __syncwarp();
        scalar_t dt_reg[kTileT];
        uint32_t fl_mask = 0;
        #pragma unroll
        for (int k = 0; k < kTileT; ++k) {
            dt_reg[k] = ws.a[lane][k];
            if (k < tile_len && valid_mine) {
                fl_mask |= (static_cast<uint32_t>(ws.b.f[lane][k]) << (2 * k));
            }
        }
        __syncwarp();

        // Phase 3: grad_output -> a
        coop_load_tile8(ws.a, grad_output, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
        __syncwarp();
        scalar_t go_reg[kTileT];
        #pragma unroll
        for (int k = 0; k < kTileT; ++k) {
            go_reg[k] = ws.a[lane][k];
        }
        __syncwarp();

        // Phase 4: x_hat_out & v_hat_out shifted -1 -> a, b.v (100% coalesced!)
        const int64_t t_prev = t_col - 1;
        if (full_warp && full_tile && t0 > 0) {
            #pragma unroll
            for (int r_base = 0; r_base < 32; r_base += 4) {
                const int r = r_base + grp;
                const int64_t idx = (s_base + r) * T + t_prev;
                ws.a[r][col] = x_hat_out[idx];
                ws.b.v[r][col] = v_hat_out[idx];
            }
        } else {
            #pragma unroll
            for (int r_base = 0; r_base < 32; r_base += 4) {
                const int r = r_base + grp;
                const int64_t row_s = s_base + r;
                if (row_s < num_seqs && col_ok) {
                    if (t_prev >= 0) {
                        const int64_t idx = row_s * T + t_prev;
                        ws.a[r][col] = x_hat_out[idx];
                        ws.b.v[r][col] = v_hat_out[idx];
                    } else {
                        ws.a[r][col] = from_acc<scalar_t>(static_cast<acc_t>(0));
                        ws.b.v[r][col] = static_cast<acc_t>(0);
                    }
                }
            }
        }
        __syncwarp();

        // Phase 5: reverse recurrence
        if (valid_mine) {
            #pragma unroll
            for (int k = kTileT - 1; k >= 0; --k) {
                if (k < tile_len) {
                    const uint32_t fl = (fl_mask >> (2 * k)) & 3u;
                    const acc_t dt = to_acc(dt_reg[k]);
                    const acc_t v_prev = ws.b.v[lane][k];
                    const acc_t v_curr = (k == tile_len - 1) ? v_carry : ws.b.v[lane][k + 1];
                    acc_t d_x, d_ad;
                    step_backward(
                        adj_x, adj_v, acc_f_min, acc_beta, d_x, d_ad,
                        to_acc(go_reg[k]), to_acc(x_reg[k]), to_acc(ad_reg[k]),
                        acc_div(static_cast<acc_t>(1), dt), kTwoPi * dt,
                        to_acc(ws.a[lane][k]), v_curr, v_prev,
                        (fl & 1u) != 0,
                        (fl & 2u) != 0,
                        f_min_c, beta_c, eps, eps_sq
                    );
                    go_reg[k] = from_acc<scalar_t>(d_x);
                    ws.a[lane][k] = from_acc<scalar_t>(d_ad);
                }
            }
            v_carry = ws.b.v[lane][0];
        }

        // Phase 6: coalesced store d_alpha_d & d_x_clean
        __syncwarp();
        coop_store_tile8(d_alpha_d, ws.a, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
        __syncwarp();
        #pragma unroll
        for (int k = 0; k < kTileT; ++k) {
            ws.a[lane][k] = go_reg[k];
        }
        __syncwarp();
        coop_store_tile8(d_x_clean, ws.a, s_base, num_seqs, T, t0, tile_len, full_warp, full_tile, vec_aligned_s, lane);
    }

    if (valid_mine) {
        d_f_min_nc[s_mine] = acc_f_min;
        d_beta_nc[s_mine] = acc_beta;
    }
}

// Low-latency L1-cached kernel for small num_seqs (<= 64, e.g. (2, 8, 4096)):
// Launches 8 threads/block so small batches spread across multiple SMs and each thread's
// sequential reads along T stay 100% resident in the SM's 64KB L1 cache with zero barriers.
template <typename scalar_t, bool kSaveVHat>
__global__ void exact_loop_forward_small_nc_kernel(
    const scalar_t* __restrict__ x_clean,
    const uint8_t* __restrict__ i_first,
    const uint8_t* __restrict__ i_update,
    const scalar_t* __restrict__ delta_t,
    const scalar_t* __restrict__ alpha_d,
    const scalar_t* __restrict__ f_min,
    const scalar_t* __restrict__ beta,
    scalar_t* __restrict__ x_hat_out,
    AccType<scalar_t>* __restrict__ v_hat_out,
    const int64_t num_seqs,
    const int64_t C,
    const int64_t T,
    const int64_t M_first,
    const int64_t M_update,
    const int64_t M_dt,
    const AccType<scalar_t> eps
) {
    using acc_t = AccType<scalar_t>;
    const int64_t s = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (s >= num_seqs) {
        return;
    }

    const int64_t n = s / C;
    const int64_t c = s - n * C;
    const int64_t off_s = s * T;
    const int64_t off_f = (M_first == 1 ? n : s) * T;
    const int64_t off_u = (M_update == 1 ? n : s) * T;
    const int64_t off_d = (M_dt == 1 ? n : s) * T;

    const scalar_t* __restrict__ x_p = x_clean + off_s;
    const scalar_t* __restrict__ ad_p = alpha_d + off_s;
    const uint8_t* __restrict__ f_p = i_first + off_f;
    const uint8_t* __restrict__ u_p = i_update + off_u;
    const scalar_t* __restrict__ dt_p = delta_t + off_d;
    scalar_t* __restrict__ xo_p = x_hat_out + off_s;
    acc_t* __restrict__ vo_p = kSaveVHat ? (v_hat_out + off_s) : nullptr;

    const acc_t f_min_c = to_acc(f_min[c]);
    const acc_t beta_c = to_acc(beta[c]);
    const acc_t kTwoPi = two_pi_const<acc_t>();
    const acc_t eps_sq = eps * eps;

    acc_t x_hat = static_cast<acc_t>(0);
    acc_t v_hat = static_cast<acc_t>(0);

    for (int64_t t = 0; t < T; ++t) {
        const bool is_f = (f_p[t] != 0);
        const bool is_u = (u_p[t] != 0);
        const acc_t x_t = to_acc(x_p[t]);
        if (is_f) {
            x_hat = x_t;
        } else if (is_u) {
            const acc_t dt = to_acc(dt_p[t]);
            const acc_t ad = to_acc(ad_p[t]);
            const acc_t inv_dt = acc_div(static_cast<acc_t>(1), dt);
            const acc_t v_raw = (x_t - x_hat) * inv_dt;
            v_hat = acc_fma(ad, v_raw - v_hat, v_hat);
            const acc_t h = acc_hypot(v_hat, eps, eps_sq);
            const acc_t f_c = acc_fma(beta_c, h, f_min_c);
            const acc_t u_x = f_c * (kTwoPi * dt);
            const acc_t alpha_x = acc_div(u_x, static_cast<acc_t>(1) + u_x);
            x_hat = acc_fma(alpha_x, x_t - x_hat, x_hat);
        }
        xo_p[t] = from_acc<scalar_t>(x_hat);
        if constexpr (kSaveVHat) {
            vo_p[t] = v_hat;
        }
    }
}

template <typename scalar_t>
__global__ void exact_loop_backward_small_nc_kernel(
    const scalar_t* __restrict__ x_clean,
    const uint8_t* __restrict__ i_first,
    const uint8_t* __restrict__ i_update,
    const scalar_t* __restrict__ delta_t,
    const scalar_t* __restrict__ alpha_d,
    const scalar_t* __restrict__ f_min,
    const scalar_t* __restrict__ beta,
    const scalar_t* __restrict__ x_hat_out,
    const AccType<scalar_t>* __restrict__ v_hat_out,
    const scalar_t* __restrict__ grad_output,
    scalar_t* __restrict__ d_x_clean,
    scalar_t* __restrict__ d_alpha_d,
    AccType<scalar_t>* __restrict__ d_f_min_nc,
    AccType<scalar_t>* __restrict__ d_beta_nc,
    const int64_t num_seqs,
    const int64_t C,
    const int64_t T,
    const int64_t M_first,
    const int64_t M_update,
    const int64_t M_dt,
    const AccType<scalar_t> eps
) {
    using acc_t = AccType<scalar_t>;
    const int64_t s = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (s >= num_seqs) {
        return;
    }

    const int64_t n = s / C;
    const int64_t c = s - n * C;
    const int64_t off_s = s * T;
    const int64_t off_f = (M_first == 1 ? n : s) * T;
    const int64_t off_u = (M_update == 1 ? n : s) * T;
    const int64_t off_d = (M_dt == 1 ? n : s) * T;

    const scalar_t* __restrict__ x_p = x_clean + off_s;
    const scalar_t* __restrict__ ad_p = alpha_d + off_s;
    const uint8_t* __restrict__ f_p = i_first + off_f;
    const uint8_t* __restrict__ u_p = i_update + off_u;
    const scalar_t* __restrict__ dt_p = delta_t + off_d;
    const scalar_t* __restrict__ xh_p = x_hat_out + off_s;
    const acc_t* __restrict__ vh_p = v_hat_out + off_s;
    const scalar_t* __restrict__ go_p = grad_output + off_s;
    scalar_t* __restrict__ dx_p = d_x_clean + off_s;
    scalar_t* __restrict__ dad_p = d_alpha_d + off_s;

    const acc_t f_min_c = to_acc(f_min[c]);
    const acc_t beta_c = to_acc(beta[c]);
    const acc_t kTwoPi = two_pi_const<acc_t>();
    const acc_t eps_sq = eps * eps;

    acc_t adj_x = static_cast<acc_t>(0);
    acc_t adj_v = static_cast<acc_t>(0);
    acc_t acc_f_min = static_cast<acc_t>(0);
    acc_t acc_beta = static_cast<acc_t>(0);

    for (int64_t t = T - 1; t >= 0; --t) {
        const bool is_f = (f_p[t] != 0);
        const bool is_u = (u_p[t] != 0);
        const acc_t g_x = adj_x + to_acc(go_p[t]);
        const acc_t g_v = adj_v;
        acc_t d_x = static_cast<acc_t>(0);
        acc_t d_ad = static_cast<acc_t>(0);

        if (is_f) {
            d_x = g_x;
            adj_x = static_cast<acc_t>(0);
            adj_v = g_v;
        } else if (is_u) {
            const acc_t dt = to_acc(dt_p[t]);
            const acc_t inv_dt = acc_div(static_cast<acc_t>(1), dt);
            const acc_t two_pi_dt = kTwoPi * dt;
            const acc_t x_t = to_acc(x_p[t]);
            const acc_t ad = to_acc(ad_p[t]);
            const acc_t x_prev = (t > 0) ? to_acc(xh_p[t - 1]) : static_cast<acc_t>(0);
            const acc_t v_curr = vh_p[t];
            const acc_t v_prev = (t > 0) ? vh_p[t - 1] : static_cast<acc_t>(0);

            const acc_t h = acc_hypot(v_curr, eps, eps_sq);
            const acc_t f_c = acc_fma(beta_c, h, f_min_c);
            const acc_t u_x = f_c * two_pi_dt;
            const acc_t inv_1pux = acc_div(static_cast<acc_t>(1), static_cast<acc_t>(1) + u_x);
            const acc_t alpha_x = u_x * inv_1pux;

            const acc_t dx_diff = x_t - x_prev;
            const acc_t d_alpha_x = g_x * dx_diff;
            const acc_t d_x_direct = g_x * alpha_x;
            const acc_t d_x_prev_direct = g_x - d_x_direct;
            const acc_t d_f_c = (d_alpha_x * inv_1pux) * (inv_1pux * two_pi_dt);

            acc_f_min += d_f_c;
            acc_beta = acc_fma(d_f_c, h, acc_beta);

            const acc_t g_v_total = acc_fma(d_f_c * beta_c, acc_div(v_curr, h), g_v);
            const acc_t v_raw = dx_diff * inv_dt;
            d_ad = g_v_total * (v_raw - v_prev);

            const acc_t d_x_from_v = (g_v_total * ad) * inv_dt;
            d_x = d_x_direct + d_x_from_v;
            adj_x = d_x_prev_direct - d_x_from_v;
            adj_v = g_v_total * (static_cast<acc_t>(1) - ad);
        } else {
            adj_x = g_x;
            adj_v = g_v;
        }
        dx_p[t] = from_acc<scalar_t>(d_x);
        dad_p[t] = from_acc<scalar_t>(d_ad);
    }

    d_f_min_nc[s] = acc_f_min;
    d_beta_nc[s] = acc_beta;
}

static inline torch::stable::Tensor ensure_contiguous(const torch::stable::Tensor& t) {
    return t.is_contiguous()
        ? t
        : torch::stable::contiguous(t, torch::headeronly::MemoryFormat::Contiguous);
}

static inline bool is_supported_float_dtype(torch::headeronly::ScalarType st) {
    return st == torch::headeronly::ScalarType::Half
        || st == torch::headeronly::ScalarType::BFloat16
        || st == torch::headeronly::ScalarType::Float
        || st == torch::headeronly::ScalarType::Double;
}

static inline torch::headeronly::ScalarType acc_scalar_type(torch::headeronly::ScalarType st) {
    return (st == torch::headeronly::ScalarType::Double)
        ? torch::headeronly::ScalarType::Double
        : torch::headeronly::ScalarType::Float;
}

static inline int classify_mask_mode(int64_t C, int64_t M_first, int64_t M_update, int64_t M_dt) {
    if (M_first == 1 && M_update == 1 && M_dt == 1) {
        return (C > 0 && (C % 32) == 0) ? 3 : 1;
    }
    if (M_first == C && M_update == C && M_dt == C) {
        return 0;
    }
    return 2;
}

template <typename T>
static inline bool is_vec_aligned(const void* ptr, int64_t T_len) {
    if constexpr (sizeof(T) == 4) {
        return ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0) && ((T_len & 3) == 0);
    } else if constexpr (sizeof(T) == 8) {
        return ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0) && ((T_len & 1) == 0);
    } else {
        return ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0) && ((T_len & 1) == 0);
    }
}

template <typename KernelFn>
static inline void prefer_max_smem(KernelFn kernel) {
    cudaFuncSetAttribute(
        reinterpret_cast<const void*>(kernel),
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared
    );
    cudaGetLastError();
}

template <typename scalar_t, int kMaskMode, int kWarpsPerBlock, bool kSaveVHat>
static inline void dispatch_fwd_kernel(
    int64_t num_warps,
    const scalar_t* x_ptr,
    const uint8_t* f_ptr,
    const uint8_t* u_ptr,
    const scalar_t* dt_ptr,
    const scalar_t* ad_ptr,
    const scalar_t* fmin_ptr,
    const scalar_t* beta_ptr,
    scalar_t* x_out_ptr,
    AccType<scalar_t>* v_out_ptr,
    int64_t num_seqs,
    int64_t C,
    int64_t T,
    int64_t M_first,
    int64_t M_update,
    int64_t M_dt,
    AccType<scalar_t> eps_acc,
    bool vec_s,
    bool vec_v,
    cudaStream_t stream
) {
    const int64_t num_blocks = (num_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
    STD_TORCH_CHECK(
        num_blocks <= static_cast<int64_t>(std::numeric_limits<unsigned int>::max()),
        "Grid size exceeds CUDA limit"
    );
    static const bool _carveout = (prefer_max_smem(exact_loop_forward_kernel<scalar_t, kMaskMode, kWarpsPerBlock, kSaveVHat>), true);
    (void)_carveout;
    dim3 grid(static_cast<unsigned int>(num_blocks));
    dim3 block(static_cast<unsigned int>(kWarpsPerBlock * 32));
    exact_loop_forward_kernel<scalar_t, kMaskMode, kWarpsPerBlock, kSaveVHat><<<grid, block, 0, stream>>>(
        x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
        x_out_ptr, v_out_ptr, num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v
    );
}

template <typename scalar_t, bool kSaveVHat>
void launch_exact_loop_forward(
    const torch::stable::Tensor& x_clean,
    const torch::stable::Tensor& i_first,
    const torch::stable::Tensor& i_update,
    const torch::stable::Tensor& delta_t,
    const torch::stable::Tensor& alpha_d,
    const torch::stable::Tensor& f_min,
    const torch::stable::Tensor& beta,
    const torch::stable::Tensor& x_hat_out,
    AccType<scalar_t>* v_out_ptr,
    double eps,
    cudaStream_t stream
) {
    using acc_t = AccType<scalar_t>;

    const auto sizes = x_clean.sizes();
    const int64_t N = sizes[0];
    const int64_t C = sizes[1];
    const int64_t T = sizes[2];
    const int64_t num_seqs = N * C;
    if (num_seqs == 0 || T == 0) {
        return;
    }

    const int64_t M_first = i_first.sizes()[1];
    const int64_t M_update = i_update.sizes()[1];
    const int64_t M_dt = delta_t.sizes()[1];
    const int mask_mode = classify_mask_mode(C, M_first, M_update, M_dt);
    const int64_t num_warps = (num_seqs + 31) / 32;

    const auto* x_ptr = reinterpret_cast<const scalar_t*>(x_clean.data_ptr());
    const auto* f_ptr = reinterpret_cast<const uint8_t*>(i_first.data_ptr());
    const auto* u_ptr = reinterpret_cast<const uint8_t*>(i_update.data_ptr());
    const auto* dt_ptr = reinterpret_cast<const scalar_t*>(delta_t.data_ptr());
    const auto* ad_ptr = reinterpret_cast<const scalar_t*>(alpha_d.data_ptr());
    const auto* fmin_ptr = reinterpret_cast<const scalar_t*>(f_min.data_ptr());
    const auto* beta_ptr = reinterpret_cast<const scalar_t*>(beta.data_ptr());
    auto* x_out_ptr = reinterpret_cast<scalar_t*>(x_hat_out.data_ptr());
    const acc_t eps_acc = static_cast<acc_t>(eps);

    if (num_seqs <= 64) {
        constexpr unsigned int kSmallBlock = 8;
        dim3 grid(static_cast<unsigned int>((num_seqs + kSmallBlock - 1) / kSmallBlock));
        dim3 block(kSmallBlock);
        exact_loop_forward_small_nc_kernel<scalar_t, kSaveVHat><<<grid, block, 0, stream>>>(
            x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
            x_out_ptr, v_out_ptr, num_seqs, C, T, M_first, M_update, M_dt, eps_acc
        );
        EXACT_LOOP_CUDA_CHECK(cudaGetLastError());
        return;
    }

    const bool vec_s = is_vec_aligned<scalar_t>(x_ptr, T)
        && is_vec_aligned<scalar_t>(ad_ptr, T)
        && is_vec_aligned<scalar_t>(x_out_ptr, T)
        && (mask_mode != 0 || is_vec_aligned<scalar_t>(dt_ptr, T));
    const bool vec_v = kSaveVHat && is_vec_aligned<acc_t>(v_out_ptr, T);

    // Use 4 warps/block when there are enough warps to fill SMs (>= 128 warps) to unlock
    // full 32-warp/SM occupancy on SM 7.5+; use 1 warp/block for small/medium N*C so
    // blocks spread evenly across all SMs.
    if (num_warps >= 128) {
        if (mask_mode == 3) {
            dispatch_fwd_kernel<scalar_t, 3, 4, kSaveVHat>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                x_out_ptr, v_out_ptr, num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        } else if (mask_mode == 1) {
            dispatch_fwd_kernel<scalar_t, 1, 4, kSaveVHat>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                x_out_ptr, v_out_ptr, num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        } else if (mask_mode == 0) {
            dispatch_fwd_kernel<scalar_t, 0, 4, kSaveVHat>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                x_out_ptr, v_out_ptr, num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        } else {
            dispatch_fwd_kernel<scalar_t, 2, 4, kSaveVHat>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                x_out_ptr, v_out_ptr, num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        }
    } else {
        if (mask_mode == 3) {
            dispatch_fwd_kernel<scalar_t, 3, 1, kSaveVHat>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                x_out_ptr, v_out_ptr, num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        } else if (mask_mode == 1) {
            dispatch_fwd_kernel<scalar_t, 1, 1, kSaveVHat>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                x_out_ptr, v_out_ptr, num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        } else if (mask_mode == 0) {
            dispatch_fwd_kernel<scalar_t, 0, 1, kSaveVHat>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                x_out_ptr, v_out_ptr, num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        } else {
            dispatch_fwd_kernel<scalar_t, 2, 1, kSaveVHat>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                x_out_ptr, v_out_ptr, num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        }
    }
    EXACT_LOOP_CUDA_CHECK(cudaGetLastError());
}

template <typename scalar_t, int kMaskMode, int kWarpsPerBlock>
static inline void dispatch_bwd_kernel(
    int64_t num_warps,
    const scalar_t* x_ptr,
    const uint8_t* f_ptr,
    const uint8_t* u_ptr,
    const scalar_t* dt_ptr,
    const scalar_t* ad_ptr,
    const scalar_t* fmin_ptr,
    const scalar_t* beta_ptr,
    const scalar_t* xh_ptr,
    const AccType<scalar_t>* vh_ptr,
    const scalar_t* go_ptr,
    scalar_t* dx_ptr,
    scalar_t* dad_ptr,
    AccType<scalar_t>* dfmin_ptr,
    AccType<scalar_t>* dbeta_ptr,
    int64_t num_seqs,
    int64_t C,
    int64_t T,
    int64_t M_first,
    int64_t M_update,
    int64_t M_dt,
    AccType<scalar_t> eps_acc,
    bool vec_s,
    bool vec_v,
    cudaStream_t stream
) {
    const int64_t num_blocks = (num_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
    STD_TORCH_CHECK(
        num_blocks <= static_cast<int64_t>(std::numeric_limits<unsigned int>::max()),
        "Grid size exceeds CUDA limit"
    );
    static const bool _carveout = (prefer_max_smem(exact_loop_backward_kernel<scalar_t, kMaskMode, kWarpsPerBlock>), true);
    (void)_carveout;
    dim3 grid(static_cast<unsigned int>(num_blocks));
    dim3 block(static_cast<unsigned int>(kWarpsPerBlock * 32));
    exact_loop_backward_kernel<scalar_t, kMaskMode, kWarpsPerBlock><<<grid, block, 0, stream>>>(
        x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
        xh_ptr, vh_ptr, go_ptr, dx_ptr, dad_ptr, dfmin_ptr, dbeta_ptr,
        num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v
    );
}

template <typename scalar_t>
void launch_exact_loop_backward(
    const torch::stable::Tensor& x_clean,
    const torch::stable::Tensor& i_first,
    const torch::stable::Tensor& i_update,
    const torch::stable::Tensor& delta_t,
    const torch::stable::Tensor& alpha_d,
    const torch::stable::Tensor& f_min,
    const torch::stable::Tensor& beta,
    const torch::stable::Tensor& x_hat_out,
    const torch::stable::Tensor& v_hat_out,
    const torch::stable::Tensor& grad_output,
    const torch::stable::Tensor& d_x_clean,
    const torch::stable::Tensor& d_alpha_d,
    const torch::stable::Tensor& d_f_min_nc,
    const torch::stable::Tensor& d_beta_nc,
    double eps,
    cudaStream_t stream
) {
    using acc_t = AccType<scalar_t>;

    const auto sizes = x_clean.sizes();
    const int64_t N = sizes[0];
    const int64_t C = sizes[1];
    const int64_t T = sizes[2];
    const int64_t num_seqs = N * C;
    if (num_seqs == 0 || T == 0) {
        return;
    }

    const int64_t M_first = i_first.sizes()[1];
    const int64_t M_update = i_update.sizes()[1];
    const int64_t M_dt = delta_t.sizes()[1];
    const int mask_mode = classify_mask_mode(C, M_first, M_update, M_dt);
    const int64_t num_warps = (num_seqs + 31) / 32;

    const auto* x_ptr = reinterpret_cast<const scalar_t*>(x_clean.data_ptr());
    const auto* f_ptr = reinterpret_cast<const uint8_t*>(i_first.data_ptr());
    const auto* u_ptr = reinterpret_cast<const uint8_t*>(i_update.data_ptr());
    const auto* dt_ptr = reinterpret_cast<const scalar_t*>(delta_t.data_ptr());
    const auto* ad_ptr = reinterpret_cast<const scalar_t*>(alpha_d.data_ptr());
    const auto* fmin_ptr = reinterpret_cast<const scalar_t*>(f_min.data_ptr());
    const auto* beta_ptr = reinterpret_cast<const scalar_t*>(beta.data_ptr());
    const auto* xh_ptr = reinterpret_cast<const scalar_t*>(x_hat_out.data_ptr());
    const auto* vh_ptr = reinterpret_cast<const acc_t*>(v_hat_out.data_ptr());
    const auto* go_ptr = reinterpret_cast<const scalar_t*>(grad_output.data_ptr());

    auto* dx_ptr = reinterpret_cast<scalar_t*>(d_x_clean.data_ptr());
    auto* dad_ptr = reinterpret_cast<scalar_t*>(d_alpha_d.data_ptr());
    auto* dfmin_ptr = reinterpret_cast<acc_t*>(d_f_min_nc.data_ptr());
    auto* dbeta_ptr = reinterpret_cast<acc_t*>(d_beta_nc.data_ptr());
    const acc_t eps_acc = static_cast<acc_t>(eps);

    if (num_seqs <= 64) {
        constexpr unsigned int kSmallBlock = 8;
        dim3 grid(static_cast<unsigned int>((num_seqs + kSmallBlock - 1) / kSmallBlock));
        dim3 block(kSmallBlock);
        exact_loop_backward_small_nc_kernel<scalar_t><<<grid, block, 0, stream>>>(
            x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
            xh_ptr, vh_ptr, go_ptr, dx_ptr, dad_ptr, dfmin_ptr, dbeta_ptr,
            num_seqs, C, T, M_first, M_update, M_dt, eps_acc
        );
        EXACT_LOOP_CUDA_CHECK(cudaGetLastError());
        return;
    }

    const bool vec_s = is_vec_aligned<scalar_t>(x_ptr, T)
        && is_vec_aligned<scalar_t>(ad_ptr, T)
        && is_vec_aligned<scalar_t>(go_ptr, T)
        && is_vec_aligned<scalar_t>(dx_ptr, T)
        && is_vec_aligned<scalar_t>(dad_ptr, T)
        && (mask_mode != 0 || is_vec_aligned<scalar_t>(dt_ptr, T));
    const bool vec_v = is_vec_aligned<acc_t>(vh_ptr, T);

    if (num_warps >= 128) {
        if (mask_mode == 3) {
            dispatch_bwd_kernel<scalar_t, 3, 4>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                xh_ptr, vh_ptr, go_ptr, dx_ptr, dad_ptr, dfmin_ptr, dbeta_ptr,
                num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        } else if (mask_mode == 1) {
            dispatch_bwd_kernel<scalar_t, 1, 4>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                xh_ptr, vh_ptr, go_ptr, dx_ptr, dad_ptr, dfmin_ptr, dbeta_ptr,
                num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        } else if (mask_mode == 0) {
            dispatch_bwd_kernel<scalar_t, 0, 4>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                xh_ptr, vh_ptr, go_ptr, dx_ptr, dad_ptr, dfmin_ptr, dbeta_ptr,
                num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        } else {
            dispatch_bwd_kernel<scalar_t, 2, 4>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                xh_ptr, vh_ptr, go_ptr, dx_ptr, dad_ptr, dfmin_ptr, dbeta_ptr,
                num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        }
    } else {
        if (mask_mode == 3) {
            dispatch_bwd_kernel<scalar_t, 3, 1>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                xh_ptr, vh_ptr, go_ptr, dx_ptr, dad_ptr, dfmin_ptr, dbeta_ptr,
                num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        } else if (mask_mode == 1) {
            dispatch_bwd_kernel<scalar_t, 1, 1>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                xh_ptr, vh_ptr, go_ptr, dx_ptr, dad_ptr, dfmin_ptr, dbeta_ptr,
                num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        } else if (mask_mode == 0) {
            dispatch_bwd_kernel<scalar_t, 0, 1>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                xh_ptr, vh_ptr, go_ptr, dx_ptr, dad_ptr, dfmin_ptr, dbeta_ptr,
                num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        } else {
            dispatch_bwd_kernel<scalar_t, 2, 1>(
                num_warps, x_ptr, f_ptr, u_ptr, dt_ptr, ad_ptr, fmin_ptr, beta_ptr,
                xh_ptr, vh_ptr, go_ptr, dx_ptr, dad_ptr, dfmin_ptr, dbeta_ptr,
                num_seqs, C, T, M_first, M_update, M_dt, eps_acc, vec_s, vec_v, stream
            );
        }
    }
    EXACT_LOOP_CUDA_CHECK(cudaGetLastError());
}

void validate_common_inputs(
    const torch::stable::Tensor& x_clean,
    const torch::stable::Tensor& i_first,
    const torch::stable::Tensor& i_update,
    const torch::stable::Tensor& delta_t,
    const torch::stable::Tensor& alpha_d,
    const torch::stable::Tensor& f_min,
    const torch::stable::Tensor& beta,
    double eps
) {
    STD_TORCH_CHECK(eps > 0.0, "eps must be greater than 0");
    STD_TORCH_CHECK(x_clean.is_cuda(), "x_clean must be a CUDA tensor");
    STD_TORCH_CHECK(i_first.is_cuda(), "i_first must be a CUDA tensor");
    STD_TORCH_CHECK(i_update.is_cuda(), "i_update must be a CUDA tensor");
    STD_TORCH_CHECK(delta_t.is_cuda(), "delta_t must be a CUDA tensor");
    STD_TORCH_CHECK(alpha_d.is_cuda(), "alpha_d must be a CUDA tensor");
    STD_TORCH_CHECK(f_min.is_cuda(), "f_min must be a CUDA tensor");
    STD_TORCH_CHECK(beta.is_cuda(), "beta must be a CUDA tensor");

    const auto dev = x_clean.get_device_index();
    STD_TORCH_CHECK(
        i_first.get_device_index() == dev &&
        i_update.get_device_index() == dev &&
        delta_t.get_device_index() == dev &&
        alpha_d.get_device_index() == dev &&
        f_min.get_device_index() == dev &&
        beta.get_device_index() == dev,
        "All inputs must be on the same CUDA device"
    );

    const auto st = x_clean.scalar_type();
    STD_TORCH_CHECK(
        is_supported_float_dtype(st),
        "Unsupported dtype: expected float16, bfloat16, float32, or float64"
    );
    STD_TORCH_CHECK(i_first.scalar_type() == torch::headeronly::ScalarType::Bool, "i_first must be bool");
    STD_TORCH_CHECK(i_update.scalar_type() == torch::headeronly::ScalarType::Bool, "i_update must be bool");
    STD_TORCH_CHECK(delta_t.scalar_type() == st, "delta_t must have the same dtype as x_clean");
    STD_TORCH_CHECK(alpha_d.scalar_type() == st, "alpha_d must have the same dtype as x_clean");
    STD_TORCH_CHECK(f_min.scalar_type() == st, "f_min must have the same dtype as x_clean");
    STD_TORCH_CHECK(beta.scalar_type() == st, "beta must have the same dtype as x_clean");

    STD_TORCH_CHECK(x_clean.dim() == 3, "x_clean must be 3D (N, C, T)");
    STD_TORCH_CHECK(i_first.dim() == 3, "i_first must be 3D (N, 1, T) or (N, C, T)");
    STD_TORCH_CHECK(i_update.dim() == 3, "i_update must be 3D (N, 1, T) or (N, C, T)");
    STD_TORCH_CHECK(delta_t.dim() == 3, "delta_t must be 3D (N, 1, T) or (N, C, T)");
    STD_TORCH_CHECK(alpha_d.dim() == 3, "alpha_d must be 3D (N, C, T)");
    STD_TORCH_CHECK(f_min.dim() == 1, "f_min must be 1D (C,)");
    STD_TORCH_CHECK(beta.dim() == 1, "beta must be 1D (C,)");

    const auto xs = x_clean.sizes();
    const int64_t N = xs[0];
    const int64_t C = xs[1];
    const int64_t T = xs[2];

    const auto fs = i_first.sizes();
    const auto us = i_update.sizes();
    const auto dts = delta_t.sizes();
    const auto ads = alpha_d.sizes();

    STD_TORCH_CHECK(ads[0] == N && ads[1] == C && ads[2] == T, "alpha_d shape must match x_clean (N, C, T)");
    STD_TORCH_CHECK(
        fs[0] == N && (fs[1] == 1 || fs[1] == C) && fs[2] == T,
        "i_first shape must be (N, 1, T) or (N, C, T)"
    );
    STD_TORCH_CHECK(
        us[0] == N && (us[1] == 1 || us[1] == C) && us[2] == T,
        "i_update shape must be (N, 1, T) or (N, C, T)"
    );
    STD_TORCH_CHECK(
        dts[0] == N && (dts[1] == 1 || dts[1] == C) && dts[2] == T,
        "delta_t shape must be (N, 1, T) or (N, C, T)"
    );
    STD_TORCH_CHECK(f_min.sizes()[0] == C, "f_min shape must be (C,)");
    STD_TORCH_CHECK(beta.sizes()[0] == C, "beta shape must be (C,)");
}

std::tuple<torch::stable::Tensor, torch::stable::Tensor> exact_loop_cuda_forward(
    const torch::stable::Tensor& x_clean,
    const torch::stable::Tensor& i_first,
    const torch::stable::Tensor& i_update,
    const torch::stable::Tensor& delta_t,
    const torch::stable::Tensor& alpha_d,
    const torch::stable::Tensor& f_min,
    const torch::stable::Tensor& beta,
    double eps
) {
    validate_common_inputs(x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps);

    const int device = static_cast<int>(x_clean.get_device_index());
    torch::stable::accelerator::DeviceGuard guard(device);

    const torch::stable::Tensor x_clean_c = ensure_contiguous(x_clean);
    const torch::stable::Tensor i_first_c = ensure_contiguous(i_first);
    const torch::stable::Tensor i_update_c = ensure_contiguous(i_update);
    const torch::stable::Tensor delta_t_c = ensure_contiguous(delta_t);
    const torch::stable::Tensor alpha_d_c = ensure_contiguous(alpha_d);
    const torch::stable::Tensor f_min_c = ensure_contiguous(f_min);
    const torch::stable::Tensor beta_c = ensure_contiguous(beta);

    const auto xs = x_clean_c.sizes();
    const int64_t N = xs[0];
    const int64_t C = xs[1];
    const int64_t T = xs[2];
    const auto st = x_clean_c.scalar_type();
    const auto acc_st = acc_scalar_type(st);

    torch::stable::Tensor x_hat_out = torch::stable::empty_like(x_clean_c);
    torch::stable::Tensor v_hat_out = torch::stable::new_empty(x_clean_c, {N, C, T}, acc_st);

    if (N == 0 || C == 0 || T == 0) {
        return std::make_tuple(x_hat_out, v_hat_out);
    }

    void* stream_ptr = nullptr;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(device, &stream_ptr));
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);

    if (st == torch::headeronly::ScalarType::Float) {
        launch_exact_loop_forward<float, true>(
            x_clean_c, i_first_c, i_update_c, delta_t_c, alpha_d_c, f_min_c, beta_c,
            x_hat_out, reinterpret_cast<float*>(v_hat_out.data_ptr()), eps, stream
        );
    } else if (st == torch::headeronly::ScalarType::Half) {
        launch_exact_loop_forward<__half, true>(
            x_clean_c, i_first_c, i_update_c, delta_t_c, alpha_d_c, f_min_c, beta_c,
            x_hat_out, reinterpret_cast<float*>(v_hat_out.data_ptr()), eps, stream
        );
    } else if (st == torch::headeronly::ScalarType::BFloat16) {
        launch_exact_loop_forward<__nv_bfloat16, true>(
            x_clean_c, i_first_c, i_update_c, delta_t_c, alpha_d_c, f_min_c, beta_c,
            x_hat_out, reinterpret_cast<float*>(v_hat_out.data_ptr()), eps, stream
        );
    } else if (st == torch::headeronly::ScalarType::Double) {
        launch_exact_loop_forward<double, true>(
            x_clean_c, i_first_c, i_update_c, delta_t_c, alpha_d_c, f_min_c, beta_c,
            x_hat_out, reinterpret_cast<double*>(v_hat_out.data_ptr()), eps, stream
        );
    }

    return std::make_tuple(x_hat_out, v_hat_out);
}

torch::stable::Tensor exact_loop_cuda_forward_infer(
    const torch::stable::Tensor& x_clean,
    const torch::stable::Tensor& i_first,
    const torch::stable::Tensor& i_update,
    const torch::stable::Tensor& delta_t,
    const torch::stable::Tensor& alpha_d,
    const torch::stable::Tensor& f_min,
    const torch::stable::Tensor& beta,
    double eps
) {
    validate_common_inputs(x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps);

    const int device = static_cast<int>(x_clean.get_device_index());
    torch::stable::accelerator::DeviceGuard guard(device);

    const torch::stable::Tensor x_clean_c = ensure_contiguous(x_clean);
    const torch::stable::Tensor i_first_c = ensure_contiguous(i_first);
    const torch::stable::Tensor i_update_c = ensure_contiguous(i_update);
    const torch::stable::Tensor delta_t_c = ensure_contiguous(delta_t);
    const torch::stable::Tensor alpha_d_c = ensure_contiguous(alpha_d);
    const torch::stable::Tensor f_min_c = ensure_contiguous(f_min);
    const torch::stable::Tensor beta_c = ensure_contiguous(beta);

    const auto xs = x_clean_c.sizes();
    const int64_t N = xs[0];
    const int64_t C = xs[1];
    const int64_t T = xs[2];
    const auto st = x_clean_c.scalar_type();

    torch::stable::Tensor x_hat_out = torch::stable::empty_like(x_clean_c);

    if (N == 0 || C == 0 || T == 0) {
        return x_hat_out;
    }

    void* stream_ptr = nullptr;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(device, &stream_ptr));
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);

    if (st == torch::headeronly::ScalarType::Float) {
        launch_exact_loop_forward<float, false>(
            x_clean_c, i_first_c, i_update_c, delta_t_c, alpha_d_c, f_min_c, beta_c,
            x_hat_out, nullptr, eps, stream
        );
    } else if (st == torch::headeronly::ScalarType::Half) {
        launch_exact_loop_forward<__half, false>(
            x_clean_c, i_first_c, i_update_c, delta_t_c, alpha_d_c, f_min_c, beta_c,
            x_hat_out, nullptr, eps, stream
        );
    } else if (st == torch::headeronly::ScalarType::BFloat16) {
        launch_exact_loop_forward<__nv_bfloat16, false>(
            x_clean_c, i_first_c, i_update_c, delta_t_c, alpha_d_c, f_min_c, beta_c,
            x_hat_out, nullptr, eps, stream
        );
    } else if (st == torch::headeronly::ScalarType::Double) {
        launch_exact_loop_forward<double, false>(
            x_clean_c, i_first_c, i_update_c, delta_t_c, alpha_d_c, f_min_c, beta_c,
            x_hat_out, nullptr, eps, stream
        );
    }

    return x_hat_out;
}

std::tuple<
    torch::stable::Tensor,
    torch::stable::Tensor,
    torch::stable::Tensor,
    torch::stable::Tensor
> exact_loop_cuda_backward(
    const torch::stable::Tensor& x_clean,
    const torch::stable::Tensor& i_first,
    const torch::stable::Tensor& i_update,
    const torch::stable::Tensor& delta_t,
    const torch::stable::Tensor& alpha_d,
    const torch::stable::Tensor& f_min,
    const torch::stable::Tensor& beta,
    const torch::stable::Tensor& x_hat_out,
    const torch::stable::Tensor& v_hat_out,
    const torch::stable::Tensor& grad_output,
    double eps
) {
    validate_common_inputs(x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps);

    const auto dev = x_clean.get_device_index();
    const auto st = x_clean.scalar_type();
    const auto acc_st = acc_scalar_type(st);
    const auto xs = x_clean.sizes();
    const int64_t N = xs[0];
    const int64_t C = xs[1];
    const int64_t T = xs[2];

    STD_TORCH_CHECK(x_hat_out.is_cuda() && x_hat_out.get_device_index() == dev, "x_hat_out must be on the same CUDA device");
    STD_TORCH_CHECK(v_hat_out.is_cuda() && v_hat_out.get_device_index() == dev, "v_hat_out must be on the same CUDA device");
    STD_TORCH_CHECK(grad_output.is_cuda() && grad_output.get_device_index() == dev, "grad_output must be on the same CUDA device");
    STD_TORCH_CHECK(x_hat_out.scalar_type() == st, "x_hat_out dtype must match x_clean");
    STD_TORCH_CHECK(v_hat_out.scalar_type() == acc_st, "v_hat_out dtype must match compute dtype");
    STD_TORCH_CHECK(grad_output.scalar_type() == st, "grad_output dtype must match x_clean");
    STD_TORCH_CHECK(x_hat_out.dim() == 3 && x_hat_out.sizes()[0] == N && x_hat_out.sizes()[1] == C && x_hat_out.sizes()[2] == T, "x_hat_out shape mismatch");
    STD_TORCH_CHECK(v_hat_out.dim() == 3 && v_hat_out.sizes()[0] == N && v_hat_out.sizes()[1] == C && v_hat_out.sizes()[2] == T, "v_hat_out shape mismatch");
    STD_TORCH_CHECK(grad_output.dim() == 3 && grad_output.sizes()[0] == N && grad_output.sizes()[1] == C && grad_output.sizes()[2] == T, "grad_output shape mismatch");

    const int device = static_cast<int>(dev);
    torch::stable::accelerator::DeviceGuard guard(device);

    const torch::stable::Tensor x_clean_c = ensure_contiguous(x_clean);
    const torch::stable::Tensor i_first_c = ensure_contiguous(i_first);
    const torch::stable::Tensor i_update_c = ensure_contiguous(i_update);
    const torch::stable::Tensor delta_t_c = ensure_contiguous(delta_t);
    const torch::stable::Tensor alpha_d_c = ensure_contiguous(alpha_d);
    const torch::stable::Tensor f_min_c = ensure_contiguous(f_min);
    const torch::stable::Tensor beta_c = ensure_contiguous(beta);
    const torch::stable::Tensor x_hat_out_c = ensure_contiguous(x_hat_out);
    const torch::stable::Tensor v_hat_out_c = ensure_contiguous(v_hat_out);
    const torch::stable::Tensor grad_output_c = ensure_contiguous(grad_output);

    torch::stable::Tensor d_x_clean = torch::stable::empty_like(x_clean_c);
    torch::stable::Tensor d_alpha_d = torch::stable::empty_like(alpha_d_c);

    if (N == 0 || C == 0 || T == 0) {
        torch::stable::Tensor d_f_min_nc = torch::stable::new_zeros(x_clean_c, {N, C}, acc_st);
        torch::stable::Tensor d_beta_nc = torch::stable::new_zeros(x_clean_c, {N, C}, acc_st);
        return std::make_tuple(d_x_clean, d_alpha_d, d_f_min_nc, d_beta_nc);
    }

    torch::stable::Tensor d_f_min_nc = torch::stable::new_empty(x_clean_c, {N, C}, acc_st);
    torch::stable::Tensor d_beta_nc = torch::stable::new_empty(x_clean_c, {N, C}, acc_st);

    void* stream_ptr = nullptr;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(device, &stream_ptr));
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);

    if (st == torch::headeronly::ScalarType::Float) {
        launch_exact_loop_backward<float>(
            x_clean_c, i_first_c, i_update_c, delta_t_c, alpha_d_c, f_min_c, beta_c,
            x_hat_out_c, v_hat_out_c, grad_output_c,
            d_x_clean, d_alpha_d, d_f_min_nc, d_beta_nc, eps, stream
        );
    } else if (st == torch::headeronly::ScalarType::Half) {
        launch_exact_loop_backward<__half>(
            x_clean_c, i_first_c, i_update_c, delta_t_c, alpha_d_c, f_min_c, beta_c,
            x_hat_out_c, v_hat_out_c, grad_output_c,
            d_x_clean, d_alpha_d, d_f_min_nc, d_beta_nc, eps, stream
        );
    } else if (st == torch::headeronly::ScalarType::BFloat16) {
        launch_exact_loop_backward<__nv_bfloat16>(
            x_clean_c, i_first_c, i_update_c, delta_t_c, alpha_d_c, f_min_c, beta_c,
            x_hat_out_c, v_hat_out_c, grad_output_c,
            d_x_clean, d_alpha_d, d_f_min_nc, d_beta_nc, eps, stream
        );
    } else if (st == torch::headeronly::ScalarType::Double) {
        launch_exact_loop_backward<double>(
            x_clean_c, i_first_c, i_update_c, delta_t_c, alpha_d_c, f_min_c, beta_c,
            x_hat_out_c, v_hat_out_c, grad_output_c,
            d_x_clean, d_alpha_d, d_f_min_nc, d_beta_nc, eps, stream
        );
    }

    return std::make_tuple(d_x_clean, d_alpha_d, d_f_min_nc, d_beta_nc);
}

} // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(torchoef, m) {
    m.def(
        "exact_loop_cuda_forward("
        "Tensor x_clean, Tensor i_first, Tensor i_update, Tensor delta_t, "
        "Tensor alpha_d, Tensor f_min, Tensor beta, float eps"
        ") -> (Tensor, Tensor)"
    );
    m.def(
        "exact_loop_cuda_forward_infer("
        "Tensor x_clean, Tensor i_first, Tensor i_update, Tensor delta_t, "
        "Tensor alpha_d, Tensor f_min, Tensor beta, float eps"
        ") -> Tensor"
    );
    m.def(
        "exact_loop_cuda_backward("
        "Tensor x_clean, Tensor i_first, Tensor i_update, Tensor delta_t, "
        "Tensor alpha_d, Tensor f_min, Tensor beta, "
        "Tensor x_hat_out, Tensor v_hat_out, Tensor grad_output, float eps"
        ") -> (Tensor, Tensor, Tensor, Tensor)"
    );
}

STABLE_TORCH_LIBRARY_IMPL(torchoef, CUDA, m) {
    m.impl("exact_loop_cuda_forward", TORCH_BOX(&exact_loop_cuda_forward));
    m.impl("exact_loop_cuda_forward_infer", TORCH_BOX(&exact_loop_cuda_forward_infer));
    m.impl("exact_loop_cuda_backward", TORCH_BOX(&exact_loop_cuda_backward));
}
