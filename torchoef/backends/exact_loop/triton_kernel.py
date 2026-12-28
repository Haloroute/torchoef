import warnings

import torch
from torch import Tensor
from torch.library import custom_op

import triton
import triton.language as tl


_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_WARNED_BF16_DEVICES: set[int] = set()


def _maybe_warn_bf16(tensor: Tensor) -> None:
    if tensor.dtype != torch.bfloat16:
        return
    dev_idx = tensor.device.index or 0
    if dev_idx not in _WARNED_BF16_DEVICES:
        major, _ = torch.cuda.get_device_capability(dev_idx)
        if major < 8:
            _WARNED_BF16_DEVICES.add(dev_idx)
            warnings.warn(
                f"bfloat16 on CUDA device {dev_idx} (SM {major}.x < 8.0) uses software emulation.",
                UserWarning,
                stacklevel=3,
            )


def _acc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def _nc_bucket(nc: int) -> int:
    if nc <= 64:
        return 64
    if nc <= 4096:
        return 4096
    return 65536


# ---------------------------------------------------------------------------
# Triton tile & recurrence helpers
# ---------------------------------------------------------------------------

@triton.jit
def _hypot(v, eps, one):
    av = tl.abs(v)
    hi = tl.maximum(av, eps)
    lo = tl.minimum(av, eps)
    r = lo / hi
    return hi * tl.sqrt(one + r * r)


@triton.jit
def _split8(a):
    BLOCK_NC: tl.constexpr = a.shape[0]
    a4_0, a4_1 = tl.split(tl.reshape(a, (BLOCK_NC, 4, 2)))
    e2_0, e2_1 = tl.split(tl.reshape(a4_0, (BLOCK_NC, 2, 2)))
    o2_0, o2_1 = tl.split(tl.reshape(a4_1, (BLOCK_NC, 2, 2)))
    x0, x4 = tl.split(e2_0)
    x2, x6 = tl.split(e2_1)
    x1, x5 = tl.split(o2_0)
    x3, x7 = tl.split(o2_1)
    return x0, x1, x2, x3, x4, x5, x6, x7


@triton.jit
def _join8(x0, x1, x2, x3, x4, x5, x6, x7):
    BLOCK_NC: tl.constexpr = x0.shape[0]
    e2_0 = tl.join(x0, x4)
    e2_1 = tl.join(x2, x6)
    o2_0 = tl.join(x1, x5)
    o2_1 = tl.join(x3, x7)
    a4_0 = tl.reshape(tl.join(e2_0, e2_1), (BLOCK_NC, 4))
    a4_1 = tl.reshape(tl.join(o2_0, o2_1), (BLOCK_NC, 4))
    return tl.reshape(tl.join(a4_0, a4_1), (BLOCK_NC, 8))


@triton.jit
def _halves16(a):
    BLOCK_NC: tl.constexpr = a.shape[0]
    lo, hi = tl.split(tl.permute(tl.reshape(a, (BLOCK_NC, 2, 8)), (0, 2, 1)))
    return lo, hi


@triton.jit
def _concat16(lo, hi):
    BLOCK_NC: tl.constexpr = lo.shape[0]
    return tl.reshape(tl.permute(tl.join(lo, hi), (0, 2, 1)), (BLOCK_NC, 16))


@triton.jit
def _step_fwd(x_hat, v_hat, x_t, is_f, is_u, dt, ad, f_min, beta, eps_v, two_pi, one):
    do_u = is_u & (~is_f)
    dt_safe = tl.where(do_u, dt, one)
    v_raw = (x_t - x_hat) / dt_safe
    v_upd = ad * v_raw + (one - ad) * v_hat
    v_hat = tl.where(do_u, v_upd, v_hat)

    h = _hypot(v_hat, eps_v, one)
    f_c = f_min + beta * h
    u_x = f_c * (two_pi * dt_safe)
    alpha_x = u_x / (one + u_x)
    x_upd = alpha_x * x_t + (one - alpha_x) * x_hat
    x_hat = tl.where(is_f, x_t, tl.where(do_u, x_upd, x_hat))
    return x_hat, v_hat


@triton.jit
def _fwd_chunk8(x_hat, v_hat, x_t, is_f, is_u, dt, ad, f_min, beta, eps_v, two_pi, one):
    x0, x1, x2, x3, x4, x5, x6, x7 = _split8(x_t)
    f0, f1, f2, f3, f4, f5, f6, f7 = _split8(is_f)
    u0, u1, u2, u3, u4, u5, u6, u7 = _split8(is_u)
    d0, d1, d2, d3, d4, d5, d6, d7 = _split8(dt)
    a0, a1, a2, a3, a4, a5, a6, a7 = _split8(ad)

    x_hat, v_hat = _step_fwd(x_hat, v_hat, x0, f0, u0, d0, a0, f_min, beta, eps_v, two_pi, one); xo0, vo0 = x_hat, v_hat
    x_hat, v_hat = _step_fwd(x_hat, v_hat, x1, f1, u1, d1, a1, f_min, beta, eps_v, two_pi, one); xo1, vo1 = x_hat, v_hat
    x_hat, v_hat = _step_fwd(x_hat, v_hat, x2, f2, u2, d2, a2, f_min, beta, eps_v, two_pi, one); xo2, vo2 = x_hat, v_hat
    x_hat, v_hat = _step_fwd(x_hat, v_hat, x3, f3, u3, d3, a3, f_min, beta, eps_v, two_pi, one); xo3, vo3 = x_hat, v_hat
    x_hat, v_hat = _step_fwd(x_hat, v_hat, x4, f4, u4, d4, a4, f_min, beta, eps_v, two_pi, one); xo4, vo4 = x_hat, v_hat
    x_hat, v_hat = _step_fwd(x_hat, v_hat, x5, f5, u5, d5, a5, f_min, beta, eps_v, two_pi, one); xo5, vo5 = x_hat, v_hat
    x_hat, v_hat = _step_fwd(x_hat, v_hat, x6, f6, u6, d6, a6, f_min, beta, eps_v, two_pi, one); xo6, vo6 = x_hat, v_hat
    x_hat, v_hat = _step_fwd(x_hat, v_hat, x7, f7, u7, d7, a7, f_min, beta, eps_v, two_pi, one); xo7, vo7 = x_hat, v_hat

    return (
        x_hat,
        v_hat,
        _join8(xo0, xo1, xo2, xo3, xo4, xo5, xo6, xo7),
        _join8(vo0, vo1, vo2, vo3, vo4, vo5, vo6, vo7),
    )


@triton.jit
def _step_bwd(
    adj_x, adj_v, acc_fmin, acc_beta,
    grad_out, x_t, x_prev, v_prev, v_curr, is_f, is_u, dt, ad,
    f_min, beta, eps_v, two_pi, one, zero,
):
    g_x = adj_x + grad_out
    g_v = adj_v
    do_u = is_u & (~is_f)
    dt_safe = tl.where(do_u, dt, one)

    two_pi_dt = two_pi * dt_safe
    h = _hypot(v_curr, eps_v, one)
    f_c = f_min + beta * h
    u_x = f_c * two_pi_dt
    inv_1pux = one / (one + u_x)
    alpha_x = u_x * inv_1pux

    dx_diff = x_t - x_prev
    d_alpha_x = g_x * dx_diff
    d_x_direct = g_x * alpha_x
    d_x_prev_direct = g_x * (one - alpha_x)
    d_f_c = d_alpha_x * inv_1pux * inv_1pux * two_pi_dt

    acc_fmin = tl.where(do_u, acc_fmin + d_f_c, acc_fmin)
    acc_beta = tl.where(do_u, acc_beta + d_f_c * h, acc_beta)

    g_v_total = g_v + d_f_c * beta * (v_curr / h)
    v_raw = dx_diff / dt_safe
    d_ad_u = g_v_total * (v_raw - v_prev)
    d_x_from_v = (g_v_total * ad) / dt_safe
    d_x_u = d_x_direct + d_x_from_v
    adj_x_u = d_x_prev_direct - d_x_from_v
    adj_v_u = g_v_total * (one - ad)

    d_x = tl.where(is_f, g_x, tl.where(do_u, d_x_u, zero))
    d_ad = tl.where(do_u, d_ad_u, zero)
    new_adj_x = tl.where(is_f, zero, tl.where(do_u, adj_x_u, g_x))
    new_adj_v = tl.where(do_u, adj_v_u, g_v)
    return new_adj_x, new_adj_v, acc_fmin, acc_beta, d_x, d_ad


@triton.jit
def _bwd_chunk8(
    adj_x, adj_v, acc_fmin, acc_beta,
    x_t, is_f, is_u, dt, ad, gout, xp, vh, vp_edge,
    f_min, beta, eps_v, two_pi, one, zero,
):
    x0, x1, x2, x3, x4, x5, x6, x7 = _split8(x_t)
    f0, f1, f2, f3, f4, f5, f6, f7 = _split8(is_f)
    u0, u1, u2, u3, u4, u5, u6, u7 = _split8(is_u)
    d0, d1, d2, d3, d4, d5, d6, d7 = _split8(dt)
    a0, a1, a2, a3, a4, a5, a6, a7 = _split8(ad)
    g0, g1, g2, g3, g4, g5, g6, g7 = _split8(gout)
    xp0, xp1, xp2, xp3, xp4, xp5, xp6, xp7 = _split8(xp)
    vh0, vh1, vh2, vh3, vh4, vh5, vh6, vh7 = _split8(vh)

    adj_x, adj_v, acc_fmin, acc_beta, dx7, da7 = _step_bwd(
        adj_x, adj_v, acc_fmin, acc_beta, g7, x7, xp7, vh6, vh7, f7, u7, d7, a7, f_min, beta, eps_v, two_pi, one, zero
    )
    adj_x, adj_v, acc_fmin, acc_beta, dx6, da6 = _step_bwd(
        adj_x, adj_v, acc_fmin, acc_beta, g6, x6, xp6, vh5, vh6, f6, u6, d6, a6, f_min, beta, eps_v, two_pi, one, zero
    )
    adj_x, adj_v, acc_fmin, acc_beta, dx5, da5 = _step_bwd(
        adj_x, adj_v, acc_fmin, acc_beta, g5, x5, xp5, vh4, vh5, f5, u5, d5, a5, f_min, beta, eps_v, two_pi, one, zero
    )
    adj_x, adj_v, acc_fmin, acc_beta, dx4, da4 = _step_bwd(
        adj_x, adj_v, acc_fmin, acc_beta, g4, x4, xp4, vh3, vh4, f4, u4, d4, a4, f_min, beta, eps_v, two_pi, one, zero
    )
    adj_x, adj_v, acc_fmin, acc_beta, dx3, da3 = _step_bwd(
        adj_x, adj_v, acc_fmin, acc_beta, g3, x3, xp3, vh2, vh3, f3, u3, d3, a3, f_min, beta, eps_v, two_pi, one, zero
    )
    adj_x, adj_v, acc_fmin, acc_beta, dx2, da2 = _step_bwd(
        adj_x, adj_v, acc_fmin, acc_beta, g2, x2, xp2, vh1, vh2, f2, u2, d2, a2, f_min, beta, eps_v, two_pi, one, zero
    )
    adj_x, adj_v, acc_fmin, acc_beta, dx1, da1 = _step_bwd(
        adj_x, adj_v, acc_fmin, acc_beta, g1, x1, xp1, vh0, vh1, f1, u1, d1, a1, f_min, beta, eps_v, two_pi, one, zero
    )
    adj_x, adj_v, acc_fmin, acc_beta, dx0, da0 = _step_bwd(
        adj_x, adj_v, acc_fmin, acc_beta, g0, x0, xp0, vp_edge, vh0, f0, u0, d0, a0, f_min, beta, eps_v, two_pi, one, zero
    )
    return (
        adj_x,
        adj_v,
        acc_fmin,
        acc_beta,
        _join8(dx0, dx1, dx2, dx3, dx4, dx5, dx6, dx7),
        _join8(da0, da1, da2, da3, da4, da5, da6, da7),
    )


# ---------------------------------------------------------------------------
# Autotuned forward and backward fused kernels
# ---------------------------------------------------------------------------

def _prune_fwd_configs(configs, named_args, **kwargs):
    nc = named_args.get("NC", kwargs.get("NC", 1))
    is_fp64 = kwargs.get("IS_FP64", named_args.get("IS_FP64", False))
    max_bnc = max(8, triton.next_power_of_2(nc))
    pruned = []
    for cfg in configs:
        bnc = cfg.kwargs["BLOCK_NC"]
        bt = cfg.kwargs["BLOCK_T"]
        if bnc > max_bnc:
            continue
        if is_fp64 and bnc * bt > 128:
            continue
        if not is_fp64 and bt < 16:
            continue
        pruned.append(cfg)
    return pruned or configs[:1]


def _prune_bwd_configs(configs, named_args, **kwargs):
    nc = named_args.get("NC", kwargs.get("NC", 1))
    is_fp64 = kwargs.get("IS_FP64", named_args.get("IS_FP64", False))
    max_bnc = max(8, triton.next_power_of_2(nc))
    pruned = []
    for cfg in configs:
        bnc = cfg.kwargs["BLOCK_NC"]
        bt = cfg.kwargs["BLOCK_T"]
        if bnc > max_bnc:
            continue
        if is_fp64 and bnc * bt > 128:
            continue
        pruned.append(cfg)
    return pruned or configs[:1]


_FWD_CONFIGS = [
    triton.Config({"BLOCK_NC": 8, "BLOCK_T": 8}, num_warps=1),
    triton.Config({"BLOCK_NC": 8, "BLOCK_T": 16}, num_warps=1),
    triton.Config({"BLOCK_NC": 16, "BLOCK_T": 16}, num_warps=1),
    triton.Config({"BLOCK_NC": 32, "BLOCK_T": 16}, num_warps=1),
]

_BWD_CONFIGS = [
    triton.Config({"BLOCK_NC": 8, "BLOCK_T": 8}, num_warps=1),
    triton.Config({"BLOCK_NC": 16, "BLOCK_T": 8}, num_warps=1),
    triton.Config({"BLOCK_NC": 32, "BLOCK_T": 8}, num_warps=1),
    triton.Config({"BLOCK_NC": 8, "BLOCK_T": 16}, num_warps=1),
]


@triton.autotune(
    configs=_FWD_CONFIGS,
    key=["nc_bucket", "IS_FP64"],
    prune_configs_by={"early_config_prune": _prune_fwd_configs},
)
@triton.jit
def _exact_loop_fwd_kernel(
    x_ptr,
    first_ptr,
    upd_ptr,
    dt_ptr,
    ad_ptr,
    fmin_ptr,
    beta_ptr,
    xout_ptr,
    vout_ptr,
    NC,
    C,
    T,
    stride_first_n,
    stride_first_c,
    stride_upd_n,
    stride_upd_c,
    stride_dt_n,
    stride_dt_c,
    eps: tl.float64,
    nc_bucket,
    IS_FP64: tl.constexpr,
    SAVE_V_HAT: tl.constexpr,
    BLOCK_NC: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    acc_dtype: tl.constexpr = tl.float64 if IS_FP64 else tl.float32

    pid = tl.program_id(0)
    nc = pid * BLOCK_NC + tl.arange(0, BLOCK_NC)
    mask_nc = nc < NC
    n = nc // C
    c = nc - n * C

    f_min = tl.load(fmin_ptr + c, mask=mask_nc, other=0.0).to(acc_dtype)
    beta = tl.load(beta_ptr + c, mask=mask_nc, other=0.0).to(acc_dtype)
    eps_v = eps.to(acc_dtype)
    two_pi = tl.full((), 6.283185307179586, dtype=acc_dtype)
    one = tl.full((), 1.0, dtype=acc_dtype)

    n64 = n.to(tl.int64)
    c64 = c.to(tl.int64)
    base_nc = nc.to(tl.int64) * T
    base_first = n64 * stride_first_n + c64 * stride_first_c
    base_upd = n64 * stride_upd_n + c64 * stride_upd_c
    base_dt = n64 * stride_dt_n + c64 * stride_dt_c

    t_idx = tl.arange(0, BLOCK_T)
    x_hat = tl.zeros((BLOCK_NC,), dtype=acc_dtype)
    v_hat = tl.zeros((BLOCK_NC,), dtype=acc_dtype)

    for t0 in range(0, T, BLOCK_T):
        ts = t0 + t_idx
        m2d = mask_nc[:, None] & (ts[None, :] < T)
        off = base_nc[:, None] + ts[None, :]
        off_f = base_first[:, None] + ts[None, :]
        off_u = base_upd[:, None] + ts[None, :]
        off_d = base_dt[:, None] + ts[None, :]

        x_t = tl.load(x_ptr + off, mask=m2d, other=0.0).to(acc_dtype)
        is_f = tl.load(first_ptr + off_f, mask=m2d, other=0) != 0
        is_u = tl.load(upd_ptr + off_u, mask=m2d, other=0) != 0
        dt = tl.load(dt_ptr + off_d, mask=m2d, other=1.0).to(acc_dtype)
        ad = tl.load(ad_ptr + off, mask=m2d, other=0.0).to(acc_dtype)

        if BLOCK_T == 8:
            x_hat, v_hat, x_out, v_out = _fwd_chunk8(
                x_hat, v_hat, x_t, is_f, is_u, dt, ad, f_min, beta, eps_v, two_pi, one
            )
        else:
            x_lo, x_hi = _halves16(x_t)
            f_lo, f_hi = _halves16(is_f)
            u_lo, u_hi = _halves16(is_u)
            d_lo, d_hi = _halves16(dt)
            a_lo, a_hi = _halves16(ad)
            x_hat, v_hat, xo_lo, vo_lo = _fwd_chunk8(
                x_hat, v_hat, x_lo, f_lo, u_lo, d_lo, a_lo, f_min, beta, eps_v, two_pi, one
            )
            x_hat, v_hat, xo_hi, vo_hi = _fwd_chunk8(
                x_hat, v_hat, x_hi, f_hi, u_hi, d_hi, a_hi, f_min, beta, eps_v, two_pi, one
            )
            x_out = _concat16(xo_lo, xo_hi)
            if SAVE_V_HAT:
                v_out = _concat16(vo_lo, vo_hi)

        tl.store(xout_ptr + off, x_out, mask=m2d)
        if SAVE_V_HAT:
            tl.store(vout_ptr + off, v_out, mask=m2d)


@triton.autotune(
    configs=_BWD_CONFIGS,
    key=["nc_bucket", "IS_FP64"],
    prune_configs_by={"early_config_prune": _prune_bwd_configs},
)
@triton.jit
def _exact_loop_bwd_kernel(
    x_ptr,
    first_ptr,
    upd_ptr,
    dt_ptr,
    ad_ptr,
    fmin_ptr,
    beta_ptr,
    xhat_ptr,
    vhat_ptr,
    gout_ptr,
    dx_ptr,
    dad_ptr,
    dfmin_ptr,
    dbeta_ptr,
    NC,
    C,
    T,
    stride_first_n,
    stride_first_c,
    stride_upd_n,
    stride_upd_c,
    stride_dt_n,
    stride_dt_c,
    eps: tl.float64,
    nc_bucket,
    IS_FP64: tl.constexpr,
    BLOCK_NC: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    acc_dtype: tl.constexpr = tl.float64 if IS_FP64 else tl.float32

    pid = tl.program_id(0)
    nc = pid * BLOCK_NC + tl.arange(0, BLOCK_NC)
    mask_nc = nc < NC
    n = nc // C
    c = nc - n * C

    f_min = tl.load(fmin_ptr + c, mask=mask_nc, other=0.0).to(acc_dtype)
    beta = tl.load(beta_ptr + c, mask=mask_nc, other=0.0).to(acc_dtype)
    eps_v = eps.to(acc_dtype)
    two_pi = tl.full((), 6.283185307179586, dtype=acc_dtype)
    one = tl.full((), 1.0, dtype=acc_dtype)
    zero = tl.full((), 0.0, dtype=acc_dtype)

    n64 = n.to(tl.int64)
    c64 = c.to(tl.int64)
    base_nc = nc.to(tl.int64) * T
    base_first = n64 * stride_first_n + c64 * stride_first_c
    base_upd = n64 * stride_upd_n + c64 * stride_upd_c
    base_dt = n64 * stride_dt_n + c64 * stride_dt_c

    t_idx = tl.arange(0, BLOCK_T)
    adj_x = tl.zeros((BLOCK_NC,), dtype=acc_dtype)
    adj_v = tl.zeros((BLOCK_NC,), dtype=acc_dtype)
    acc_fmin = tl.zeros((BLOCK_NC,), dtype=acc_dtype)
    acc_beta = tl.zeros((BLOCK_NC,), dtype=acc_dtype)

    n_blocks = tl.cdiv(T, BLOCK_T)
    for b in range(n_blocks):
        t0 = (n_blocks - 1 - b) * BLOCK_T
        ts = t0 + t_idx
        in_t = ts < T
        m2d = mask_nc[:, None] & in_t[None, :]
        m2d_prev = mask_nc[:, None] & ((ts > 0) & in_t)[None, :]
        off = base_nc[:, None] + ts[None, :]
        off_prev = base_nc[:, None] + (ts - 1)[None, :]
        off_f = base_first[:, None] + ts[None, :]
        off_u = base_upd[:, None] + ts[None, :]
        off_d = base_dt[:, None] + ts[None, :]

        x_t = tl.load(x_ptr + off, mask=m2d, other=0.0).to(acc_dtype)
        is_f = tl.load(first_ptr + off_f, mask=m2d, other=0) != 0
        is_u = tl.load(upd_ptr + off_u, mask=m2d, other=0) != 0
        dt = tl.load(dt_ptr + off_d, mask=m2d, other=1.0).to(acc_dtype)
        ad = tl.load(ad_ptr + off, mask=m2d, other=0.0).to(acc_dtype)
        gout = tl.load(gout_ptr + off, mask=m2d, other=0.0).to(acc_dtype)
        xp = tl.load(xhat_ptr + off_prev, mask=m2d_prev, other=0.0).to(acc_dtype)
        vh = tl.load(vhat_ptr + off, mask=m2d, other=0.0).to(acc_dtype)
        vp_edge = tl.load(vhat_ptr + base_nc + (t0 - 1), mask=(t0 > 0) & mask_nc, other=0.0).to(acc_dtype)

        if BLOCK_T == 8:
            adj_x, adj_v, acc_fmin, acc_beta, dx_out, da_out = _bwd_chunk8(
                adj_x, adj_v, acc_fmin, acc_beta,
                x_t, is_f, is_u, dt, ad, gout, xp, vh, vp_edge,
                f_min, beta, eps_v, two_pi, one, zero,
            )
        else:
            x_lo, x_hi = _halves16(x_t)
            f_lo, f_hi = _halves16(is_f)
            u_lo, u_hi = _halves16(is_u)
            d_lo, d_hi = _halves16(dt)
            a_lo, a_hi = _halves16(ad)
            g_lo, g_hi = _halves16(gout)
            xp_lo, xp_hi = _halves16(xp)
            vh_lo, vh_hi = _halves16(vh)

            # Edge velocity for hi[0] is lo[7] (which is at t0 + 7)
            vp_mid = tl.load(
                vhat_ptr + base_nc + (t0 + 7),
                mask=((t0 + 7) < T) & mask_nc,
                other=0.0,
            ).to(acc_dtype)

            adj_x, adj_v, acc_fmin, acc_beta, dx_hi, da_hi = _bwd_chunk8(
                adj_x, adj_v, acc_fmin, acc_beta,
                x_hi, f_hi, u_hi, d_hi, a_hi, g_hi, xp_hi, vh_hi, vp_mid,
                f_min, beta, eps_v, two_pi, one, zero,
            )
            adj_x, adj_v, acc_fmin, acc_beta, dx_lo, da_lo = _bwd_chunk8(
                adj_x, adj_v, acc_fmin, acc_beta,
                x_lo, f_lo, u_lo, d_lo, a_lo, g_lo, xp_lo, vh_lo, vp_edge,
                f_min, beta, eps_v, two_pi, one, zero,
            )
            dx_out = _concat16(dx_lo, dx_hi)
            da_out = _concat16(da_lo, da_hi)

        tl.store(dx_ptr + off, dx_out, mask=m2d)
        tl.store(dad_ptr + off, da_out, mask=m2d)

    tl.store(dfmin_ptr + nc, acc_fmin, mask=mask_nc)
    tl.store(dbeta_ptr + nc, acc_beta, mask=mask_nc)


# ---------------------------------------------------------------------------
# Input validation & custom_op definitions
# ---------------------------------------------------------------------------

def _validate_inputs(
    x_clean: Tensor,
    i_first: Tensor,
    i_update: Tensor,
    delta_t: Tensor,
    alpha_d: Tensor,
    f_min: Tensor,
    beta: Tensor,
    eps: float,
) -> None:
    torch._check(eps > 0.0, lambda: f"eps must be greater than 0, got {eps}")
    torch._check(x_clean.ndim == 3, lambda: f"x_clean must be 3D (N, C, T), got shape {tuple(x_clean.shape)}")
    N, C, T = x_clean.shape
    dev = x_clean.device
    dtype = x_clean.dtype

    torch._check(x_clean.is_cuda, lambda: f"x_clean must be on CUDA, got {dev}")
    torch._check(
        dtype in _SUPPORTED_DTYPES,
        lambda: f"Unsupported dtype {dtype}; expected one of {_SUPPORTED_DTYPES}",
    )

    for name, t in (
        ("i_first", i_first),
        ("i_update", i_update),
        ("delta_t", delta_t),
    ):
        torch._check(t.ndim == 3, lambda n=name, s=t.shape: f"{n} must be 3D, got shape {tuple(s)}")
        torch._check(
            t.shape[0] == N and t.shape[2] == T and (t.shape[1] == 1 or t.shape[1] == C),
            lambda n=name, s=t.shape: f"{n} must have shape ({N}, 1, {T}) or ({N}, {C}, {T}), got {tuple(s)}",
        )
        torch._check(t.is_cuda and t.device == dev, lambda n=name, d=t.device: f"{n} must be on {dev}, got {d}")

    torch._check(i_first.dtype == torch.bool, lambda: f"i_first must be bool, got {i_first.dtype}")
    torch._check(i_update.dtype == torch.bool, lambda: f"i_update must be bool, got {i_update.dtype}")
    torch._check(delta_t.dtype == dtype, lambda: f"delta_t dtype {delta_t.dtype} must match x_clean dtype {dtype}")

    torch._check(alpha_d.shape == (N, C, T), lambda: f"alpha_d must have shape {(N, C, T)}, got {tuple(alpha_d.shape)}")
    torch._check(alpha_d.is_cuda and alpha_d.device == dev, lambda: f"alpha_d must be on {dev}, got {alpha_d.device}")
    torch._check(alpha_d.dtype == dtype, lambda: f"alpha_d dtype {alpha_d.dtype} must match x_clean dtype {dtype}")

    for name, t in (("f_min", f_min), ("beta", beta)):
        torch._check(t.shape == (C,), lambda n=name, s=t.shape: f"{n} must have shape ({C},), got {tuple(s)}")
        torch._check(t.is_cuda and t.device == dev, lambda n=name, d=t.device: f"{n} must be on {dev}, got {d}")
        torch._check(t.dtype == dtype, lambda n=name, dt=t.dtype: f"{n} dtype {dt} must match x_clean dtype {dtype}")


def _mask_strides(t: Tensor, T: int) -> tuple[int, int]:
    m = t.shape[1]
    return m * T, (T if m > 1 else 0)


def _run_forward(
    x_clean: Tensor,
    i_first: Tensor,
    i_update: Tensor,
    delta_t: Tensor,
    alpha_d: Tensor,
    f_min: Tensor,
    beta: Tensor,
    eps: float,
    save_v_hat: bool,
) -> tuple[Tensor, Tensor]:
    _validate_inputs(x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps)

    N, C, T = x_clean.shape
    acc_dt = _acc_dtype(x_clean.dtype)
    if N == 0 or C == 0 or T == 0:
        x_out = torch.empty_like(x_clean, memory_format=torch.contiguous_format)
        v_out = torch.empty((N, C, T) if save_v_hat else (0,), device=x_clean.device, dtype=acc_dt)
        return x_out, v_out

    _maybe_warn_bf16(x_clean)

    x_clean = x_clean.contiguous()
    i_first = i_first.contiguous()
    i_update = i_update.contiguous()
    delta_t = delta_t.contiguous()
    alpha_d = alpha_d.contiguous()
    f_min = f_min.contiguous()
    beta = beta.contiguous()

    x_hat_out = torch.empty_like(x_clean)
    v_hat_out = torch.empty((N, C, T), device=x_clean.device, dtype=acc_dt) if save_v_hat else torch.empty(
        (0,), device=x_clean.device, dtype=acc_dt
    )

    nc = N * C
    sf_n, sf_c = _mask_strides(i_first, T)
    su_n, su_c = _mask_strides(i_update, T)
    sd_n, sd_c = _mask_strides(delta_t, T)

    grid = lambda meta: (triton.cdiv(nc, meta["BLOCK_NC"]),)
    _exact_loop_fwd_kernel[grid](
        x_clean,
        i_first,
        i_update,
        delta_t,
        alpha_d,
        f_min,
        beta,
        x_hat_out,
        v_hat_out,
        nc,
        C,
        T,
        sf_n,
        sf_c,
        su_n,
        su_c,
        sd_n,
        sd_c,
        float(eps),
        _nc_bucket(nc),
        IS_FP64=(x_clean.dtype == torch.float64),
        SAVE_V_HAT=save_v_hat,
    )
    return x_hat_out, v_hat_out


@custom_op("torchoef::exact_loop_triton_forward", mutates_args=())
def exact_loop_triton_forward(
    x_clean: Tensor,
    i_first: Tensor,
    i_update: Tensor,
    delta_t: Tensor,
    alpha_d: Tensor,
    f_min: Tensor,
    beta: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor]:
    return _run_forward(x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps, save_v_hat=True)


@exact_loop_triton_forward.register_fake
def _(
    x_clean: Tensor,
    i_first: Tensor,
    i_update: Tensor,
    delta_t: Tensor,
    alpha_d: Tensor,
    f_min: Tensor,
    beta: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor]:
    _validate_inputs(x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps)
    return (
        torch.empty_like(x_clean, memory_format=torch.contiguous_format),
        torch.empty(x_clean.shape, device=x_clean.device, dtype=_acc_dtype(x_clean.dtype)),
    )


@custom_op("torchoef::exact_loop_triton_forward_infer", mutates_args=())
def exact_loop_triton_forward_infer(
    x_clean: Tensor,
    i_first: Tensor,
    i_update: Tensor,
    delta_t: Tensor,
    alpha_d: Tensor,
    f_min: Tensor,
    beta: Tensor,
    eps: float,
) -> Tensor:
    x_hat_out, _ = _run_forward(x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps, save_v_hat=False)
    return x_hat_out


@exact_loop_triton_forward_infer.register_fake
def _(
    x_clean: Tensor,
    i_first: Tensor,
    i_update: Tensor,
    delta_t: Tensor,
    alpha_d: Tensor,
    f_min: Tensor,
    beta: Tensor,
    eps: float,
) -> Tensor:
    _validate_inputs(x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps)
    return torch.empty_like(x_clean, memory_format=torch.contiguous_format)


@custom_op("torchoef::exact_loop_triton_backward", mutates_args=())
def exact_loop_triton_backward(
    x_clean: Tensor,
    i_first: Tensor,
    i_update: Tensor,
    delta_t: Tensor,
    alpha_d: Tensor,
    f_min: Tensor,
    beta: Tensor,
    x_hat_out: Tensor,
    v_hat_out: Tensor,
    grad_output: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _validate_inputs(x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps)

    N, C, T = x_clean.shape
    dev = x_clean.device
    dtype = x_clean.dtype
    acc_dt = _acc_dtype(dtype)

    torch._check(x_hat_out.shape == (N, C, T) and x_hat_out.device == dev and x_hat_out.dtype == dtype)
    torch._check(v_hat_out.shape == (N, C, T) and v_hat_out.device == dev and v_hat_out.dtype == acc_dt)
    torch._check(grad_output.shape == (N, C, T) and grad_output.device == dev and grad_output.dtype == dtype)

    if N == 0 or C == 0 or T == 0:
        return (
            torch.zeros_like(x_clean, memory_format=torch.contiguous_format),
            torch.zeros_like(alpha_d, memory_format=torch.contiguous_format),
            torch.zeros_like(f_min, memory_format=torch.contiguous_format),
            torch.zeros_like(beta, memory_format=torch.contiguous_format),
        )

    _maybe_warn_bf16(x_clean)

    x_clean = x_clean.contiguous()
    i_first = i_first.contiguous()
    i_update = i_update.contiguous()
    delta_t = delta_t.contiguous()
    alpha_d = alpha_d.contiguous()
    f_min = f_min.contiguous()
    beta = beta.contiguous()
    x_hat_out = x_hat_out.contiguous()
    v_hat_out = v_hat_out.contiguous()
    grad_output = grad_output.contiguous()

    d_x_clean = torch.empty_like(x_clean)
    d_alpha_d = torch.empty_like(alpha_d)
    d_f_min_nc = torch.empty((N, C), device=dev, dtype=acc_dt)
    d_beta_nc = torch.empty((N, C), device=dev, dtype=acc_dt)

    nc = N * C
    sf_n, sf_c = _mask_strides(i_first, T)
    su_n, su_c = _mask_strides(i_update, T)
    sd_n, sd_c = _mask_strides(delta_t, T)

    grid = lambda meta: (triton.cdiv(nc, meta["BLOCK_NC"]),)
    _exact_loop_bwd_kernel[grid](
        x_clean,
        i_first,
        i_update,
        delta_t,
        alpha_d,
        f_min,
        beta,
        x_hat_out,
        v_hat_out,
        grad_output,
        d_x_clean,
        d_alpha_d,
        d_f_min_nc,
        d_beta_nc,
        nc,
        C,
        T,
        sf_n,
        sf_c,
        su_n,
        su_c,
        sd_n,
        sd_c,
        float(eps),
        _nc_bucket(nc),
        IS_FP64=(dtype == torch.float64),
    )

    d_f_min = d_f_min_nc.sum(dim=0).to(f_min.dtype)
    d_beta = d_beta_nc.sum(dim=0).to(beta.dtype)
    return d_x_clean, d_alpha_d, d_f_min, d_beta


@exact_loop_triton_backward.register_fake
def _(
    x_clean: Tensor,
    i_first: Tensor,
    i_update: Tensor,
    delta_t: Tensor,
    alpha_d: Tensor,
    f_min: Tensor,
    beta: Tensor,
    x_hat_out: Tensor,
    v_hat_out: Tensor,
    grad_output: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _validate_inputs(x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps)
    return (
        torch.empty_like(x_clean, memory_format=torch.contiguous_format),
        torch.empty_like(alpha_d, memory_format=torch.contiguous_format),
        torch.empty_like(f_min, memory_format=torch.contiguous_format),
        torch.empty_like(beta, memory_format=torch.contiguous_format),
    )


def _setup_context(ctx, inputs, output):
    x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps = inputs
    x_hat_out, v_hat_out = output
    ctx.save_for_backward(
        x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, x_hat_out, v_hat_out
    )
    ctx.eps = eps


def _backward(ctx, grad_x_hat: Tensor | None, _grad_v_hat: Tensor | None):
    if grad_x_hat is None:
        return (None, None, None, None, None, None, None, None)
    x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, x_hat_out, v_hat_out = (
        ctx.saved_tensors
    )
    d_x_clean, d_alpha_d, d_f_min, d_beta = exact_loop_triton_backward(
        x_clean,
        i_first,
        i_update,
        delta_t,
        alpha_d,
        f_min,
        beta,
        x_hat_out,
        v_hat_out,
        grad_x_hat,
        ctx.eps,
    )
    return (d_x_clean, None, None, None, d_alpha_d, d_f_min, d_beta, None)


exact_loop_triton_forward.register_autograd(_backward, setup_context=_setup_context)


def exact_loop(
    x_clean: Tensor,   # (N, C, T), CUDA, float16 | bfloat16 | float32 | float64
    i_first: Tensor,   # (N, 1, T) or (N, C, T), CUDA, bool
    i_update: Tensor,  # (N, 1, T) or (N, C, T), CUDA, bool
    delta_t: Tensor,   # (N, 1, T) or (N, C, T), CUDA, same dtype as x_clean
    alpha_d: Tensor,   # (N, C, T), CUDA, same dtype as x_clean
    f_min: Tensor,     # (C,), CUDA, same dtype as x_clean
    beta: Tensor,      # (C,), CUDA, same dtype as x_clean
    eps: float,
) -> Tensor:
    """Solve the exact sequential One-Euro filter recurrence using fused Triton GPU kernels.

    Args:
        x_clean (Tensor): Masked-to-zero input signal. Shape ``(N, C, T)``, CUDA.
        i_first (Tensor): Boolean mask of first valid frame per sequence/channel.
            Shape ``(N, 1, T)`` or ``(N, C, T)``, CUDA.
        i_update (Tensor): Boolean mask of subsequent valid frames.
            Shape ``(N, 1, T)`` or ``(N, C, T)``, CUDA.
        delta_t (Tensor): Clamped time step between consecutive valid frames.
            Shape ``(N, 1, T)`` or ``(N, C, T)``, CUDA, same float dtype as ``x_clean``.
        alpha_d (Tensor): Precomputed derivative smoothing factor.
            Shape ``(N, C, T)``, CUDA, same float dtype as ``x_clean``.
        f_min (Tensor): Minimum cutoff frequency per channel. Shape ``(C,)``, CUDA.
        beta (Tensor): Speed coefficient per channel. Shape ``(C,)``, CUDA.
        eps (float): Positive epsilon used in ``hypot(v_hat, eps)``.

    Returns:
        Tensor: Filtered signal tensor of shape ``(N, C, T)``, same dtype as ``x_clean``.
    """
    needs_grad = torch.is_grad_enabled() and (
        x_clean.requires_grad
        or alpha_d.requires_grad
        or f_min.requires_grad
        or beta.requires_grad
    )
    if needs_grad:
        x_hat_out, _ = exact_loop_triton_forward(
            x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps
        )
        return x_hat_out
    return exact_loop_triton_forward_infer(
        x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps
    )
