"""Tests for all custom CUDA C++ exact One-Euro filter loop kernels (`torchoef.backends.exact_loop.cuda_kernel`)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode

from conftest import requires_cuda_ext, sequential_true_oef_ref, tolerances_for_dtype
from torchoef.backends.exact_loop.torch_kernel import exact_loop as ref_exact_loop


pytestmark = [pytest.mark.cuda, requires_cuda_ext]


def _build_exact_loop_inputs_from_raw(
    signal: Tensor,
    mask: Tensor,
    timeline: Tensor,
    f_min: Tensor,
    beta: Tensor,
    f_d: Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Derive exact_loop arguments `(x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta)`."""
    N, C, T = signal.shape
    mask_b = mask.bool()
    if mask_b.ndim == 2:
        mask_b = mask_b.unsqueeze(1)
    tl = timeline.unsqueeze(1)
    f_min_c = f_min.to(signal.dtype)
    beta_c = beta.to(signal.dtype)
    f_d_3d = f_d.to(signal.dtype).unsqueeze(0).unsqueeze(-1)
    eps_t = torch.tensor(eps, device=signal.device, dtype=signal.dtype)

    if T == 0:
        empty_m = torch.empty(mask_b.shape, dtype=torch.bool, device=signal.device)
        empty_dt = torch.empty(mask_b.shape, dtype=signal.dtype, device=signal.device)
        empty_ad = torch.empty((N, C, 0), dtype=signal.dtype, device=signal.device)
        return signal.clone(), empty_m, empty_m.clone(), empty_dt, empty_ad, f_min_c, beta_c

    c_cum = torch.cumsum(mask_b, dim=-1)
    i_first = torch.logical_and(mask_b, c_cum == 1)
    i_update = torch.gt(mask_b, i_first)

    x_clean = torch.where(mask_b, signal, torch.zeros((), device=signal.device, dtype=signal.dtype))
    idx = torch.arange(T, device=signal.device).view(1, 1, T)
    last_valid_idx = torch.cummax(torch.where(mask_b, idx, 0), dim=-1).values
    prev_valid_idx = F.pad(last_valid_idx[:, :, :-1], (1, 0))
    t_prev = tl.expand_as(prev_valid_idx).gather(-1, prev_valid_idx)
    delta_t = torch.where(i_update, (tl - t_prev).clamp_min(eps_t), eps_t).to(signal.dtype)

    two_pi_dt = 2 * torch.pi * delta_t
    u_d = f_d_3d * two_pi_dt
    alpha_d = (u_d / (1 + u_d)).to(signal.dtype)
    return x_clean, i_first, i_update, delta_t, alpha_d, f_min_c, beta_c


def _make_cuda_loop_case(
    N: int,
    C: int,
    T: int,
    *,
    dtype: torch.dtype = torch.float32,
    mask_3d: bool = False,
    mask_pattern: str = "gaps",
    seed: int = 100,
    eps: float = 1e-6,
) -> tuple[
    tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
]:
    """Create reproducible CUDA exact_loop inputs plus raw OEF tensors for ground-truth checks."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    t_len = max(T, 1)
    dt_steps = torch.empty((N, t_len), dtype=torch.float32).uniform_(0.02, 0.06, generator=gen)
    timeline = torch.cumsum(dt_steps, dim=-1)[:, :T].contiguous().to(device="cuda", dtype=dtype)

    if T > 0:
        t_cpu = timeline.to(device="cpu", dtype=torch.float32)
        smooth = torch.sin(2.0 * torch.pi * 0.8 * t_cpu).unsqueeze(1).expand(N, C, T)
        noise = 0.15 * torch.randn((N, C, T), dtype=torch.float32, generator=gen)
        signal = (smooth + noise).to(device="cuda", dtype=dtype)
    else:
        signal = torch.empty((N, C, 0), device="cuda", dtype=dtype)

    f_min = torch.empty((C,), dtype=torch.float32).uniform_(0.5, 2.0, generator=gen).to(device="cuda", dtype=dtype)
    beta = torch.empty((C,), dtype=torch.float32).uniform_(0.05, 0.4, generator=gen).to(device="cuda", dtype=dtype)
    f_d = torch.empty((C,), dtype=torch.float32).uniform_(0.8, 2.5, generator=gen).to(device="cuda", dtype=dtype)

    mask_shape = (N, C, T) if mask_3d else (N, T)
    if T == 0 or N == 0 or (mask_3d and C == 0):
        mask = torch.ones(mask_shape, dtype=torch.bool, device="cuda")
    elif mask_pattern == "all_valid":
        mask = torch.ones(mask_shape, dtype=torch.bool, device="cuda")
    elif mask_pattern == "all_masked":
        mask = torch.zeros(mask_shape, dtype=torch.bool, device="cuda")
    elif mask_pattern == "single_valid":
        mask = torch.zeros(mask_shape, dtype=torch.bool, device="cuda")
        mid = T // 2
        if mask_3d:
            mask[:, :, mid] = True
        else:
            mask[:, mid] = True
    elif mask_pattern == "gaps":
        probs = torch.rand(mask_shape, dtype=torch.float32, generator=gen)
        mask = (probs > 0.25).to(device="cuda")
        if T >= 6 and N >= 1 and (not mask_3d or C >= 1):
            if mask_3d:
                mask[0, 0, :2] = False
                mask[0, 0, T // 2 : T // 2 + 2] = False
                mask[0, 0, -2:] = False
            else:
                mask[0, :2] = False
                mask[0, T // 2 : T // 2 + 2] = False
                mask[0, -2:] = False
    else:
        raise ValueError(f"Unknown mask_pattern: {mask_pattern}")

    loop_inputs = _build_exact_loop_inputs_from_raw(signal, mask, timeline, f_min, beta, f_d, eps=eps)
    raw_inputs = (signal, mask, timeline, f_min, beta, f_d)
    return loop_inputs, raw_inputs


def _run_ref_fp64(
    x_clean: Tensor,
    i_first: Tensor,
    i_update: Tensor,
    delta_t: Tensor,
    alpha_d: Tensor,
    f_min: Tensor,
    beta: Tensor,
    grad_output: Tensor,
    *,
    eps: float,
    ref_device: str = "cpu",
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Run pure-PyTorch `torch_kernel.exact_loop` in float64 for ground-truth forward & backward."""
    xc = x_clean.detach().to(device=ref_device, dtype=torch.float64).requires_grad_(True)
    if_ = i_first.detach().to(device=ref_device, dtype=torch.bool)
    iu = i_update.detach().to(device=ref_device, dtype=torch.bool)
    dt = delta_t.detach().to(device=ref_device, dtype=torch.float64)
    ad = alpha_d.detach().to(device=ref_device, dtype=torch.float64).requires_grad_(True)
    fm = f_min.detach().to(device=ref_device, dtype=torch.float64).requires_grad_(True)
    bt = beta.detach().to(device=ref_device, dtype=torch.float64).requires_grad_(True)
    go = grad_output.detach().to(device=ref_device, dtype=torch.float64)

    out = ref_exact_loop(xc, if_, iu, dt, ad, fm, bt, eps)
    out.backward(go)
    dxc = xc.grad.detach() if xc.grad is not None else torch.zeros_like(xc)
    dad = ad.grad.detach() if ad.grad is not None else torch.zeros_like(ad)
    dfm = fm.grad.detach() if fm.grad is not None else torch.zeros_like(fm)
    dbt = bt.grad.detach() if bt.grad is not None else torch.zeros_like(bt)
    return out.detach(), dxc, dad, dfm, dbt


def _exact_tolerances(dtype: torch.dtype, *, backward: bool = False) -> tuple[float, float]:
    atol, rtol = tolerances_for_dtype(dtype, backward=backward)
    if dtype == torch.float64:
        return (1e-11, 1e-11)
    if dtype == torch.float32:
        return (5e-4, 5e-4) if backward else (1e-4, 1e-4)
    if dtype == torch.float16:
        return (1e-1, 1e-1) if backward else (3e-2, 3e-2)
    if dtype == torch.bfloat16:
        return (2e-1, 2e-1) if backward else (6e-2, 6e-2)
    return atol, rtol


def _assert_close_fp64(
    actual: Tensor,
    expected_fp64: Tensor,
    *,
    dtype: torch.dtype,
    backward: bool = False,
    tol_scale: float = 1.0,
) -> None:
    atol, rtol = _exact_tolerances(dtype, backward=backward)
    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual.detach().to(device="cpu", dtype=torch.float64),
        expected_fp64.to(device="cpu", dtype=torch.float64),
        atol=atol * tol_scale,
        rtol=rtol * tol_scale,
    )


def _run_cuda_fwd_bwd_check(
    shape: tuple[int, int, int],
    *,
    dtype: torch.dtype = torch.float32,
    mask_3d: bool = False,
    mask_pattern: str = "gaps",
    seed: int = 100,
    eps: float = 1e-6,
    check_true_seq_ref: bool = False,
    ref_device: str = "cpu",
    param_tol_scale: float = 1.0,
) -> None:
    from torchoef.backends.exact_loop.cuda_kernel import exact_loop

    N, C, T = shape
    (xc, if_, iu, dt, ad, fm, bt), raw = _make_cuda_loop_case(
        N, C, T, dtype=dtype, mask_3d=mask_3d, mask_pattern=mask_pattern, seed=seed, eps=eps
    )
    grad_output = torch.randn(
        (N, C, T), dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(seed + 5000)
    ).to(device="cuda", dtype=dtype)

    xc_in = xc.clone().requires_grad_(True)
    ad_in = ad.clone().requires_grad_(True)
    fm_in = fm.clone().requires_grad_(True)
    bt_in = bt.clone().requires_grad_(True)

    actual = exact_loop(xc_in, if_, iu, dt, ad_in, fm_in, bt_in, eps)
    actual.backward(grad_output)

    # Verify inference fast-path (`exact_loop_cuda_forward_infer`) matches training forward bit-for-bit
    with torch.no_grad():
        actual_infer = exact_loop(xc, if_, iu, dt, ad, fm, bt, eps)
    torch.testing.assert_close(actual_infer, actual.detach(), atol=0.0, rtol=0.0)

    exp_out, exp_dxc, exp_dad, exp_dfm, exp_dbt = _run_ref_fp64(
        xc, if_, iu, dt, ad, fm, bt, grad_output, eps=eps, ref_device=ref_device
    )

    _assert_close_fp64(actual, exp_out, dtype=dtype, backward=False)
    _assert_close_fp64(xc_in.grad, exp_dxc, dtype=dtype, backward=True)
    _assert_close_fp64(ad_in.grad, exp_dad, dtype=dtype, backward=True)
    _assert_close_fp64(fm_in.grad, exp_dfm, dtype=dtype, backward=True, tol_scale=param_tol_scale)
    _assert_close_fp64(bt_in.grad, exp_dbt, dtype=dtype, backward=True, tol_scale=param_tol_scale)

    if check_true_seq_ref and dtype in (torch.float32, torch.float64):
        signal, mask, timeline, f_min, beta, f_d = raw
        expected_true = sequential_true_oef_ref(signal, mask, timeline, f_min, beta, f_d, eps=eps)
        _assert_close_fp64(actual, expected_true, dtype=dtype, backward=False)


# ---------------------------------------------------------------------------
# 1. Empty and single-step tensors
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(0, 4, 32), (2, 0, 32), (2, 4, 0), (2, 4, 1)])
@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
def test_cuda_loop_empty_and_single_step(shape: tuple[int, int, int], mask_3d: bool) -> None:
    # Plain-English purpose:
    #   Verify that the custom CUDA C++ exact-loop kernels safely handle empty tensors
    #   (zero batch, zero channels, or zero frames) and single-frame sequences across
    #   both 2D and 3D masks without crashing, returning exact forward outputs, exact
    #   inference outputs, and zero/exact backward gradients.
    # Tensors:
    #   - x_clean, alpha_d: shape in {(0, 4, 32), (2, 0, 32), (2, 4, 0), (2, 4, 1)},
    #     dtype float32 on CUDA, with `requires_grad=True`.
    #   - i_first, i_update, delta_t: shape (N, 1, T) or (N, C, T) on CUDA.
    #   - f_min, beta: shape (C,), dtype float32 on CUDA, with `requires_grad=True`.
    from torchoef.backends.exact_loop.cuda_kernel import exact_loop

    N, C, T = shape
    if T == 1:
        _run_cuda_fwd_bwd_check(shape, dtype=torch.float32, mask_3d=mask_3d, seed=110 + int(mask_3d))
        return

    m_c = C if mask_3d else 1
    xc = torch.empty((N, C, T), device="cuda", dtype=torch.float32, requires_grad=True)
    if_ = torch.empty((N, m_c, T), device="cuda", dtype=torch.bool)
    iu = torch.empty((N, m_c, T), device="cuda", dtype=torch.bool)
    dt = torch.empty((N, m_c, T), device="cuda", dtype=torch.float32)
    ad = torch.empty((N, C, T), device="cuda", dtype=torch.float32, requires_grad=True)
    fm = torch.ones((C,), device="cuda", dtype=torch.float32, requires_grad=True)
    bt = torch.ones((C,), device="cuda", dtype=torch.float32, requires_grad=True)
    go = torch.empty((N, C, T), device="cuda", dtype=torch.float32)

    out = exact_loop(xc, if_, iu, dt, ad, fm, bt, 1e-6)
    assert out.shape == (N, C, T) and out.dtype == torch.float32
    out.backward(go)

    with torch.no_grad():
        out_inf = exact_loop(xc.detach(), if_, iu, dt, ad.detach(), fm.detach(), bt.detach(), 1e-6)
    assert out_inf.shape == (N, C, T) and out_inf.dtype == torch.float32

    assert xc.grad is not None and xc.grad.shape == (N, C, T)
    assert ad.grad is not None and ad.grad.shape == (N, C, T)
    assert fm.grad is not None and fm.grad.shape == (C,)
    assert bt.grad is not None and bt.grad.shape == (C,)
    torch.testing.assert_close(fm.grad, torch.zeros_like(fm.grad), atol=0.0, rtol=0.0)
    torch.testing.assert_close(bt.grad, torch.zeros_like(bt.grad), atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. All 4 dtypes (fp16, bf16, fp32, fp64) across 2D and 3D masks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
def test_cuda_loop_dtypes_forward_and_backward(dtype: torch.dtype, mask_3d: bool) -> None:
    # Plain-English purpose:
    #   Confirm that the CUDA C++ exact-loop forward, inference, and backward kernels
    #   produce accurate outputs and gradients across all 4 supported GPU precisions
    #   (`float16`, `bfloat16`, `float32`, `float64`) for both 2D broadcast and 3D
    #   per-channel masks with gaps.
    # Tensors:
    #   - x_clean, alpha_d: shape (3, 5, 45), dtype in {float16, bfloat16, float32, float64}
    #     on CUDA, with `requires_grad=True`.
    #   - i_first, i_update, delta_t: shape (3, 1, 45) or (3, 5, 45) with ~25% gaps plus
    #     forced leading, interior, and trailing gaps.
    #   - f_min, beta: shape (5,), same float dtype on CUDA, with `requires_grad=True`.
    _run_cuda_fwd_bwd_check(
        (3, 5, 45),
        dtype=dtype,
        mask_3d=mask_3d,
        mask_pattern="gaps",
        seed=200 + int(mask_3d),
        check_true_seq_ref=True,
    )


# ---------------------------------------------------------------------------
# 3. Sequence lengths covering kTileT=8 partial/full tiles & vector alignment
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("T", [1, 2, 7, 31, 32, 33, 64, 129, 512, 1024])
@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
def test_cuda_loop_sequence_lengths(T: int, mask_3d: bool) -> None:
    # Plain-English purpose:
    #   Exercise the CUDA C++ kernels across short, odd, tile-boundary, and long sequence
    #   lengths (T = 1 to 1,024) for both 2D and 3D masks—testing partial `kTileT=8` tail
    #   tiles, 128-bit vectorized vs scalar load/store alignment, and `v_carry` handoffs
    #   across tile boundaries in backward.
    # Tensors:
    #   - x_clean, alpha_d: shape (2, 5, T) with T in {1, 2, 7, 31, 32, 33, 64, 129, 512,
    #     1024}, dtype float32 on CUDA, `requires_grad=True`.
    #   - i_first, i_update, delta_t: shape (2, 1, T) or (2, 5, T) with gaps.
    _run_cuda_fwd_bwd_check(
        (2, 5, T),
        dtype=torch.float32,
        mask_3d=mask_3d,
        mask_pattern="gaps",
        seed=300 + T + int(mask_3d),
        check_true_seq_ref=(not mask_3d and T <= 512),
    )


# ---------------------------------------------------------------------------
# 4. Dispatch tiers (small-NC, 1-warp, 4-warp) & all mask modes (0, 1, 2, 3)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "shape,mask_3d",
    [
        # Small-NC tier (num_seqs <= 64): 8-thread/block L1-cached fast path
        ((1, 1, 37), False),    # NC = 1
        ((2, 8, 45), False),    # NC = 16, 2D mask
        ((2, 8, 45), True),     # NC = 16, 3D mask
        ((2, 32, 41), False),   # NC = 64 (upper boundary of small-NC tier)
        # Medium-NC tier (64 < num_seqs < 4096): 1-warp/block tiled path
        ((3, 32, 41), False),   # NC = 96, kMaskMode=3 (warp-uniform 2D, C%32==0)
        ((4, 64, 35), False),   # NC = 256, kMaskMode=3 (warp-uniform 2D, C%32==0)
        ((5, 19, 41), False),   # NC = 95, kMaskMode=1 (non-uniform 2D, partial warp)
        ((5, 19, 41), True),    # NC = 95, kMaskMode=0 (3D mask, partial warp)
        ((4, 64, 35), True),    # NC = 256, kMaskMode=0 (3D mask, full warps)
        # Large-NC tier (num_warps >= 128): 4-warp/block high-occupancy tiled path
        ((64, 64, 37), False),  # NC = 4096 (num_warps=128), kMaskMode=3 (warp-uniform 2D)
        ((65, 65, 37), False),  # NC = 4225 (num_warps=133), kMaskMode=1 (non-uniform 2D, partial warp)
        ((65, 65, 37), True),   # NC = 4225 (num_warps=133), kMaskMode=0 (3D mask, partial warp)
    ],
)
def test_cuda_loop_dispatch_tiers_and_mask_modes(shape: tuple[int, int, int], mask_3d: bool) -> None:
    # Plain-English purpose:
    #   Exhaustively verify all three CUDA C++ launch tiers in `torchoef/csrc/exact_loop.cu`
    #   —small-NC (<=64 sequences, 8 threads/block), medium-NC (1 warp/block), and large-NC
    #   (>=128 warps, 4 warps/block)—across warp-uniform 2D masks (`kMaskMode=3`, C%32==0),
    #   non-uniform 2D masks (`kMaskMode=1`, C%32!=0), and 3D masks (`kMaskMode=0`), testing
    #   both training (forward + backward) and `torch.no_grad()` inference (`forward_infer`).
    # Tensors:
    #   - Shapes spanning NC in {1, 16, 64, 95, 96, 256, 4096, 4225}, dtype float32 on CUDA,
    #     compared against float64 `torch_kernel.exact_loop` ground truth.
    N, C, T = shape
    is_large = N * C >= 4096
    _run_cuda_fwd_bwd_check(
        shape,
        dtype=torch.float32,
        mask_3d=mask_3d,
        mask_pattern="gaps",
        seed=400 + N * 7 + C * 3 + int(mask_3d),
        ref_device="cuda" if is_large else "cpu",
        # f_min/beta gradients sum across N=65 sequences, so allow proportional float32 accumulation drift
        param_tol_scale=10.0 if is_large else 1.0,
    )


@pytest.mark.parametrize(
    "shape",
    [
        (2, 5, 35),    # Small-NC tier (NC=10), mixed broadcast
        (3, 33, 35),   # Medium-NC 1-warp tier (NC=99), kMaskMode=2
        (65, 65, 25),  # Large-NC 4-warp tier (NC=4225), kMaskMode=2
    ],
)
def test_cuda_loop_mixed_broadcast_mask_mode(shape: tuple[int, int, int]) -> None:
    # Plain-English purpose:
    #   Exercise the general mixed-broadcast mask kernel (`kMaskMode=2`), where `i_first`,
    #   `i_update`, and `delta_t` mix `(N, 1, T)` and `(N, C, T)` channel dimensions,
    #   across small-NC, 1-warp, and 4-warp CUDA tiers (both training and inference).
    # Tensors:
    #   - i_first, delta_t: shape (N, 1, T); i_update: expanded shape (N, C, T).
    #   - x_clean, alpha_d: shape (N, C, T), dtype float32 on CUDA.
    from torchoef.backends.exact_loop.cuda_kernel import exact_loop

    N, C, T = shape
    (xc, if_2d, iu_2d, dt_2d, ad, fm, bt), _ = _make_cuda_loop_case(
        N, C, T, dtype=torch.float32, mask_3d=False, mask_pattern="gaps", seed=450 + N + C
    )
    iu_3d = iu_2d.expand(-1, C, -1).contiguous()
    grad_output = torch.randn(
        shape, dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(455 + N)
    ).to(device="cuda")

    xc_in = xc.clone().requires_grad_(True)
    ad_in = ad.clone().requires_grad_(True)
    fm_in = fm.clone().requires_grad_(True)
    bt_in = bt.clone().requires_grad_(True)

    actual = exact_loop(xc_in, if_2d, iu_3d, dt_2d, ad_in, fm_in, bt_in, 1e-6)
    actual.backward(grad_output)

    with torch.no_grad():
        actual_inf = exact_loop(xc, if_2d, iu_3d, dt_2d, ad, fm, bt, 1e-6)
    torch.testing.assert_close(actual_inf, actual.detach(), atol=0.0, rtol=0.0)

    is_large = N * C >= 4096
    exp_out, exp_dxc, exp_dad, exp_dfm, exp_dbt = _run_ref_fp64(
        xc, if_2d, iu_3d, dt_2d, ad, fm, bt, grad_output, eps=1e-6, ref_device="cuda" if is_large else "cpu"
    )
    _assert_close_fp64(actual, exp_out, dtype=torch.float32, backward=False)
    _assert_close_fp64(xc_in.grad, exp_dxc, dtype=torch.float32, backward=True)
    _assert_close_fp64(ad_in.grad, exp_dad, dtype=torch.float32, backward=True)
    _assert_close_fp64(fm_in.grad, exp_dfm, dtype=torch.float32, backward=True, tol_scale=10.0 if is_large else 1.0)
    _assert_close_fp64(bt_in.grad, exp_dbt, dtype=torch.float32, backward=True, tol_scale=10.0 if is_large else 1.0)


@pytest.mark.parametrize(
    "shape",
    [
        (3, 32, 32),   # 1-warp tier (NC=96), T%4==0 but data_ptr()%16 != 0 -> scalar path
        (64, 64, 32),  # 4-warp tier (NC=4096), T%4==0 but data_ptr()%16 != 0 -> scalar path
    ],
)
def test_cuda_loop_unaligned_pointer_paths(shape: tuple[int, int, int]) -> None:
    # Plain-English purpose:
    #   Verify that the tiled 1-warp and 4-warp CUDA C++ kernels produce exact outputs and
    #   gradients when contiguous input tensors start at a non-16-byte-aligned address
    #   (`vec_aligned=false` even when `T % 4 == 0`), exercising the scalar cooperative
    #   load/store fallback path.
    # Tensors:
    #   - Contiguous views shifted by 1 float (`buf[1:].view(N, C, 32)`) with
    #     `data_ptr() % 16 != 0`, dtype float32 on CUDA, `requires_grad=True`.
    from torchoef.backends.exact_loop.cuda_kernel import exact_loop

    N, C, T = shape
    (xc_src, if_, iu, dt, ad_src, fm, bt), _ = _make_cuda_loop_case(
        N, C, T, dtype=torch.float32, mask_3d=False, mask_pattern="gaps", seed=470 + N
    )

    def _shift_unaligned(t: Tensor) -> Tensor:
        buf = torch.empty((t.numel() + 1,), dtype=t.dtype, device=t.device)
        buf[1:].copy_(t.reshape(-1))
        return buf[1:].view(t.shape)

    xc = _shift_unaligned(xc_src).detach().requires_grad_(True)
    ad = _shift_unaligned(ad_src).detach().requires_grad_(True)
    fm_in = fm.clone().requires_grad_(True)
    bt_in = bt.clone().requires_grad_(True)

    assert xc.is_contiguous() and (xc.data_ptr() % 16 != 0)
    assert ad.is_contiguous() and (ad.data_ptr() % 16 != 0)

    grad_output = torch.randn(
        (N, C, T), dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(475 + N)
    ).to(device="cuda")

    actual = exact_loop(xc, if_, iu, dt, ad, fm_in, bt_in, 1e-6)
    actual.backward(grad_output)

    is_large = N * C >= 4096
    exp_out, exp_dxc, exp_dad, exp_dfm, exp_dbt = _run_ref_fp64(
        xc, if_, iu, dt, ad, fm, bt, grad_output, eps=1e-6, ref_device="cuda" if is_large else "cpu"
    )
    _assert_close_fp64(actual, exp_out, dtype=torch.float32, backward=False)
    _assert_close_fp64(xc.grad, exp_dxc, dtype=torch.float32, backward=True)
    _assert_close_fp64(ad.grad, exp_dad, dtype=torch.float32, backward=True)
    _assert_close_fp64(fm_in.grad, exp_dfm, dtype=torch.float32, backward=True, tol_scale=10.0 if is_large else 1.0)
    _assert_close_fp64(bt_in.grad, exp_dbt, dtype=torch.float32, backward=True, tol_scale=10.0 if is_large else 1.0)


# ---------------------------------------------------------------------------
# 5. Mask patterns and 2D vs expanded-3D mask equivalence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
@pytest.mark.parametrize("mask_pattern", ["all_valid", "all_masked", "single_valid", "gaps"])
def test_cuda_loop_mask_patterns(mask_3d: bool, mask_pattern: str) -> None:
    # Plain-English purpose:
    #   Verify all degenerate and realistic mask patterns (all frames valid, all frames
    #   masked, a single valid frame in the middle, and scattered gaps) across 2D and 3D
    #   masks, including exact zero outputs and exact zero gradients when all-masked.
    # Tensors:
    #   - x_clean, alpha_d: shape (4, 3, 29), dtype float32 on CUDA, `requires_grad=True`.
    from torchoef.backends.exact_loop.cuda_kernel import exact_loop

    _run_cuda_fwd_bwd_check(
        (4, 3, 29),
        dtype=torch.float32,
        mask_3d=mask_3d,
        mask_pattern=mask_pattern,
        seed=500 + int(mask_3d),
        check_true_seq_ref=True,
    )

    if mask_pattern == "all_masked":
        (xc, if_, iu, dt, ad, fm, bt), _ = _make_cuda_loop_case(
            4, 3, 29, dtype=torch.float32, mask_3d=mask_3d, mask_pattern="all_masked", seed=510
        )
        xc.requires_grad_(True)
        ad.requires_grad_(True)
        fm.requires_grad_(True)
        bt.requires_grad_(True)
        out = exact_loop(xc, if_, iu, dt, ad, fm, bt, 1e-6)
        out.sum().backward()
        torch.testing.assert_close(out, torch.zeros_like(out), atol=0.0, rtol=0.0)
        torch.testing.assert_close(xc.grad, torch.zeros_like(xc.grad), atol=0.0, rtol=0.0)
        torch.testing.assert_close(ad.grad, torch.zeros_like(ad.grad), atol=0.0, rtol=0.0)
        torch.testing.assert_close(fm.grad, torch.zeros_like(fm.grad), atol=0.0, rtol=0.0)
        torch.testing.assert_close(bt.grad, torch.zeros_like(bt.grad), atol=0.0, rtol=0.0)


@pytest.mark.parametrize("shape", [(3, 5, 40), (3, 32, 40)])
def test_cuda_loop_2d_vs_expanded_3d_equivalence(shape: tuple[int, int, int]) -> None:
    # Plain-English purpose:
    #   Verify that passing a 2D broadcast mask `(N, 1, T)` produces identical forward
    #   outputs and backward gradients to expanding the same mask to `(N, C, T)`, testing
    #   both the small-NC path (`C=5`) and the warp-uniform 2D path (`C=32`, `kMaskMode=3`)
    #   against the 3D mask path (`kMaskMode=0`).
    # Tensors:
    #   - x_clean, alpha_d: shape in {(3, 5, 40), (3, 32, 40)}, dtype float32 on CUDA.
    from torchoef.backends.exact_loop.cuda_kernel import exact_loop

    N, C, T = shape
    (xc, if_2d, iu_2d, dt_2d, ad, fm, bt), _ = _make_cuda_loop_case(
        N, C, T, dtype=torch.float32, mask_3d=False, mask_pattern="gaps", seed=520 + C
    )
    grad_output = torch.randn(
        shape, dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(521 + C)
    ).to(device="cuda")

    xc2, ad2, fm2, bt2 = [t.clone().requires_grad_(True) for t in (xc, ad, fm, bt)]
    out2 = exact_loop(xc2, if_2d, iu_2d, dt_2d, ad2, fm2, bt2, 1e-6)
    out2.backward(grad_output)

    xc3, ad3, fm3, bt3 = [t.clone().requires_grad_(True) for t in (xc, ad, fm, bt)]
    if_3d = if_2d.expand(-1, C, -1).contiguous()
    iu_3d = iu_2d.expand(-1, C, -1).contiguous()
    dt_3d = dt_2d.expand(-1, C, -1).contiguous()
    out3 = exact_loop(xc3, if_3d, iu_3d, dt_3d, ad3, fm3, bt3, 1e-6)
    out3.backward(grad_output)

    torch.testing.assert_close(out3, out2, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(xc3.grad, xc2.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ad3.grad, ad2.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(fm3.grad, fm2.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(bt3.grad, bt2.grad, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 6. Non-contiguous inputs (transposed 3D + strided 1D f_min/beta)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
def test_cuda_loop_non_contiguous_inputs(mask_3d: bool) -> None:
    # Plain-English purpose:
    #   Verify that passing transposed (non-contiguous) 3D tensors and strided 1D
    #   parameter tensors (`f_min`, `beta`) to the CUDA C++ kernels still yields
    #   accurate forward, inference, and backward results.
    # Tensors:
    #   - x_clean, alpha_d, grad_output, i_first, i_update, delta_t: transposed via
    #     `.transpose(1, 2).contiguous().transpose(1, 2)` to non-contiguous (3, C/1, 43).
    #   - f_min, beta: stride-2 views `[::2]` of shape (5,), dtype float32 on CUDA.
    from torchoef.backends.exact_loop.cuda_kernel import exact_loop

    N, C, T = 3, 5, 43
    (xc, if_, iu, dt, ad, fm, bt), _ = _make_cuda_loop_case(
        N, C, T, dtype=torch.float32, mask_3d=mask_3d, mask_pattern="gaps", seed=600 + int(mask_3d)
    )
    grad_output = torch.randn(
        (N, C, T), dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(605)
    ).to(device="cuda")

    xc_nc = xc.transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_(True)
    ad_nc = ad.transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_(True)
    go_nc = grad_output.transpose(1, 2).contiguous().transpose(1, 2)
    if_nc = if_.transpose(1, 2).contiguous().transpose(1, 2)
    iu_nc = iu.transpose(1, 2).contiguous().transpose(1, 2)
    dt_nc = dt.transpose(1, 2).contiguous().transpose(1, 2)

    fm_pad = torch.zeros((2 * C,), device="cuda", dtype=torch.float32)
    fm_pad[::2] = fm
    fm_nc = fm_pad[::2].detach().requires_grad_(True)
    bt_pad = torch.zeros((2 * C,), device="cuda", dtype=torch.float32)
    bt_pad[::2] = bt
    bt_nc = bt_pad[::2].detach().requires_grad_(True)

    assert not xc_nc.is_contiguous()
    assert not ad_nc.is_contiguous()
    assert not go_nc.is_contiguous()
    assert not fm_nc.is_contiguous()
    assert not bt_nc.is_contiguous()

    actual = exact_loop(xc_nc, if_nc, iu_nc, dt_nc, ad_nc, fm_nc, bt_nc, 1e-6)
    actual.backward(go_nc)

    with torch.no_grad():
        actual_inf = exact_loop(xc_nc.detach(), if_nc, iu_nc, dt_nc, ad_nc.detach(), fm_nc.detach(), bt_nc.detach(), 1e-6)
    torch.testing.assert_close(actual_inf, actual.detach(), atol=0.0, rtol=0.0)

    exp_out, exp_dxc, exp_dad, exp_dfm, exp_dbt = _run_ref_fp64(
        xc, if_, iu, dt, ad, fm, bt, grad_output, eps=1e-6
    )
    _assert_close_fp64(actual, exp_out, dtype=torch.float32, backward=False)
    _assert_close_fp64(xc_nc.grad, exp_dxc, dtype=torch.float32, backward=True)
    _assert_close_fp64(ad_nc.grad, exp_dad, dtype=torch.float32, backward=True)
    _assert_close_fp64(fm_nc.grad, exp_dfm, dtype=torch.float32, backward=True)
    _assert_close_fp64(bt_nc.grad, exp_dbt, dtype=torch.float32, backward=True)


# ---------------------------------------------------------------------------
# 7. Float64 finite-difference gradcheck (2D & 3D masks with gaps, T=1 & T=10)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
@pytest.mark.parametrize("T", [1, 10])
def test_cuda_loop_gradcheck_float64(mask_3d: bool, T: int) -> None:
    # Plain-English purpose:
    #   Verify exact analytical backward derivatives of the CUDA C++ kernel in `float64`
    #   against numerical finite differences via `torch.autograd.gradcheck` across both
    #   2D and 3D masks containing leading, interior, trailing, and all-masked channels.
    # Tensors:
    #   - x_clean, alpha_d: shape (2, 2, T) with T in {1, 10}, dtype float64 on CUDA,
    #     `requires_grad=True`.
    #   - f_min, beta: shape (2,), dtype float64 on CUDA, `requires_grad=True`.
    from torchoef.backends.exact_loop.cuda_kernel import exact_loop

    N, C = 2, 2
    gen = torch.Generator(device="cpu").manual_seed(700 + T + int(mask_3d))
    dt_steps = torch.empty((N, T), dtype=torch.float64).uniform_(0.05, 0.15, generator=gen)
    timeline = torch.cumsum(dt_steps, dim=-1).to(device="cuda")
    signal = torch.randn((N, C, T), dtype=torch.float64, generator=gen).to(device="cuda")
    f_min = torch.empty((C,), dtype=torch.float64).uniform_(0.5, 1.5, generator=gen).to(device="cuda")
    beta = torch.empty((C,), dtype=torch.float64).uniform_(0.1, 0.4, generator=gen).to(device="cuda")
    f_d = torch.empty((C,), dtype=torch.float64).uniform_(0.8, 2.0, generator=gen).to(device="cuda")

    if T == 1:
        mask = torch.ones((N, C, 1) if mask_3d else (N, 1), dtype=torch.bool, device="cuda")
        if mask_3d:
            mask[1, 1, 0] = False
        else:
            mask[1, 0] = False
    elif not mask_3d:
        mask = torch.ones((N, T), dtype=torch.bool, device="cuda")
        mask[0, :2] = False
        mask[0, 5:7] = False
        mask[1, 8:] = False
    else:
        mask = torch.ones((N, C, T), dtype=torch.bool, device="cuda")
        mask[0, 0, :2] = False
        mask[0, 1, 4:6] = False
        mask[1, 0, 7:] = False
        mask[1, 1, :] = False

    xc, if_, iu, dt, ad, fm, bt = _build_exact_loop_inputs_from_raw(
        signal, mask, timeline, f_min, beta, f_d, eps=1e-6
    )
    xc.requires_grad_(True)
    ad.requires_grad_(True)
    fm.requires_grad_(True)
    bt.requires_grad_(True)

    torch.autograd.gradcheck(
        lambda x_in, ad_in, fm_in, bt_in: exact_loop(x_in, if_, iu, dt, ad_in, fm_in, bt_in, 1e-6),
        (xc, ad, fm, bt),
    )


# ---------------------------------------------------------------------------
# 8. FakeTensorMode and input validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
def test_cuda_loop_fake_tensor(dtype: torch.dtype, mask_3d: bool) -> None:
    # Plain-English purpose:
    #   Verify that PyTorch's fake-tensor tracer (used by `torch.compile`) can infer output
    #   shapes and dtypes for all three CUDA C++ custom ops (`exact_loop_cuda_forward`,
    #   `exact_loop_cuda_forward_infer`, `exact_loop_cuda_backward`) and the autograd
    #   wrapper `exact_loop` across all 4 dtypes and 2D/3D masks without executing GPU code.
    # Tensors:
    #   - Fake tensors inside `FakeTensorMode`: shape (2, 4, 64) (masks (2, 1|4, 64),
    #     params (4,)), dtype in {float16, bfloat16, float32, float64} on CUDA.
    from torchoef.backends.exact_loop.cuda_kernel import (
        exact_loop,
        exact_loop_cuda_backward,
        exact_loop_cuda_forward,
        exact_loop_cuda_forward_infer,
    )

    N, C, T = 2, 4, 64
    M = C if mask_3d else 1
    acc_dtype = torch.float64 if dtype == torch.float64 else torch.float32

    with FakeTensorMode():
        xc = torch.empty((N, C, T), dtype=dtype, device="cuda")
        if_ = torch.empty((N, M, T), dtype=torch.bool, device="cuda")
        iu = torch.empty((N, M, T), dtype=torch.bool, device="cuda")
        dt = torch.empty((N, M, T), dtype=dtype, device="cuda")
        ad = torch.empty((N, C, T), dtype=dtype, device="cuda")
        fm = torch.empty((C,), dtype=dtype, device="cuda")
        bt = torch.empty((C,), dtype=dtype, device="cuda")
        go = torch.empty((N, C, T), dtype=dtype, device="cuda")

        x_hat, v_hat = exact_loop_cuda_forward(xc, if_, iu, dt, ad, fm, bt, 1e-6)
        assert x_hat.shape == (N, C, T) and x_hat.dtype == dtype
        assert v_hat.shape == (N, C, T) and v_hat.dtype == acc_dtype

        x_hat_inf = exact_loop_cuda_forward_infer(xc, if_, iu, dt, ad, fm, bt, 1e-6)
        assert x_hat_inf.shape == (N, C, T) and x_hat_inf.dtype == dtype

        dxc, dad, dfm_nc, dbt_nc = exact_loop_cuda_backward(xc, if_, iu, dt, ad, fm, bt, x_hat, v_hat, go, 1e-6)
        assert dxc.shape == (N, C, T) and dxc.dtype == dtype
        assert dad.shape == (N, C, T) and dad.dtype == dtype
        assert dfm_nc.shape == (N, C) and dfm_nc.dtype == acc_dtype
        assert dbt_nc.shape == (N, C) and dbt_nc.dtype == acc_dtype

        # Also trace high-level wrapper in both inference and autograd modes
        y_inf = exact_loop(xc, if_, iu, dt, ad, fm, bt, 1e-6)
        assert y_inf.shape == (N, C, T) and y_inf.dtype == dtype

        xc_g = xc.detach().requires_grad_(True)
        ad_g = ad.detach().requires_grad_(True)
        fm_g = fm.detach().requires_grad_(True)
        bt_g = bt.detach().requires_grad_(True)
        y_tr = exact_loop(xc_g, if_, iu, dt, ad_g, fm_g, bt_g, 1e-6)
        y_tr.sum().backward()
        assert xc_g.grad.shape == (N, C, T) and ad_g.grad.shape == (N, C, T)
        assert fm_g.grad.shape == (C,) and bt_g.grad.shape == (C,)


def test_cuda_loop_validation() -> None:
    # Plain-English purpose:
    #   Confirm that invalid inputs (CPU tensors, non-positive `eps`, non-boolean masks,
    #   mismatched floating dtypes, invalid mask channel dimensions, wrong tensor ranks,
    #   or mismatched parameter sizes) raise clear runtime errors.
    # Tensors:
    #   - Valid baseline shape (2, 4, 16) float32 on CUDA, perturbed one invalid condition
    #     at a time.
    from torchoef.backends.exact_loop.cuda_kernel import exact_loop

    N, C, T = 2, 4, 16
    xc = torch.ones((N, C, T), dtype=torch.float32, device="cuda")
    if_ = torch.ones((N, 1, T), dtype=torch.bool, device="cuda")
    iu = torch.zeros((N, 1, T), dtype=torch.bool, device="cuda")
    dt = torch.ones((N, 1, T), dtype=torch.float32, device="cuda")
    ad = torch.ones((N, C, T), dtype=torch.float32, device="cuda")
    fm = torch.ones((C,), dtype=torch.float32, device="cuda")
    bt = torch.ones((C,), dtype=torch.float32, device="cuda")

    # CPU tensors rejected
    with pytest.raises((RuntimeError, NotImplementedError)):
        exact_loop(xc.cpu(), if_.cpu(), iu.cpu(), dt.cpu(), ad.cpu(), fm.cpu(), bt.cpu(), 1e-6)

    # Non-positive eps rejected
    with pytest.raises(RuntimeError):
        exact_loop(xc, if_, iu, dt, ad, fm, bt, 0.0)
    with pytest.raises(RuntimeError):
        exact_loop(xc, if_, iu, dt, ad, fm, bt, -1e-6)

    # Wrong mask dtype rejected
    with pytest.raises(RuntimeError):
        exact_loop(xc, if_.to(torch.float32), iu, dt, ad, fm, bt, 1e-6)
    with pytest.raises(RuntimeError):
        exact_loop(xc, if_, iu.to(torch.int64), dt, ad, fm, bt, 1e-6)

    # Mismatched float dtype rejected
    with pytest.raises(RuntimeError):
        exact_loop(xc, if_, iu, dt.half(), ad, fm, bt, 1e-6)
    with pytest.raises(RuntimeError):
        exact_loop(xc, if_, iu, dt, ad, fm.double(), bt, 1e-6)

    # Invalid mask channel dim rejected
    with pytest.raises(RuntimeError):
        exact_loop(xc, torch.ones((N, 2, T), dtype=torch.bool, device="cuda"), iu, dt, ad, fm, bt, 1e-6)

    # Wrong tensor rank / parameter length rejected
    with pytest.raises(RuntimeError):
        exact_loop(xc[:, 0, :], if_, iu, dt, ad, fm, bt, 1e-6)
    with pytest.raises(RuntimeError):
        exact_loop(xc, if_, iu, dt, ad, torch.ones((C + 1,), dtype=torch.float32, device="cuda"), bt, 1e-6)
