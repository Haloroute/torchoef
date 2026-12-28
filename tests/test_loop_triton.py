"""Tests for all Triton GPU exact-loop kernels (`torchoef.backends.exact_loop.triton_kernel`)."""

from __future__ import annotations

import warnings

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode

from conftest import (
    requires_triton,
    sequential_true_oef_ref,
    tolerances_for_dtype,
)
from torchoef.backends.exact_loop.torch_kernel import exact_loop as ref_exact_loop


pytestmark = [pytest.mark.triton, requires_triton]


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


def _make_exact_loop_case(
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
    """Create reproducible CUDA exact_loop inputs + raw OEF tensors for ground-truth checks."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    t_len = max(T, 1)
    # Keep dt comfortably >= 0.02 so fp16/bf16 velocities remain well-conditioned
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
        idx = T // 2
        if mask_3d:
            mask[:, :, idx] = True
        else:
            mask[:, idx] = True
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


def _run_exact_loop_ref_fp64(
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
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Run pure-PyTorch `torch_kernel.exact_loop` in float64 on CPU for ground-truth forward & backward."""
    xc = x_clean.detach().to(device="cpu", dtype=torch.float64).requires_grad_(True)
    if_ = i_first.detach().to(device="cpu", dtype=torch.bool)
    iu = i_update.detach().to(device="cpu", dtype=torch.bool)
    dt = delta_t.detach().to(device="cpu", dtype=torch.float64)
    ad = alpha_d.detach().to(device="cpu", dtype=torch.float64).requires_grad_(True)
    fm = f_min.detach().to(device="cpu", dtype=torch.float64).requires_grad_(True)
    bt = beta.detach().to(device="cpu", dtype=torch.float64).requires_grad_(True)
    go = grad_output.detach().to(device="cpu", dtype=torch.float64)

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


def _assert_close_fp64(actual: Tensor, expected_fp64: Tensor, *, dtype: torch.dtype, backward: bool = False) -> None:
    atol, rtol = _exact_tolerances(dtype, backward=backward)
    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual.detach().to(device="cpu", dtype=torch.float64),
        expected_fp64.to(device="cpu", dtype=torch.float64),
        atol=atol,
        rtol=rtol,
    )


def _run_triton_fwd_bwd_check(
    shape: tuple[int, int, int],
    *,
    dtype: torch.dtype = torch.float32,
    mask_3d: bool = False,
    mask_pattern: str = "gaps",
    seed: int = 100,
    eps: float = 1e-6,
    check_true_seq_ref: bool = False,
) -> None:
    from torchoef.backends.exact_loop.triton_kernel import exact_loop

    N, C, T = shape
    (xc, if_, iu, dt, ad, fm, bt), raw = _make_exact_loop_case(
        N, C, T, dtype=dtype, mask_3d=mask_3d, mask_pattern=mask_pattern, seed=seed, eps=eps
    )
    grad_output = torch.randn(
        (N, C, T), dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(seed + 5000)
    ).to(device="cuda", dtype=dtype)

    xc_in = xc.clone().requires_grad_(True)
    ad_in = ad.clone().requires_grad_(True)
    fm_in = fm.clone().requires_grad_(True)
    bt_in = bt.clone().requires_grad_(True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        actual = exact_loop(xc_in, if_, iu, dt, ad_in, fm_in, bt_in, eps)
        actual.backward(grad_output)

        # Inference path (`exact_loop_triton_forward_infer`) must match training forward exactly
        with torch.no_grad():
            actual_infer = exact_loop(xc, if_, iu, dt, ad, fm, bt, eps)

    torch.testing.assert_close(actual_infer, actual.detach(), atol=0.0, rtol=0.0)

    exp_out, exp_dxc, exp_dad, exp_dfm, exp_dbt = _run_exact_loop_ref_fp64(
        xc, if_, iu, dt, ad, fm, bt, grad_output, eps=eps
    )

    _assert_close_fp64(actual, exp_out, dtype=dtype, backward=False)
    _assert_close_fp64(xc_in.grad, exp_dxc, dtype=dtype, backward=True)
    _assert_close_fp64(ad_in.grad, exp_dad, dtype=dtype, backward=True)
    _assert_close_fp64(fm_in.grad, exp_dfm, dtype=dtype, backward=True)
    _assert_close_fp64(bt_in.grad, exp_dbt, dtype=dtype, backward=True)

    if check_true_seq_ref and dtype in (torch.float32, torch.float64):
        signal, mask, timeline, f_min, beta, f_d = raw
        expected_true = sequential_true_oef_ref(signal, mask, timeline, f_min, beta, f_d, eps=eps)
        _assert_close_fp64(actual, expected_true, dtype=dtype, backward=False)


# ---------------------------------------------------------------------------
# 1. Empty & single-step tensors (N=0, C=0, T=0, T=1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(0, 4, 32), (2, 0, 32), (2, 4, 0), (2, 4, 1)])
@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
def test_triton_exact_loop_empty_and_single_step(shape: tuple[int, int, int], mask_3d: bool) -> None:
    # Plain-English purpose:
    #   Verify that the Triton GPU exact-loop kernels safely handle boundary shapes—
    #   empty batches, empty channels, zero-length timelines, and single-frame
    #   recordings—returning well-shaped outputs and exact (zero where appropriate)
    #   gradients in both 2D and 3D mask modes.
    # Tensors:
    #   - x_clean, alpha_d, grad_output: shape in {(0, 4, 32), (2, 0, 32), (2, 4, 0),
    #     (2, 4, 1)}, dtype float32 on CUDA, with `requires_grad=True` on x_clean/alpha_d.
    #   - i_first, i_update, delta_t: shape (N, 1, T) for mask2d or (N, C, T) for mask3d.
    #   - f_min, beta: shape (C,), dtype float32 on CUDA, `requires_grad=True`.
    from torchoef.backends.exact_loop.triton_kernel import exact_loop

    N, C, T = shape
    if T == 1:
        _run_triton_fwd_bwd_check(
            shape, dtype=torch.float32, mask_3d=mask_3d, mask_pattern="gaps", seed=10 + int(mask_3d)
        )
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
    with torch.no_grad():
        out_inf = exact_loop(xc, if_, iu, dt, ad, fm, bt, 1e-6)
    assert out_inf.shape == (N, C, T) and out_inf.dtype == torch.float32

    out.backward(go)
    assert xc.grad is not None and xc.grad.shape == (N, C, T)
    assert ad.grad is not None and ad.grad.shape == (N, C, T)
    assert fm.grad is not None and fm.grad.shape == (C,)
    assert bt.grad is not None and bt.grad.shape == (C,)
    torch.testing.assert_close(fm.grad, torch.zeros_like(fm.grad), atol=0.0, rtol=0.0)
    torch.testing.assert_close(bt.grad, torch.zeros_like(bt.grad), atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. All 4 dtypes (float16, bfloat16, float32, float64) across 2D & 3D masks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
def test_triton_exact_loop_dtypes(dtype: torch.dtype, mask_3d: bool) -> None:
    # Plain-English purpose:
    #   Confirm the Triton GPU exact-loop kernels accurately support half precision
    #   (`float16`, `bfloat16`), single precision (`float32`), and double precision
    #   (`float64`, exercising the `IS_FP64=True` / `tl.float64` accumulation path)
    #   for both 2D shared and 3D per-channel masks.
    # Tensors:
    #   - x_clean, alpha_d, grad_output: shape (3, 5, 45), dtype in {float16, bfloat16,
    #     float32, float64} on CUDA, 0.8 Hz sine + 0.15 * N(0, 1) noise (seed=100 + mask_3d).
    #   - i_first, i_update, delta_t: shape (3, 1, 45) or (3, 5, 45) with leading,
    #     interior, and trailing gaps.
    #   - f_min, beta: shape (5,), uniform in [0.5, 2.0] and [0.05, 0.4].
    _run_triton_fwd_bwd_check(
        (3, 5, 45),
        dtype=dtype,
        mask_3d=mask_3d,
        mask_pattern="gaps",
        seed=100 + int(mask_3d),
        check_true_seq_ref=True,
    )


# ---------------------------------------------------------------------------
# 3. Sequence lengths covering BLOCK_T in {8, 16} partial and full tiles
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("T", [1, 2, 7, 31, 32, 33, 64, 129, 512, 1024])
@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
def test_triton_exact_loop_lengths(T: int, mask_3d: bool) -> None:
    # Plain-English purpose:
    #   Exercise the Triton 2D time-tiled (`BLOCK_T=8` / `BLOCK_T=16`) loop boundaries
    #   across short, non-multiple, exact tile-multiple, and long sequences up to 1,024
    #   frames for both 2D and 3D masks.
    # Tensors:
    #   - x_clean, alpha_d, grad_output: shape (2, 3, T) for T in {1, 2, 7, 31, 32, 33,
    #     64, 129, 512, 1024}, dtype float32 on CUDA (seed=200 + T + mask_3d).
    #   - i_first, i_update, delta_t: shape (2, 1, T) or (2, 3, T) with gaps.
    #   - f_min, beta: shape (3,), dtype float32 on CUDA.
    _run_triton_fwd_bwd_check(
        (2, 3, T),
        dtype=torch.float32,
        mask_3d=mask_3d,
        mask_pattern="gaps",
        seed=200 + T + int(mask_3d),
        check_true_seq_ref=(T <= 129),
    )


# ---------------------------------------------------------------------------
# 4. N*C autotune bucket regimes & inference vs training paths
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 37),    # N*C = 1 (small bucket <= 64, non-multiple of BLOCK_NC)
        (3, 7, 65),    # N*C = 21 (small bucket <= 64, non-multiple of BLOCK_NC)
        (5, 7, 35),    # N*C = 35 (small bucket <= 64, > 32, non-multiple of BLOCK_NC)
        (16, 40, 33),  # N*C = 640 (medium bucket <= 4096)
        (32, 33, 25),  # N*C = 1056 (medium bucket > 1024, non-multiple of BLOCK_NC)
    ],
)
def test_triton_exact_loop_nc_buckets_small_and_medium(shape: tuple[int, int, int]) -> None:
    # Plain-English purpose:
    #   Test Triton's small (`N*C <= 64`) and medium (`64 < N*C <= 4096`) autotune
    #   buckets, including sequence counts that are not multiples of `BLOCK_NC` (8/16/32)
    #   to verify tail-lane masking in both training and `no_grad` inference paths.
    # Tensors:
    #   - x_clean, alpha_d, grad_output: shape in {(1, 1, 37), (3, 7, 65), (5, 7, 35),
    #     (16, 40, 33), (32, 33, 25)}, dtype float32 on CUDA, 3D mask with gaps.
    _run_triton_fwd_bwd_check(
        shape,
        dtype=torch.float32,
        mask_3d=True,
        mask_pattern="gaps",
        seed=300 + shape[0] * 10 + shape[1],
    )


@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
def test_triton_exact_loop_large_nc_bucket(mask_3d: bool) -> None:
    # Plain-English purpose:
    #   Verify Triton's large-`N*C` autotune bucket (`N*C > 4096`, specifically
    #   `65 * 65 = 4225`, which is not a multiple of `BLOCK_NC`) for both training
    #   (`exact_loop_triton_forward` + backward) and `torch.no_grad()` inference
    #   (`exact_loop_triton_forward_infer`).
    # Tensors:
    #   - x_clean, alpha_d, grad_output: shape (65, 65, 37), dtype float32 on CUDA
    #     (seed=350 + mask_3d).
    #   - i_first, i_update, delta_t: shape (65, 1, 37) or (65, 65, 37) with gaps.
    #   - f_min, beta: shape (65,), dtype float32 on CUDA.
    from torchoef.backends.exact_loop.triton_kernel import exact_loop

    shape = (65, 65, 37)
    (xc, if_, iu, dt, ad, fm, bt), _ = _make_exact_loop_case(
        *shape, dtype=torch.float32, mask_3d=mask_3d, mask_pattern="gaps", seed=350 + int(mask_3d)
    )
    grad_output = torch.randn(
        shape, dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(355)
    ).to(device="cuda")

    xc_ref = xc.clone().requires_grad_(True)
    ad_ref = ad.clone().requires_grad_(True)
    fm_ref = fm.clone().requires_grad_(True)
    bt_ref = bt.clone().requires_grad_(True)
    out_ref = ref_exact_loop(xc_ref, if_, iu, dt, ad_ref, fm_ref, bt_ref, 1e-6)
    out_ref.backward(grad_output)

    xc_in = xc.clone().requires_grad_(True)
    ad_in = ad.clone().requires_grad_(True)
    fm_in = fm.clone().requires_grad_(True)
    bt_in = bt.clone().requires_grad_(True)
    out = exact_loop(xc_in, if_, iu, dt, ad_in, fm_in, bt_in, 1e-6)
    out.backward(grad_output)

    with torch.no_grad():
        out_infer = exact_loop(xc, if_, iu, dt, ad, fm, bt, 1e-6)
    torch.testing.assert_close(out_infer, out.detach(), atol=0.0, rtol=0.0)

    torch.testing.assert_close(out, out_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(xc_in.grad, xc_ref.grad, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(ad_in.grad, ad_ref.grad, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(fm_in.grad, fm_ref.grad, atol=5e-3, rtol=5e-4)
    torch.testing.assert_close(bt_in.grad, bt_ref.grad, atol=5e-3, rtol=5e-4)


def test_triton_exact_loop_mixed_broadcast_zero_dt_and_partial_grad() -> None:
    # Plain-English purpose:
    #   Verify three kernel safety properties: (1) mixed 2D/3D broadcasting across
    #   `i_first`, `i_update`, and `delta_t` via independent `_mask_strides`,
    #   (2) zero `delta_t` on non-update frames never introduces NaN/Inf, and
    #   (3) autograd triggers properly when only a subset of inputs (`f_min`) has
    #   `requires_grad=True`.
    # Tensors:
    #   - x_clean, alpha_d: shape (3, 4, 25), dtype float64 on CUDA (seed=370).
    #   - i_first, i_update: shape (3, 1, 25) (2D mask).
    #   - delta_t: expanded to shape (3, 4, 25) (3D) with non-update entries zeroed.
    #   - f_min: shape (4,), `requires_grad=True`; beta: shape (4,), `requires_grad=False`.
    from torchoef.backends.exact_loop.triton_kernel import exact_loop

    (xc, if_2d, iu_2d, dt_2d, ad, fm, bt), _ = _make_exact_loop_case(
        3, 4, 25, dtype=torch.float64, mask_3d=False, mask_pattern="gaps", seed=370
    )
    dt_3d_zeroed = torch.where(iu_2d, dt_2d, torch.zeros_like(dt_2d)).expand(-1, 4, -1).contiguous()
    go = torch.randn((3, 4, 25), dtype=torch.float64, generator=torch.Generator().manual_seed(371)).to("cuda")

    fm_t = fm.clone().requires_grad_(True)
    out_t = exact_loop(xc, if_2d, iu_2d, dt_3d_zeroed, ad, fm_t, bt, 1e-6)
    out_t.backward(go)

    fm_r = fm.clone().requires_grad_(True)
    out_r = ref_exact_loop(xc, if_2d, iu_2d, dt_2d, ad, fm_r, bt, 1e-6)
    out_r.backward(go)

    assert torch.isfinite(out_t).all()
    assert fm_t.grad is not None and torch.isfinite(fm_t.grad).all()
    torch.testing.assert_close(out_t, out_r, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(fm_t.grad, fm_r.grad, atol=1e-11, rtol=1e-11)


# ---------------------------------------------------------------------------
# 5. Mask patterns & 2D-vs-expanded-3D equivalence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
@pytest.mark.parametrize("mask_pattern", ["all_valid", "all_masked", "single_valid", "gaps"])
def test_triton_exact_loop_mask_patterns(mask_3d: bool, mask_pattern: str) -> None:
    # Plain-English purpose:
    #   Confirm the Triton GPU exact-loop kernels handle every frame-masking regime—
    #   all frames valid, all frames masked (requiring exact zero outputs and zero
    #   gradients), a single valid frame held forward, and heterogeneous gaps—for both
    #   2D and 3D masks.
    # Tensors:
    #   - x_clean, alpha_d, grad_output: shape (4, 3, 29), dtype float32 on CUDA
    #     (seed=400 + mask_3d).
    #   - i_first, i_update, delta_t: shape (4, 1, 29) or (4, 3, 29) generated according
    #     to `mask_pattern`.
    from torchoef.backends.exact_loop.triton_kernel import exact_loop

    _run_triton_fwd_bwd_check(
        (4, 3, 29),
        dtype=torch.float32,
        mask_3d=mask_3d,
        mask_pattern=mask_pattern,
        seed=400 + int(mask_3d),
        check_true_seq_ref=True,
    )

    if mask_pattern == "all_masked":
        (xc, if_, iu, dt, ad, fm, bt), _ = _make_exact_loop_case(
            4, 3, 29, dtype=torch.float32, mask_3d=mask_3d, mask_pattern="all_masked", seed=410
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


def test_triton_exact_loop_2d_vs_expanded_3d_mask_equivalence() -> None:
    # Plain-English purpose:
    #   Verify that expanding a shared 2D `(N, 1, T)` mask and `delta_t` to 3D
    #   `(N, C, T)` yields identical forward outputs and gradients in the Triton kernel.
    # Tensors:
    #   - x_clean, alpha_d, grad_output: shape (3, 5, 40), dtype float32 on CUDA (seed=420).
    #   - i_first, i_update, delta_t: shape (3, 1, 40) vs expanded (3, 5, 40).
    from torchoef.backends.exact_loop.triton_kernel import exact_loop

    (xc, if_2d, iu_2d, dt_2d, ad, fm, bt), _ = _make_exact_loop_case(
        3, 5, 40, dtype=torch.float32, mask_3d=False, mask_pattern="gaps", seed=420
    )
    grad_output = torch.randn(
        (3, 5, 40), dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(421)
    ).to(device="cuda")

    xc2, ad2, fm2, bt2 = [t.clone().requires_grad_(True) for t in (xc, ad, fm, bt)]
    out2 = exact_loop(xc2, if_2d, iu_2d, dt_2d, ad2, fm2, bt2, 1e-6)
    out2.backward(grad_output)

    xc3, ad3, fm3, bt3 = [t.clone().requires_grad_(True) for t in (xc, ad, fm, bt)]
    if_3d = if_2d.expand(-1, 5, -1).contiguous()
    iu_3d = iu_2d.expand(-1, 5, -1).contiguous()
    dt_3d = dt_2d.expand(-1, 5, -1).contiguous()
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
def test_triton_exact_loop_non_contiguous_inputs(mask_3d: bool) -> None:
    # Plain-English purpose:
    #   Confirm the Triton GPU exact-loop kernels automatically handle transposed
    #   3D tensors and strided 1D parameter vectors (`f_min`, `beta`) without
    #   corrupting forward outputs or gradients.
    # Tensors:
    #   - x_clean, alpha_d, grad_output: shape (3, 5, 43), dtype float32 on CUDA,
    #     made non-contiguous via `.transpose(1, 2).contiguous().transpose(1, 2)`.
    #   - i_first, i_update, delta_t: same transposed non-contiguous layout.
    #   - f_min, beta: shape (5,), strided slice `[::2]` of a length-10 buffer.
    from torchoef.backends.exact_loop.triton_kernel import exact_loop

    N, C, T = 3, 5, 43
    (xc, if_, iu, dt, ad, fm, bt), _ = _make_exact_loop_case(
        N, C, T, dtype=torch.float32, mask_3d=mask_3d, mask_pattern="gaps", seed=500 + int(mask_3d)
    )
    grad_output = torch.randn(
        (N, C, T), dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(505)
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
        actual_infer = exact_loop(xc_nc.detach(), if_nc, iu_nc, dt_nc, ad_nc.detach(), fm_nc.detach(), bt_nc.detach(), 1e-6)
    torch.testing.assert_close(actual_infer, actual.detach(), atol=0.0, rtol=0.0)

    exp_out, exp_dxc, exp_dad, exp_dfm, exp_dbt = _run_exact_loop_ref_fp64(
        xc, if_, iu, dt, ad, fm, bt, grad_output, eps=1e-6
    )
    _assert_close_fp64(actual, exp_out, dtype=torch.float32, backward=False)
    _assert_close_fp64(xc_nc.grad, exp_dxc, dtype=torch.float32, backward=True)
    _assert_close_fp64(ad_nc.grad, exp_dad, dtype=torch.float32, backward=True)
    _assert_close_fp64(fm_nc.grad, exp_dfm, dtype=torch.float32, backward=True)
    _assert_close_fp64(bt_nc.grad, exp_dbt, dtype=torch.float32, backward=True)


# ---------------------------------------------------------------------------
# 7. torch.autograd.gradcheck in float64 (2D & 3D masks with gaps, T=1 & T=10)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
@pytest.mark.parametrize("T", [1, 10])
def test_triton_exact_loop_gradcheck_float64(mask_3d: bool, T: int) -> None:
    # Plain-English purpose:
    #   Verify the Triton analytical backward kernel against numerical finite
    #   differences (`torch.autograd.gradcheck`) in double precision (`float64`)
    #   for both 2D and 3D masks with leading, interior, trailing, and all-masked gaps.
    # Tensors:
    #   - x_clean, alpha_d: shape (2, 2, T) with T in {1, 10}, dtype float64 on CUDA,
    #     `requires_grad=True`.
    #   - i_first, i_update, delta_t: shape (2, 1, T) or (2, 2, T), dtype bool/float64.
    #   - f_min, beta: shape (2,), dtype float64 on CUDA, `requires_grad=True`.
    from torchoef.backends.exact_loop.triton_kernel import exact_loop

    N, C = 2, 2
    gen = torch.Generator(device="cpu").manual_seed(600 + T + int(mask_3d))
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

@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
def test_triton_exact_loop_fake_tensor(dtype: torch.dtype, mask_3d: bool) -> None:
    # Plain-English purpose:
    #   Verify that PyTorch's shape/dtype tracer (`FakeTensorMode`, used by
    #   `torch.compile`) accurately infers output shapes and compute dtypes for
    #   `exact_loop_triton_forward`, `exact_loop_triton_forward_infer`,
    #   `exact_loop_triton_backward`, and top-level `exact_loop` without allocating
    #   real GPU memory.
    # Tensors:
    #   - Fake CUDA tensors inside `FakeTensorMode`: shape (2, 4, 64), mask dim M in
    #     {1, 4}, dtype in {float16, float32, float64}.
    from torchoef.backends.exact_loop.triton_kernel import (
        exact_loop,
        exact_loop_triton_backward,
        exact_loop_triton_forward,
        exact_loop_triton_forward_infer,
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

        x_hat, v_hat = exact_loop_triton_forward(xc, if_, iu, dt, ad, fm, bt, 1e-6)
        assert x_hat.shape == (N, C, T) and x_hat.dtype == dtype
        assert v_hat.shape == (N, C, T) and v_hat.dtype == acc_dtype

        x_hat_inf = exact_loop_triton_forward_infer(xc, if_, iu, dt, ad, fm, bt, 1e-6)
        assert x_hat_inf.shape == (N, C, T) and x_hat_inf.dtype == dtype

        dxc, dad, dfm, dbt = exact_loop_triton_backward(xc, if_, iu, dt, ad, fm, bt, x_hat, v_hat, go, 1e-6)
        assert dxc.shape == (N, C, T) and dxc.dtype == dtype
        assert dad.shape == (N, C, T) and dad.dtype == dtype
        assert dfm.shape == (C,) and dfm.dtype == dtype
        assert dbt.shape == (C,) and dbt.dtype == dtype

        # Top-level wrapper traces cleanly in both inference and grad-enabled modes
        out_e2e = exact_loop(xc, if_, iu, dt, ad, fm, bt, 1e-6)
        assert out_e2e.shape == (N, C, T) and out_e2e.dtype == dtype
        xc_g = xc.detach().requires_grad_(True)
        out_e2e_g = exact_loop(xc_g, if_, iu, dt, ad, fm, bt, 1e-6)
        assert out_e2e_g.shape == (N, C, T) and out_e2e_g.dtype == dtype


def test_triton_exact_loop_validation() -> None:
    # Plain-English purpose:
    #   Ensure invalid inputs (CPU tensors, non-positive `eps`, non-boolean masks,
    #   mismatched dtypes, invalid mask channel dimensions, or mismatched shapes)
    #   are rejected immediately via `torch._check` with clear `RuntimeError`s.
    # Tensors:
    #   - Valid base CUDA tensors: shape (2, 4, 16), dtype float32/bool, perturbed
    #     one invariant at a time to verify rejection.
    from torchoef.backends.exact_loop.triton_kernel import exact_loop

    N, C, T = 2, 4, 16
    xc = torch.ones((N, C, T), dtype=torch.float32, device="cuda")
    if_ = torch.ones((N, 1, T), dtype=torch.bool, device="cuda")
    iu = torch.zeros((N, 1, T), dtype=torch.bool, device="cuda")
    dt = torch.ones((N, 1, T), dtype=torch.float32, device="cuda")
    ad = torch.ones((N, C, T), dtype=torch.float32, device="cuda")
    fm = torch.ones((C,), dtype=torch.float32, device="cuda")
    bt = torch.ones((C,), dtype=torch.float32, device="cuda")

    # CPU tensors rejected
    with pytest.raises(RuntimeError):
        exact_loop(xc.cpu(), if_.cpu(), iu.cpu(), dt.cpu(), ad.cpu(), fm.cpu(), bt.cpu(), 1e-6)

    # Non-positive eps rejected
    with pytest.raises(RuntimeError):
        exact_loop(xc, if_, iu, dt, ad, fm, bt, 0.0)

    # Wrong mask dtype rejected
    with pytest.raises(RuntimeError):
        exact_loop(xc, if_.to(torch.float32), iu, dt, ad, fm, bt, 1e-6)

    # Mismatched dtype rejected
    with pytest.raises(RuntimeError):
        exact_loop(xc, if_, iu, dt.half(), ad, fm, bt, 1e-6)

    # Invalid mask channel dim rejected
    with pytest.raises(RuntimeError):
        exact_loop(xc, torch.ones((N, 2, T), dtype=torch.bool, device="cuda"), iu, dt, ad, fm, bt, 1e-6)

    # Invalid x_clean rank (2D) rejected
    with pytest.raises(RuntimeError):
        exact_loop(xc[0], if_, iu, dt, ad, fm, bt, 1e-6)

    # Mismatched f_min shape rejected
    with pytest.raises(RuntimeError):
        exact_loop(xc, if_, iu, dt, ad, torch.ones((C + 1,), dtype=torch.float32, device="cuda"), bt, 1e-6)
