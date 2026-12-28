"""Tests for the pure-PyTorch reference exact One-Euro loop kernel (`torchoef.backends.exact_loop.torch_kernel`)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from torchoef.backends.exact_loop.torch_kernel import exact_loop

from conftest import (
    CUDA_AVAILABLE,
    sequential_true_oef_ref,
    tolerances_for_dtype,
)


DEVICES = ["cpu", "cuda"] if CUDA_AVAILABLE else ["cpu"]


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
    """Derive `exact_loop` arguments `(x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta)`."""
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
    device: str,
    dtype: torch.dtype = torch.float32,
    mask_3d: bool = False,
    mask_pattern: str = "gaps",
    seed: int = 100,
    eps: float = 1e-6,
) -> tuple[
    tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
]:
    """Create reproducible `exact_loop` inputs plus raw One-Euro tensors for ground-truth checks."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    t_len = max(T, 1)
    dt_steps = torch.empty((N, t_len), dtype=torch.float32).uniform_(0.02, 0.06, generator=gen)
    timeline = torch.cumsum(dt_steps, dim=-1)[:, :T].contiguous().to(device=device, dtype=dtype)

    if T > 0:
        t_cpu = timeline.to(device="cpu", dtype=torch.float32)
        smooth = torch.sin(2.0 * torch.pi * 0.8 * t_cpu).unsqueeze(1).expand(N, C, T)
        noise = 0.15 * torch.randn((N, C, T), dtype=torch.float32, generator=gen)
        signal = (smooth + noise).to(device=device, dtype=dtype)
    else:
        signal = torch.empty((N, C, 0), device=device, dtype=dtype)

    f_min = torch.empty((C,), dtype=torch.float32).uniform_(0.5, 2.0, generator=gen).to(device=device, dtype=dtype)
    beta = torch.empty((C,), dtype=torch.float32).uniform_(0.05, 0.4, generator=gen).to(device=device, dtype=dtype)
    f_d = torch.empty((C,), dtype=torch.float32).uniform_(0.8, 2.5, generator=gen).to(device=device, dtype=dtype)

    mask_shape = (N, C, T) if mask_3d else (N, T)
    if T == 0 or N == 0 or (mask_3d and C == 0):
        mask = torch.ones(mask_shape, dtype=torch.bool, device=device)
    elif mask_pattern == "all_valid":
        mask = torch.ones(mask_shape, dtype=torch.bool, device=device)
    elif mask_pattern == "all_masked":
        mask = torch.zeros(mask_shape, dtype=torch.bool, device=device)
    elif mask_pattern == "single_valid":
        mask = torch.zeros(mask_shape, dtype=torch.bool, device=device)
        idx = T // 2
        if mask_3d:
            mask[:, :, idx] = True
        else:
            mask[:, idx] = True
    elif mask_pattern == "gaps":
        probs = torch.rand(mask_shape, dtype=torch.float32, generator=gen)
        mask = (probs > 0.25).to(device=device)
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
    """Run `torch_kernel.exact_loop` in float64 on CPU as a high-precision forward/backward reference."""
    xc = x_clean.detach().to(device="cpu", dtype=torch.float64).requires_grad_(True)
    if_ = i_first.detach().to(device="cpu", dtype=torch.bool)
    iu = i_update.detach().to(device="cpu", dtype=torch.bool)
    dt = delta_t.detach().to(device="cpu", dtype=torch.float64)
    ad = alpha_d.detach().to(device="cpu", dtype=torch.float64).requires_grad_(True)
    fm = f_min.detach().to(device="cpu", dtype=torch.float64).requires_grad_(True)
    bt = beta.detach().to(device="cpu", dtype=torch.float64).requires_grad_(True)
    go = grad_output.detach().to(device="cpu", dtype=torch.float64)

    out = exact_loop(xc, if_, iu, dt, ad, fm, bt, eps)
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


def _run_torch_fwd_bwd_parity(
    device: str,
    shape: tuple[int, int, int],
    *,
    dtype: torch.dtype = torch.float32,
    mask_3d: bool = False,
    mask_pattern: str = "gaps",
    seed: int = 100,
    eps: float = 1e-6,
    check_true_seq_ref: bool = False,
) -> None:
    N, C, T = shape
    (xc, if_, iu, dt, ad, fm, bt), raw = _make_exact_loop_case(
        N, C, T, device=device, dtype=dtype, mask_3d=mask_3d, mask_pattern=mask_pattern, seed=seed, eps=eps
    )
    grad_output = torch.randn(
        (N, C, T), dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(seed + 5000)
    ).to(device=device, dtype=dtype)

    xc_in = xc.clone().requires_grad_(True)
    ad_in = ad.clone().requires_grad_(True)
    fm_in = fm.clone().requires_grad_(True)
    bt_in = bt.clone().requires_grad_(True)

    actual = exact_loop(xc_in, if_, iu, dt, ad_in, fm_in, bt_in, eps)
    actual.backward(grad_output)

    with torch.no_grad():
        actual_infer = exact_loop(xc, if_, iu, dt, ad, fm, bt, eps)
    torch.testing.assert_close(actual_infer, actual.detach(), atol=0.0, rtol=0.0)

    exp_out, exp_dxc, exp_dad, exp_dfm, exp_dbt = _run_exact_loop_ref_fp64(
        xc, if_, iu, dt, ad, fm, bt, grad_output, eps=eps
    )

    _assert_close_fp64(actual, exp_out, dtype=dtype, backward=False)
    _assert_close_fp64(xc_in.grad, exp_dxc, dtype=dtype, backward=True)
    if ad_in.grad is not None:
        _assert_close_fp64(ad_in.grad, exp_dad, dtype=dtype, backward=True)
    else:
        assert T == 0
    if fm_in.grad is not None:
        _assert_close_fp64(fm_in.grad, exp_dfm, dtype=dtype, backward=True)
    else:
        assert T == 0
    if bt_in.grad is not None:
        _assert_close_fp64(bt_in.grad, exp_dbt, dtype=dtype, backward=True)
    else:
        assert T == 0

    if check_true_seq_ref and dtype in (torch.float32, torch.float64):
        signal, mask, timeline, f_min, beta, f_d = raw
        expected_true = sequential_true_oef_ref(signal, mask, timeline, f_min, beta, f_d, eps=eps)
        _assert_close_fp64(actual, expected_true, dtype=dtype, backward=False)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
def test_torch_loop_supported_dtypes_forward_and_backward(
    device: str, dtype: torch.dtype, mask_3d: bool
) -> None:
    # Plain-English purpose:
    #   Verify that the pure-PyTorch exact One-Euro loop produces accurate forward
    #   values and finite, accurate backward gradients across all four supported
    #   floating-point precisions (float16, bfloat16, float32, float64) for both
    #   shared 2D `(N, 1, T)` and per-channel 3D `(N, C, T)` masks—including catching
    #   any float16 `0 * inf = NaN` gradient overflow on non-update frames.
    # Tensors:
    #   - x_clean, alpha_d, grad_output: shape (3, 5, 45), dtype in {float16, bfloat16,
    #     float32, float64} on `device`, derived from a noisy 0.8 Hz sine wave with
    #     random leading/interior/trailing gaps (seed=100 + int(mask_3d)).
    #   - i_first, i_update: bool shape (3, 1, 45) for mask2d or (3, 5, 45) for mask3d.
    #   - delta_t: same shape as masks and same dtype as `x_clean`.
    #   - f_min, beta: shape (5,), same dtype as `x_clean`.
    _run_torch_fwd_bwd_parity(
        device,
        (3, 5, 45),
        dtype=dtype,
        mask_3d=mask_3d,
        mask_pattern="gaps",
        seed=100 + int(mask_3d),
        check_true_seq_ref=True,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("T", [0, 1, 2, 7, 31, 32, 33, 64, 129, 512])
def test_torch_loop_various_lengths(device: str, T: int) -> None:
    # Plain-English purpose:
    #   Check that the pure-PyTorch exact loop matches the textbook One-Euro filter
    #   and float64 reference gradients across empty, single-frame, odd, power-of-two,
    #   and long sequence lengths.
    # Tensors:
    #   - x_clean, alpha_d, grad_output: shape (2, 3, T) with T in {0, 1, 2, 7, 31, 32,
    #     33, 64, 129, 512}, dtype float32 on `device`, derived from noisy sine inputs
    #     with gaps (seed=200 + T).
    #   - i_first, i_update, delta_t: shared 2D mask shape (2, 1, T) on `device`.
    #   - f_min, beta: shape (3,), dtype float32 on `device`.
    _run_torch_fwd_bwd_parity(
        device,
        (2, 3, T),
        dtype=torch.float32,
        mask_3d=False,
        mask_pattern="gaps",
        seed=200 + T,
        check_true_seq_ref=True,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 37),    # N*C = 1
        (3, 7, 65),    # N*C = 21 (not multiple of 32)
        (5, 7, 35),    # N*C = 35 (> 32, not multiple of 32)
        (16, 40, 33),  # N*C = 640
    ],
)
def test_torch_loop_batch_channel_sizes(device: str, shape: tuple[int, int, int]) -> None:
    # Plain-English purpose:
    #   Verify that the pure-PyTorch exact loop handles single-sequence, non-warp-aligned
    #   (non-multiple of 32), and larger `(N, C)` shapes accurately in forward and backward.
    # Tensors:
    #   - x_clean, alpha_d, grad_output: shape in {(1, 1, 37), (3, 7, 65), (5, 7, 35),
    #     (16, 40, 33)}, dtype float32 on `device`, with per-channel 3D masks and gaps
    #     (seed=300 + N*10 + C).
    #   - f_min, beta: shape (C,), dtype float32 on `device`.
    _run_torch_fwd_bwd_parity(
        device,
        shape,
        dtype=torch.float32,
        mask_3d=True,
        mask_pattern="gaps",
        seed=300 + shape[0] * 10 + shape[1],
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
@pytest.mark.parametrize("mask_pattern", ["all_valid", "all_masked", "single_valid", "gaps"])
def test_torch_loop_mask_patterns(device: str, mask_3d: bool, mask_pattern: str) -> None:
    # Plain-English purpose:
    #   Confirm that all edge-case validity patterns—fully valid, completely masked,
    #   single valid frame, and arbitrary gaps—match the textbook One-Euro filter and
    #   produce exact zero outputs and zero gradients when every frame is masked out.
    # Tensors:
    #   - x_clean, alpha_d, grad_output: shape (4, 3, 29), dtype float32 on `device`,
    #     generated with seed=400 + int(mask_3d) (and seed=410 for all-masked zero check).
    #   - i_first, i_update, delta_t: shape (4, 1, 29) for mask2d or (4, 3, 29) for mask3d.
    #   - f_min, beta: shape (3,), dtype float32 on `device`.
    _run_torch_fwd_bwd_parity(
        device,
        (4, 3, 29),
        dtype=torch.float32,
        mask_3d=mask_3d,
        mask_pattern=mask_pattern,
        seed=400 + int(mask_3d),
        check_true_seq_ref=True,
    )

    if mask_pattern == "all_masked":
        (xc, if_, iu, dt, ad, fm, bt), _ = _make_exact_loop_case(
            4, 3, 29, device=device, dtype=torch.float32, mask_3d=mask_3d, mask_pattern="all_masked", seed=410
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


@pytest.mark.parametrize("device", DEVICES)
def test_torch_loop_2d_vs_expanded_3d_mask_equivalence(device: str) -> None:
    # Plain-English purpose:
    #   Verify that broadcasting a shared 2D `(N, 1, T)` mask produces the exact same
    #   forward outputs and gradients as passing an explicitly expanded 3D `(N, C, T)`
    #   copy of that mask.
    # Tensors:
    #   - x_clean, alpha_d, grad_output: shape (3, 5, 40), dtype float32 on `device`
    #     (seed=420 / 421).
    #   - i_first, i_update, delta_t: shape (3, 1, 40) compared against `.expand(-1, 5, -1).contiguous()`.
    #   - f_min, beta: shape (5,), dtype float32 on `device`.
    (xc, if_2d, iu_2d, dt_2d, ad, fm, bt), _ = _make_exact_loop_case(
        3, 5, 40, device=device, dtype=torch.float32, mask_3d=False, mask_pattern="gaps", seed=420
    )
    grad_output = torch.randn(
        (3, 5, 40), dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(421)
    ).to(device=device)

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


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
def test_torch_loop_non_contiguous_inputs(device: str, mask_3d: bool) -> None:
    # Plain-English purpose:
    #   Make sure the pure-PyTorch exact loop produces the exact right forward outputs
    #   and gradients when 3D inputs are stored in transposed (non-contiguous) memory
    #   layouts and 1D parameter vectors (`f_min`, `beta`) have non-unit strides.
    # Tensors:
    #   - x_clean, alpha_d, grad_output: shape (3, 5, 43), dtype float32 on `device`,
    #     transposed via `.transpose(1, 2).contiguous().transpose(1, 2)` (seed=500 + int(mask_3d)).
    #   - i_first, i_update, delta_t: transposed 2D `(3, 1, 43)` or 3D `(3, 5, 43)` views.
    #   - f_min, beta: strided 1D views sliced with `[::2]` from length-10 buffers.
    N, C, T = 3, 5, 43
    (xc, if_, iu, dt, ad, fm, bt), _ = _make_exact_loop_case(
        N, C, T, device=device, dtype=torch.float32, mask_3d=mask_3d, mask_pattern="gaps", seed=500 + int(mask_3d)
    )
    grad_output = torch.randn(
        (N, C, T), dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(505)
    ).to(device=device)

    xc_nc = xc.transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_(True)
    ad_nc = ad.transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_(True)
    go_nc = grad_output.transpose(1, 2).contiguous().transpose(1, 2)
    if_nc = if_.transpose(1, 2).contiguous().transpose(1, 2)
    iu_nc = iu.transpose(1, 2).contiguous().transpose(1, 2)
    dt_nc = dt.transpose(1, 2).contiguous().transpose(1, 2)

    fm_pad = torch.zeros((2 * C,), device=device, dtype=torch.float32)
    fm_pad[::2] = fm
    fm_nc = fm_pad[::2].detach().requires_grad_(True)
    bt_pad = torch.zeros((2 * C,), device=device, dtype=torch.float32)
    bt_pad[::2] = bt
    bt_nc = bt_pad[::2].detach().requires_grad_(True)

    assert not xc_nc.is_contiguous()
    assert not ad_nc.is_contiguous()
    assert not go_nc.is_contiguous()
    assert not fm_nc.is_contiguous()
    assert not bt_nc.is_contiguous()

    actual = exact_loop(xc_nc, if_nc, iu_nc, dt_nc, ad_nc, fm_nc, bt_nc, 1e-6)
    actual.backward(go_nc)

    exp_out, exp_dxc, exp_dad, exp_dfm, exp_dbt = _run_exact_loop_ref_fp64(
        xc, if_, iu, dt, ad, fm, bt, grad_output, eps=1e-6
    )
    _assert_close_fp64(actual, exp_out, dtype=torch.float32, backward=False)
    _assert_close_fp64(xc_nc.grad, exp_dxc, dtype=torch.float32, backward=True)
    _assert_close_fp64(ad_nc.grad, exp_dad, dtype=torch.float32, backward=True)
    _assert_close_fp64(fm_nc.grad, exp_dfm, dtype=torch.float32, backward=True)
    _assert_close_fp64(bt_nc.grad, exp_dbt, dtype=torch.float32, backward=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0, 4, 32), (2, 0, 32), (2, 4, 0)])
@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
def test_torch_loop_empty_tensors(
    device: str, shape: tuple[int, int, int], mask_3d: bool
) -> None:
    # Plain-English purpose:
    #   Ensure that giving the pure-PyTorch exact loop an empty batch (`N=0`), zero
    #   channels (`C=0`), or a zero-length sequence (`T=0`) does not crash and returns
    #   an empty tensor of the exact same shape while supporting backpropagation cleanly.
    # Tensors:
    #   - x_clean, alpha_d, grad_output: empty float32 tensors on `device` with shape
    #     in {(0, 4, 32), (2, 0, 32), (2, 4, 0)}.
    #   - i_first, i_update, delta_t: empty tensors with shape `(N, 1, T)` or `(N, C, T)`.
    #   - f_min, beta: shape `(C,)`, dtype float32 on `device`.
    N, C, T = shape
    m_c = C if mask_3d else 1

    xc = torch.empty((N, C, T), device=device, dtype=torch.float32, requires_grad=True)
    if_ = torch.empty((N, m_c, T), device=device, dtype=torch.bool)
    iu = torch.empty((N, m_c, T), device=device, dtype=torch.bool)
    dt = torch.empty((N, m_c, T), device=device, dtype=torch.float32)
    ad = torch.empty((N, C, T), device=device, dtype=torch.float32, requires_grad=True)
    fm = torch.ones((C,), device=device, dtype=torch.float32, requires_grad=True)
    bt = torch.ones((C,), device=device, dtype=torch.float32, requires_grad=True)
    go = torch.empty((N, C, T), device=device, dtype=torch.float32)

    out = exact_loop(xc, if_, iu, dt, ad, fm, bt, 1e-6)
    assert out.shape == (N, C, T)
    assert out.dtype == torch.float32
    out.backward(go)

    assert xc.grad is not None and xc.grad.shape == (N, C, T)
    if ad.grad is not None:
        assert ad.grad.shape == (N, C, T)
    else:
        assert T == 0
    if fm.grad is not None:
        assert fm.grad.shape == (C,)
        torch.testing.assert_close(fm.grad, torch.zeros_like(fm.grad), atol=0.0, rtol=0.0)
    if bt.grad is not None:
        assert bt.grad.shape == (C,)
        torch.testing.assert_close(bt.grad, torch.zeros_like(bt.grad), atol=0.0, rtol=0.0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mask_3d", [False, True], ids=["mask2d", "mask3d"])
@pytest.mark.parametrize("T", [1, 10])
def test_torch_loop_gradcheck_float64(device: str, mask_3d: bool, T: int) -> None:
    # Plain-English purpose:
    #   Numerically verify analytical autograd derivatives of the pure-PyTorch exact
    #   loop against finite differences (`torch.autograd.gradcheck`) in double precision
    #   for both single-step (`T=1`) and multi-step (`T=10`) sequences with gaps.
    # Tensors:
    #   - signal, x_clean, alpha_d: shape (2, 2, T) with T in {1, 10}, dtype float64 on
    #     `device`, generated from seed=600 + T + int(mask_3d).
    #   - mask: 2D `(2, T)` or 3D `(2, 2, T)` bool tensor with leading/interior/trailing
    #     gaps and an all-masked channel.
    #   - f_min, beta, f_d: shape (2,), dtype float64 on `device`.
    N, C = 2, 2
    gen = torch.Generator(device="cpu").manual_seed(600 + T + int(mask_3d))
    dt_steps = torch.empty((N, T), dtype=torch.float64).uniform_(0.05, 0.15, generator=gen)
    timeline = torch.cumsum(dt_steps, dim=-1).to(device=device)
    signal = torch.randn((N, C, T), dtype=torch.float64, generator=gen).to(device=device)
    f_min = torch.empty((C,), dtype=torch.float64).uniform_(0.5, 1.5, generator=gen).to(device=device)
    beta = torch.empty((C,), dtype=torch.float64).uniform_(0.1, 0.4, generator=gen).to(device=device)
    f_d = torch.empty((C,), dtype=torch.float64).uniform_(0.8, 2.0, generator=gen).to(device=device)

    if T == 1:
        mask = torch.ones((N, C, 1) if mask_3d else (N, 1), dtype=torch.bool, device=device)
        if mask_3d:
            mask[1, 1, 0] = False
        else:
            mask[1, 0] = False
    elif not mask_3d:
        mask = torch.ones((N, T), dtype=torch.bool, device=device)
        mask[0, :2] = False
        mask[0, 5:7] = False
        mask[1, 8:] = False
    else:
        mask = torch.ones((N, C, T), dtype=torch.bool, device=device)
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
