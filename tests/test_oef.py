"""End-to-end tests for `OneEuroFilter` and `OneEuroFilterModule` across all backends."""

from __future__ import annotations

import pytest
import torch

from torchoef import OneEuroFilter, OneEuroFilterModule

from conftest import (
    CUDA_AVAILABLE,
    CUDA_EXT_AVAILABLE,
    TRITON_AVAILABLE,
    sequential_true_oef_ref,
)


ALL_BACKEND_PARAMS = [
    pytest.param("torch", "cpu", id="torch-cpu"),
    pytest.param(
        "torch",
        "cuda",
        id="torch-cuda",
        marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="No CUDA GPU available"),
    ),
    pytest.param(
        "triton",
        "cuda",
        id="triton-cuda",
        marks=[
            pytest.mark.triton,
            pytest.mark.skipif(not TRITON_AVAILABLE, reason="CUDA GPU and Triton required"),
        ],
    ),
    pytest.param(
        "cuda",
        "cuda",
        id="cuda-cuda",
        marks=[
            pytest.mark.cuda,
            pytest.mark.skipif(not CUDA_EXT_AVAILABLE, reason="CUDA extension unavailable"),
        ],
    ),
]


def _make_oef_inputs(
    N: int,
    C: int,
    T: int,
    *,
    device: str,
    dtype: torch.dtype = torch.float32,
    seed: int = 1000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create reproducible noisy signal, mask, ascending timeline, and filter params."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    t_base = torch.linspace(0.0, 2.0, T, dtype=torch.float32)
    # Smooth sine wave + small random jitter to mimic a real noisy sensor recording
    smooth = torch.sin(2.0 * torch.pi * 1.5 * t_base).view(1, 1, T).expand(N, C, T)
    noise = 0.2 * torch.randn((N, C, T), dtype=torch.float32, generator=gen)
    signal = (smooth + noise).to(device=device, dtype=dtype)
    mask = torch.ones((N, T), dtype=torch.bool, device=device)
    timeline = t_base.unsqueeze(0).expand(N, T).contiguous().to(device=device, dtype=dtype)
    f_min = torch.empty((C,), dtype=torch.float32).uniform_(0.5, 2.0, generator=gen).to(device=device, dtype=dtype)
    beta = torch.empty((C,), dtype=torch.float32).uniform_(0.05, 0.5, generator=gen).to(device=device, dtype=dtype)
    f_d = torch.empty((C,), dtype=torch.float32).uniform_(0.8, 2.5, generator=gen).to(device=device, dtype=dtype)
    return signal, mask, timeline, f_min, beta, f_d


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
def test_oef_constant_cutoff_matches_true_sequential_filter(backend: str, device: str) -> None:
    # Plain-English purpose:
    #   When the speed-adaptation knob (`beta`) is set to zero, the One-Euro filter
    #   reduces to a classic constant-smoothing low-pass filter where a single pass
    #   (`n_loops=1`) is mathematically exact. This checks that every backend matches
    #   the textbook frame-by-frame filter down to floating-point rounding.
    # Tensors:
    #   - signal: shape (2, 3, 64), dtype float32 on `device`, sine wave (1.5 Hz over
    #     [0, 2] seconds) plus 0.2 * N(0, 1) noise (seed=1001).
    #   - mask: shape (2, 64), dtype bool on `device`, all True via `torch.ones((2, 64),
    #     dtype=torch.bool)`.
    #   - timeline: shape (2, 64), dtype float32 on `device`, evenly spaced timestamps
    #     from 0.0 to 2.0 via `torch.linspace(0.0, 2.0, 64)` broadcast across batch 2.
    #   - f_min: shape (3,), dtype float32 on `device`, uniform in [0.5, 2.0] (seed=1001).
    #   - beta: shape (3,), dtype float32 on `device`, all zeros via `torch.zeros((3,))`.
    #   - f_d: shape (3,), dtype float32 on `device`, uniform in [0.8, 2.5] (seed=1001).
    signal, mask, timeline, f_min, _beta, f_d = _make_oef_inputs(2, 3, 64, device=device, seed=1001)
    beta = torch.zeros_like(f_min)

    oef = OneEuroFilter(n_loops=1, backend=backend)
    actual = oef(signal, mask, timeline, f_min, beta, f_d)
    expected = sequential_true_oef_ref(signal, mask, timeline, f_min, beta, f_d, eps=oef.eps)

    torch.testing.assert_close(
        actual.detach().to(device="cpu", dtype=torch.float64),
        expected,
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
def test_oef_converges_to_true_sequential_filter_as_loops_increase(backend: str, device: str) -> None:
    # Plain-English purpose:
    #   Because `torchoef` solves the adaptive One-Euro filter in parallel using
    #   repeated refinement steps (`n_loops`), running more loops should bring its
    #   smoothed signal closer and closer to the classic frame-by-frame One-Euro filter.
    # Tensors:
    #   - signal: shape (2, 3, 96), dtype float32 on `device`, 1.5 Hz sine wave over
    #     [0, 2] seconds plus 0.2 * N(0, 1) jitter (seed=1002).
    #   - mask: shape (2, 96), dtype bool on `device`, all True via `torch.ones(...)`.
    #   - timeline: shape (2, 96), dtype float32 on `device`, evenly spaced timestamps
    #     from 0.0 to 2.0 via `torch.linspace(0.0, 2.0, 96)` expanded to (2, 96).
    #   - f_min: shape (3,), dtype float32 on `device`, uniform in [0.5, 2.0] (seed=1002).
    #   - beta: shape (3,), dtype float32 on `device`, uniform in [0.05, 0.5] (seed=1002).
    #   - f_d: shape (3,), dtype float32 on `device`, uniform in [0.8, 2.5] (seed=1002).
    signal, mask, timeline, f_min, beta, f_d = _make_oef_inputs(2, 3, 96, device=device, seed=1002)
    expected = sequential_true_oef_ref(signal, mask, timeline, f_min, beta, f_d, eps=1e-6)

    out_1 = OneEuroFilter(n_loops=1, backend=backend)(signal, mask, timeline, f_min, beta, f_d)
    out_8 = OneEuroFilter(n_loops=8, backend=backend)(signal, mask, timeline, f_min, beta, f_d)

    err_1 = (out_1.detach().to(device="cpu", dtype=torch.float64) - expected).abs().max().item()
    err_8 = (out_8.detach().to(device="cpu", dtype=torch.float64) - expected).abs().max().item()
    assert err_8 < err_1
    assert err_8 < 1e-3


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
def test_oef_mask_leading_gaps_trailing_and_all_masked(backend: str, device: str) -> None:
    # Plain-English purpose:
    #   Real recordings often have missing frames (dropped sensor packets, pauses, or
    #   padding at the start/end). This test checks four scenarios in one batch:
    #   sequence 0 has leading, middle, and trailing missing frames; sequence 1 has only
    #   one valid frame; sequence 2 has every frame masked out; sequence 3 has all frames
    #   valid—verifying every case matches the textbook filter with zero NaN/Inf values.
    # Tensors:
    #   - signal: shape (4, 2, 24), dtype float32 on `device`, 1.5 Hz sine wave + 0.2 * N(0, 1)
    #     jitter (seed=1003), with masked entries overwritten by extreme sentinel `999.0`
    #     to prove masked frames never leak into valid outputs.
    #   - mask: shape (4, 24), dtype bool on `device`, manually constructed per sequence:
    #     row 0 has valid frames at indices [3..9] and [14..19] (leading/interior/trailing gaps),
    #     row 1 has a single valid frame at index 10,
    #     row 2 is all False (completely masked),
    #     row 3 is all True.
    #   - timeline: shape (4, 24), dtype float32 on `device`, `torch.linspace(0.0, 2.0, 24)`
    #     expanded to (4, 24).
    #   - f_min, beta, f_d: shape (2,), dtype float32 on `device`, `beta` set to 0.1 via
    #     `torch.full((2,), 0.1)`, `f_min` uniform in [0.5, 2.0], `f_d` uniform in [0.8, 2.5]
    #     (seed=1003).
    signal, _, timeline, f_min, _, f_d = _make_oef_inputs(4, 2, 24, device=device, seed=1003)
    beta = torch.full((2,), 0.1, dtype=torch.float32, device=device)

    mask = torch.zeros((4, 24), dtype=torch.bool, device=device)
    mask[0, 3:10] = True
    mask[0, 14:20] = True
    mask[1, 10] = True
    # mask[2, :] stays all False
    mask[3, :] = True

    # Poison masked signal frames with a huge value to guarantee they are ignored
    signal = torch.where(mask.unsqueeze(1), signal, torch.full_like(signal, 999.0))

    oef = OneEuroFilter(n_loops=8, backend=backend)
    actual = oef(signal, mask, timeline, f_min, beta, f_d)
    expected = sequential_true_oef_ref(signal, mask, timeline, f_min, beta, f_d, eps=oef.eps)

    assert torch.isfinite(actual).all()
    # All-masked sequence (row 2) must stay identically zero
    torch.testing.assert_close(actual[2], torch.zeros_like(actual[2]), atol=1e-6, rtol=0.0)
    # Leading masked frames (row 0, t < 3) must stay zero before first valid frame
    torch.testing.assert_close(actual[0, :, :3], torch.zeros_like(actual[0, :, :3]), atol=1e-6, rtol=0.0)
    # Single valid frame (row 1, t >= 10) must hold its value forward across trailing masks
    torch.testing.assert_close(
        actual[1, :, 10:],
        signal[1, :, 10:11].expand(-1, 14),
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        actual.detach().to(device="cpu", dtype=torch.float64),
        expected,
        atol=1e-3,
        rtol=1e-3,
    )


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
def test_oef_irregular_and_duplicate_timestamps(backend: str, device: str) -> None:
    # Plain-English purpose:
    #   Sensors do not always sample at a steady frame rate—sometimes timestamps arrive
    #   at uneven intervals or two frames share the exact same timestamp. This verifies
    #   that irregular spacing and zero-length time gaps (`delta_t == 0`, clamped by
    #   `eps`) remain numerically stable and match the textbook One-Euro filter.
    # Tensors:
    #   - signal: shape (2, 3, 40), dtype float32 on `device`, 1.5 Hz sine wave + 0.2 * N(0, 1)
    #     jitter (seed=1004).
    #   - mask: shape (2, 40), dtype bool on `device`, all True via `torch.ones(...)`.
    #   - dt_steps: shape (2, 40), dtype float32 on CPU, uniform in [0.005, 0.08] (seed=1005)
    #     with duplicate timestamps injected by zeroing `dt_steps[:, 12] = 0.0` and
    #     `dt_steps[:, 27] = 0.0`; `timeline = torch.cumsum(dt_steps, dim=-1)` moved to `device`.
    #   - f_min, beta, f_d: shape (3,), dtype float32 on `device`, generated from seed=1004
    #     (`f_min` in [0.5, 2.0], `beta` in [0.05, 0.5], `f_d` in [0.8, 2.5]).
    signal, mask, _, f_min, beta, f_d = _make_oef_inputs(2, 3, 40, device=device, seed=1004)
    dt_gen = torch.Generator(device="cpu").manual_seed(1005)
    dt_steps = torch.empty((2, 40), dtype=torch.float32).uniform_(0.005, 0.08, generator=dt_gen)
    dt_steps[:, 12] = 0.0
    dt_steps[:, 27] = 0.0
    timeline = torch.cumsum(dt_steps, dim=-1).to(device)

    oef = OneEuroFilter(eps=1e-4, n_loops=8, backend=backend)
    actual = oef(signal, mask, timeline, f_min, beta, f_d)
    expected = sequential_true_oef_ref(signal, mask, timeline, f_min, beta, f_d, eps=1e-4)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual.detach().to(device="cpu", dtype=torch.float64),
        expected,
        atol=2e-3,
        rtol=2e-3,
    )


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
def test_oef_skip_grad_behavior(backend: str, device: str) -> None:
    # Plain-English purpose:
    #   `skip_grad=True` is a memory-saving option that computes gradients only through
    #   the final refinement loop instead of every loop. This verifies that:
    #   (1) the smoothed output signal is identical whether `skip_grad` is on or off,
    #   (2) all gradients stay finite, and (3) when `n_loops=1`, `skip_grad=True` and
    #   `skip_grad=False` produce the exact same gradients.
    # Tensors:
    #   - signal: shape (2, 3, 48), dtype float32 on `device`, 1.5 Hz sine wave + 0.2 * N(0, 1)
    #     jitter (seed=1006), cloned with `requires_grad=True` for each run.
    #   - mask: shape (2, 48), dtype bool on `device`, all True via `torch.ones(...)`.
    #   - timeline: shape (2, 48), dtype float32 on `device`, `torch.linspace(0.0, 2.0, 48)`
    #     expanded to (2, 48).
    #   - f_min, beta, f_d: shape (3,), dtype float32 on `device`, generated from seed=1006
    #     with `requires_grad=True` on each cloned copy.
    #   - grad_output: shape (2, 3, 48), dtype float32 on `device`, standard normal N(0, 1)
    #     (seed=1007).
    signal, mask, timeline, f_min, beta, f_d = _make_oef_inputs(2, 3, 48, device=device, seed=1006)
    grad_output = torch.randn((2, 3, 48), dtype=torch.float32, generator=torch.Generator().manual_seed(1007)).to(device)

    # Case A: n_loops = 4 -> identical forward output, finite gradients
    s_full = signal.clone().requires_grad_(True)
    fm_full = f_min.clone().requires_grad_(True)
    b_full = beta.clone().requires_grad_(True)
    fd_full = f_d.clone().requires_grad_(True)
    out_full = OneEuroFilter(n_loops=4, skip_grad=False, backend=backend)(
        s_full, mask, timeline, fm_full, b_full, fd_full
    )
    out_full.backward(grad_output)

    s_skip = signal.clone().requires_grad_(True)
    fm_skip = f_min.clone().requires_grad_(True)
    b_skip = beta.clone().requires_grad_(True)
    fd_skip = f_d.clone().requires_grad_(True)
    out_skip = OneEuroFilter(n_loops=4, skip_grad=True, backend=backend)(
        s_skip, mask, timeline, fm_skip, b_skip, fd_skip
    )
    out_skip.backward(grad_output)

    torch.testing.assert_close(out_skip, out_full, atol=1e-6, rtol=1e-6)
    for g in (s_skip.grad, fm_skip.grad, b_skip.grad, fd_skip.grad):
        assert g is not None and torch.isfinite(g).all()

    # Case B: n_loops = 1 -> gradients must match identically
    s_1a = signal.clone().requires_grad_(True)
    s_1b = signal.clone().requires_grad_(True)
    OneEuroFilter(n_loops=1, skip_grad=False, backend=backend)(s_1a, mask, timeline, f_min, beta, f_d).backward(
        grad_output
    )
    OneEuroFilter(n_loops=1, skip_grad=True, backend=backend)(s_1b, mask, timeline, f_min, beta, f_d).backward(
        grad_output
    )
    torch.testing.assert_close(s_1a.grad, s_1b.grad, atol=1e-6, rtol=1e-6)

    # Case C: oscillatory signal where dynamic relaxation actively damps w < 1.0
    osc_gen = torch.Generator(device="cpu").manual_seed(1011)
    osc_signal = signal + 0.6 * torch.randn((2, 3, 48), dtype=torch.float32, generator=osc_gen).to(device)
    osc_beta = torch.full((3,), 2.0, dtype=torch.float32, device=device)
    osc_f_min = torch.full((3,), 0.1, dtype=torch.float32, device=device)

    so_full = osc_signal.clone().requires_grad_(True)
    fmo_full = osc_f_min.clone().requires_grad_(True)
    bo_full = osc_beta.clone().requires_grad_(True)
    fdo_full = f_d.clone().requires_grad_(True)
    out_osc_full = OneEuroFilter(n_loops=8, skip_grad=False, backend=backend, relaxation="adaptive")(
        so_full, mask, timeline, fmo_full, bo_full, fdo_full
    )
    out_osc_full.backward(grad_output)

    so_skip = osc_signal.clone().requires_grad_(True)
    fmo_skip = osc_f_min.clone().requires_grad_(True)
    bo_skip = osc_beta.clone().requires_grad_(True)
    fdo_skip = f_d.clone().requires_grad_(True)
    out_osc_skip = OneEuroFilter(n_loops=8, skip_grad=True, backend=backend, relaxation="adaptive")(
        so_skip, mask, timeline, fmo_skip, bo_skip, fdo_skip
    )
    out_osc_skip.backward(grad_output)

    torch.testing.assert_close(out_osc_skip, out_osc_full, atol=1e-6, rtol=1e-6)
    for g in (so_skip.grad, fmo_skip.grad, bo_skip.grad, fdo_skip.grad):
        assert g is not None and torch.isfinite(g).all()


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
def test_oef_learnable_module_training_step(backend: str, device: str) -> None:
    # Plain-English purpose:
    #   Verify that `OneEuroFilterModule` (the trainable PyTorch layer version) can
    #   learn its smoothing parameters (`f_min`, `beta`, `f_d`) via standard
    #   backpropagation: all three parameters receive finite, non-zero gradients and
    #   update cleanly after an optimizer step.
    # Tensors:
    #   - signal: shape (2, 4, 64), dtype float32 on `device`, 1.5 Hz sine wave + 0.2 * N(0, 1)
    #     noise (seed=1008), with `requires_grad=True`.
    #   - mask: shape (2, 64), dtype bool on `device`, all True via `torch.ones(...)`.
    #   - timeline: shape (2, 64), dtype float32 on `device`, `torch.linspace(0.0, 2.0, 64)`
    #     expanded to (2, 64).
    #   - target: shape (2, 4, 64), dtype float32 on `device`, clean noise-free 1.5 Hz
    #     sine wave `torch.sin(2 * pi * 1.5 * timeline)`.
    #   - module parameters (`f_min`, `beta`, `f_d`): each shape (4,), dtype float32 on
    #     `device`, initialized to zeros by `OneEuroFilterModule(n_channels=4)`.
    signal, mask, timeline, _, _, _ = _make_oef_inputs(2, 4, 64, device=device, seed=1008)
    signal.requires_grad_(True)
    target = torch.sin(2.0 * torch.pi * 1.5 * timeline).unsqueeze(1).expand_as(signal)

    mod = OneEuroFilterModule(n_channels=4, n_loops=4, backend=backend).to(device)
    opt = torch.optim.Adam(mod.parameters(), lr=1e-2)

    before = [p.detach().clone() for p in mod.parameters()]
    pred = mod(signal, mask, timeline)
    loss = torch.nn.functional.mse_loss(pred, target)
    loss.backward()

    assert signal.grad is not None and torch.isfinite(signal.grad).all()
    for name, p in mod.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"

    opt.step()
    for prev, curr in zip(before, mod.parameters()):
        assert not torch.equal(prev, curr.detach())


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU required for cross-backend parity")
def test_oef_cross_backend_parity_forward_and_backward() -> None:
    # Plain-English purpose:
    #   Check that all available GPU backends (`torch`, `triton`, and `cuda`) compute
    #   virtually identical smoothed outputs and training gradients for the exact same
    #   input recording—proving that switching backends for speed does not change the
    #   behavior of a model.
    # Tensors:
    #   - signal: shape (2, 4, 150), dtype float32 on CUDA, 1.5 Hz sine wave + 0.2 * N(0, 1)
    #     noise (seed=1009), cloned with `requires_grad=True` per backend.
    #   - mask: shape (2, 150), dtype bool on CUDA, all True except frames 40..45 and
    #     140..149 masked to False.
    #   - timeline: shape (2, 150), dtype float32 on CUDA, `torch.linspace(0.0, 2.0, 150)`
    #     expanded to (2, 150).
    #   - f_min, beta, f_d: shape (4,), dtype float32 on CUDA, generated from seed=1009
    #     (`f_min` in [0.5, 2.0], `beta` in [0.05, 0.5], `f_d` in [0.8, 2.5]), cloned
    #     with `requires_grad=True` per backend.
    #   - grad_output: shape (2, 4, 150), dtype float32 on CUDA, standard normal N(0, 1)
    #     (seed=1010).
    backends = ["torch"]
    if TRITON_AVAILABLE:
        backends.append("triton")
    if CUDA_EXT_AVAILABLE:
        backends.append("cuda")
    if len(backends) < 2:
        pytest.skip("Need at least two CUDA-capable backends to test parity")

    signal, mask, timeline, f_min, beta, f_d = _make_oef_inputs(2, 4, 150, device="cuda", seed=1009)
    mask[:, 40:46] = False
    mask[:, 140:] = False
    grad_output = torch.randn((2, 4, 150), dtype=torch.float32, generator=torch.Generator().manual_seed(1010)).to("cuda")

    results: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for b in backends:
        s = signal.clone().requires_grad_(True)
        fm = f_min.clone().requires_grad_(True)
        bt = beta.clone().requires_grad_(True)
        fd = f_d.clone().requires_grad_(True)
        out = OneEuroFilter(n_loops=4, backend=b)(s, mask, timeline, fm, bt, fd)
        out.backward(grad_output)
        results[b] = (out.detach(), s.grad.detach(), fm.grad.detach(), bt.grad.detach(), fd.grad.detach())

    ref_out, ref_ds, ref_dfm, ref_dbt, ref_dfd = results["torch"]
    for b in backends[1:]:
        out, ds, dfm, dbt, dfd = results[b]
        torch.testing.assert_close(out, ref_out, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(ds, ref_ds, atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(dfm, ref_dfm, atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(dbt, ref_dbt, atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(dfd, ref_dfd, atol=5e-4, rtol=5e-4)

    # Also verify parity on an oscillatory signal where adaptive relaxation actively damps w < 1.0
    osc_gen = torch.Generator(device="cpu").manual_seed(1012)
    osc_signal = torch.randn((2, 4, 150), dtype=torch.float32, generator=osc_gen).to("cuda")
    osc_signal = torch.where(mask.unsqueeze(1), osc_signal, torch.zeros_like(osc_signal))
    osc_f_min = torch.full((4,), 0.1, dtype=torch.float32, device="cuda")
    osc_beta = torch.full((4,), 2.0, dtype=torch.float32, device="cuda")
    osc_f_d = torch.full((4,), 1.0, dtype=torch.float32, device="cuda")

    osc_results: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for b in backends:
        s = osc_signal.clone().requires_grad_(True)
        fm = osc_f_min.clone().requires_grad_(True)
        bt = osc_beta.clone().requires_grad_(True)
        fd = osc_f_d.clone().requires_grad_(True)
        out = OneEuroFilter(n_loops=8, backend=b, relaxation="adaptive")(s, mask, timeline, fm, bt, fd)
        out.backward(grad_output)
        osc_results[b] = (out.detach(), s.grad.detach(), fm.grad.detach(), bt.grad.detach(), fd.grad.detach())

    ref_o, ref_ods, ref_odfm, ref_odbt, ref_odfd = osc_results["torch"]
    for b in backends[1:]:
        out, ds, dfm, dbt, dfd = osc_results[b]
        torch.testing.assert_close(out, ref_o, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(ds, ref_ods, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(dfm, ref_odfm, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(dbt, ref_odbt, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(dfd, ref_odfd, atol=1e-3, rtol=1e-3)


def test_oef_invalid_constructor_arguments() -> None:
    # Plain-English purpose:
    #   Make sure `OneEuroFilter` and `OneEuroFilterModule` immediately reject invalid
    #   configuration settings (such as zero/negative `eps`, zero loops, zero channels,
    #   an unknown backend name, or invalid `relaxation` settings) with a clear error.
    # Tensors:
    #   - None (constructor-only validation test; no tensors are allocated).
    with pytest.raises(AssertionError):
        OneEuroFilter(eps=0.0)
    with pytest.raises(AssertionError):
        OneEuroFilter(n_loops=0)
    with pytest.raises(AssertionError):
        OneEuroFilter(backend="unknown")  # type: ignore[arg-type]

    with pytest.raises(AssertionError):
        OneEuroFilterModule(n_channels=0)
    with pytest.raises(AssertionError):
        OneEuroFilterModule(n_channels=3, eps=-1e-6)
    with pytest.raises(AssertionError):
        OneEuroFilterModule(n_channels=3, n_loops=0)
    with pytest.raises(AssertionError):
        OneEuroFilterModule(n_channels=3, backend="unknown")  # type: ignore[arg-type]

    bad_relaxations: list[object] = [0.0, -0.5, 1.5, float("nan"), float("inf"), True, False, "unknown"]
    for bad in bad_relaxations:
        with pytest.raises(AssertionError):
            OneEuroFilter(relaxation=bad)  # type: ignore[arg-type]
        with pytest.raises(AssertionError):
            OneEuroFilterModule(n_channels=3, relaxation=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
def test_oef_adaptive_relaxation_stops_oscillation_and_improves_accuracy(backend: str, device: str) -> None:
    # Plain-English purpose:
    #   Verify that secant-norm dynamic under-relaxation (`relaxation="adaptive"`)
    #   suppresses the fixed-point oscillation of undamped Picard (`relaxation=1.0`)
    #   across noisy sine, white-noise, and large-amplitude signals, achieving much
    #   lower error at `n_loops=8` and `n_loops=16` and converging monotonically across
    #   `n_loops in (4, 8, 16)`.
    # Tensors:
    #   - Three test cases of shape (2, 1, 128), dtype float32 on `device`:
    #     (1) noisy 1.5 Hz sine + 0.5 * N(0, 1) with f_min=0.1, beta=2.0, f_d=1.0;
    #     (2) standard normal white noise with f_min=0.1, beta=2.0, f_d=1.0;
    #     (3) large-amplitude (100x) white noise with f_min=0.5, beta=0.1, f_d=1.0.
    T = 128
    t_base = torch.linspace(0.0, 2.0, T, dtype=torch.float32)
    timeline = t_base.unsqueeze(0).expand(2, T).contiguous().to(device)
    mask = torch.ones((2, T), dtype=torch.bool, device=device)

    sine = torch.sin(2.0 * torch.pi * 1.5 * t_base).view(1, 1, T).expand(2, 1, T)
    noisy_sine = (
        sine + 0.5 * torch.randn((2, 1, T), dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(2026))
    ).to(device)
    white = torch.randn((2, 1, T), dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(2027)).to(
        device
    )
    large_white = (
        100.0 * torch.randn((2, 1, T), dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(42))
    ).to(device)

    cases = [
        (noisy_sine, 0.1, 2.0, 1.0),
        (white, 0.1, 2.0, 1.0),
        (large_white, 0.5, 0.1, 1.0),
    ]

    for signal, fm_v, bt_v, fd_v in cases:
        f_min = torch.full((1,), fm_v, dtype=torch.float32, device=device)
        beta = torch.full((1,), bt_v, dtype=torch.float32, device=device)
        f_d = torch.full((1,), fd_v, dtype=torch.float32, device=device)
        expected = sequential_true_oef_ref(signal, mask, timeline, f_min, beta, f_d, eps=1e-6)

        errs_adaptive = {}
        for n_loops in (4, 8, 16):
            out_adapt = OneEuroFilter(n_loops=n_loops, backend=backend, relaxation="adaptive")(
                signal, mask, timeline, f_min, beta, f_d
            )
            err_adapt = (out_adapt.detach().to(device="cpu", dtype=torch.float64) - expected).abs().max().item()
            errs_adaptive[n_loops] = err_adapt

            if n_loops in (8, 16):
                out_picard = OneEuroFilter(n_loops=n_loops, backend=backend, relaxation=1.0)(
                    signal, mask, timeline, f_min, beta, f_d
                )
                err_picard = (out_picard.detach().to(device="cpu", dtype=torch.float64) - expected).abs().max().item()
                assert err_adapt < err_picard

        assert errs_adaptive[16] < errs_adaptive[8] < errs_adaptive[4]


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
def test_oef_adaptive_relaxation_prevents_gradient_explosion(backend: str, device: str) -> None:
    # Plain-English purpose:
    #   Verify that under noisy oscillatory conditions where undamped Picard iteration
    #   suffers severe unrolled backward gradient explosion at `n_loops=16`,
    #   `relaxation="adaptive"` keeps all input and parameter gradients finite and bounded.
    # Tensors:
    #   - signal: shape (1, 1, 128), dtype float32 on `device`, N(0, 1) noise (seed=42).
    #   - mask: shape (1, 128), dtype bool on `device`, all True.
    #   - timeline: shape (1, 128), dtype float32 on `device`, `torch.linspace(0.0, 2.0, 128)`.
    #   - f_min=0.1, beta=2.0, f_d=1.0 (shape (1,), float32 on `device`).
    #   - grad_output: shape (1, 1, 128), dtype float32 on `device`, N(0, 1) (seed=123).
    T = 128
    gen = torch.Generator(device="cpu").manual_seed(42)
    # Match the probing distribution where white noise triggers >1000x Picard blow-up
    _ = torch.randn((1, 1, T), dtype=torch.float32, generator=gen)
    _ = torch.randn((1, 1, T), dtype=torch.float32, generator=gen)
    signal = torch.randn((1, 1, T), dtype=torch.float32, generator=gen).to(device)
    mask = torch.ones((1, T), dtype=torch.bool, device=device)
    timeline = torch.linspace(0.0, 2.0, T, dtype=torch.float32, device=device).unsqueeze(0)
    grad_output = torch.randn((1, 1, T), dtype=torch.float32, generator=torch.Generator().manual_seed(123)).to(device)

    def _run_grad(relaxation: str | float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = signal.clone().requires_grad_(True)
        fm = torch.full((1,), 0.1, dtype=torch.float32, device=device, requires_grad=True)
        bt = torch.full((1,), 2.0, dtype=torch.float32, device=device, requires_grad=True)
        fd = torch.full((1,), 1.0, dtype=torch.float32, device=device, requires_grad=True)
        out = OneEuroFilter(n_loops=16, backend=backend, relaxation=relaxation)(s, mask, timeline, fm, bt, fd)  # type: ignore[arg-type]
        out.backward(grad_output)
        assert s.grad is not None and fm.grad is not None and bt.grad is not None and fd.grad is not None
        return s.grad.detach(), fm.grad.detach(), bt.grad.detach(), fd.grad.detach()

    ds_pic, dfm_pic, dbt_pic, dfd_pic = _run_grad(1.0)
    ds_adp, dfm_adp, dbt_adp, dfd_adp = _run_grad("adaptive")

    for g in (ds_adp, dfm_adp, dbt_adp, dfd_adp):
        assert torch.isfinite(g).all()

    assert ds_adp.norm().item() < 50.0
    assert dfm_adp.abs().max().item() < 50.0
    assert dbt_adp.abs().max().item() < 50.0
    assert dfd_adp.abs().max().item() < 50.0
    assert ds_pic.norm().item() > 1000.0
    assert ds_adp.norm().item() < ds_pic.norm().item() * 0.05


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
def test_oef_relaxation_modes_and_fixed_point_consistency(backend: str, device: str) -> None:
    # Plain-English purpose:
    #   Verify that all valid relaxation modes (`"adaptive"`, `0.5`, `1.0`) preserve
    #   exactness when `beta=0, n_loops=1`, converge to the same sequential One-Euro
    #   filter reference at `n_loops=16`, and work seamlessly in `OneEuroFilterModule`.
    # Tensors:
    #   - signal: shape (2, 3, 64), dtype float32 on `device`, 1.5 Hz sine + 0.2 * N(0, 1) (seed=1020).
    #   - mask: shape (2, 64), dtype bool on `device`, all True.
    #   - timeline: shape (2, 64), dtype float32 on `device`, `torch.linspace(0.0, 2.0, 64)`.
    signal, mask, timeline, f_min, beta, f_d = _make_oef_inputs(2, 3, 64, device=device, seed=1020)
    zero_beta = torch.zeros_like(beta)
    expected_const = sequential_true_oef_ref(signal, mask, timeline, f_min, zero_beta, f_d, eps=1e-6)
    expected_adapt = sequential_true_oef_ref(signal, mask, timeline, f_min, beta, f_d, eps=1e-6)

    for mode in ("adaptive", 0.5, 1.0):
        out_1 = OneEuroFilter(n_loops=1, backend=backend, relaxation=mode)(
            signal, mask, timeline, f_min, zero_beta, f_d
        )
        torch.testing.assert_close(
            out_1.detach().to(device="cpu", dtype=torch.float64),
            expected_const,
            atol=1e-4,
            rtol=1e-4,
        )

        out_16 = OneEuroFilter(n_loops=16, backend=backend, relaxation=mode)(
            signal, mask, timeline, f_min, beta, f_d
        )
        torch.testing.assert_close(
            out_16.detach().to(device="cpu", dtype=torch.float64),
            expected_adapt,
            atol=1e-3,
            rtol=1e-3,
        )

        mod = OneEuroFilterModule(n_channels=3, n_loops=4, backend=backend, relaxation=mode).to(device)
        s = signal.clone().requires_grad_(True)
        pred = mod(s, mask, timeline)
        pred.sum().backward()
        assert torch.isfinite(pred).all()
        assert s.grad is not None and torch.isfinite(s.grad).all()
        for p in mod.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.parametrize(
    "backend,device,dtype",
    [
        pytest.param("torch", "cpu", torch.float64, id="torch-cpu-fp64"),
        pytest.param("torch", "cpu", torch.float32, id="torch-cpu-fp32"),
        pytest.param("torch", "cpu", torch.float16, id="torch-cpu-fp16"),
        pytest.param("torch", "cpu", torch.bfloat16, id="torch-cpu-bf16"),
        pytest.param(
            "torch",
            "cuda",
            torch.float64,
            id="torch-cuda-fp64",
            marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="No CUDA GPU available"),
        ),
        pytest.param(
            "torch",
            "cuda",
            torch.float32,
            id="torch-cuda-fp32",
            marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="No CUDA GPU available"),
        ),
        pytest.param(
            "torch",
            "cuda",
            torch.float16,
            id="torch-cuda-fp16",
            marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="No CUDA GPU available"),
        ),
        pytest.param(
            "torch",
            "cuda",
            torch.bfloat16,
            id="torch-cuda-bf16",
            marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="No CUDA GPU available"),
        ),
        pytest.param(
            "triton",
            "cuda",
            torch.float32,
            id="triton-cuda-fp32",
            marks=[pytest.mark.triton, pytest.mark.skipif(not TRITON_AVAILABLE, reason="CUDA GPU and Triton required")],
        ),
        pytest.param(
            "triton",
            "cuda",
            torch.float16,
            id="triton-cuda-fp16",
            marks=[pytest.mark.triton, pytest.mark.skipif(not TRITON_AVAILABLE, reason="CUDA GPU and Triton required")],
        ),
        pytest.param(
            "triton",
            "cuda",
            torch.bfloat16,
            id="triton-cuda-bf16",
            marks=[pytest.mark.triton, pytest.mark.skipif(not TRITON_AVAILABLE, reason="CUDA GPU and Triton required")],
        ),
        pytest.param(
            "cuda",
            "cuda",
            torch.float32,
            id="cuda-cuda-fp32",
            marks=[pytest.mark.cuda, pytest.mark.skipif(not CUDA_EXT_AVAILABLE, reason="CUDA extension unavailable")],
        ),
        pytest.param(
            "cuda",
            "cuda",
            torch.float16,
            id="cuda-cuda-fp16",
            marks=[pytest.mark.cuda, pytest.mark.skipif(not CUDA_EXT_AVAILABLE, reason="CUDA extension unavailable")],
        ),
        pytest.param(
            "cuda",
            "cuda",
            torch.bfloat16,
            id="cuda-cuda-bf16",
            marks=[pytest.mark.cuda, pytest.mark.skipif(not CUDA_EXT_AVAILABLE, reason="CUDA extension unavailable")],
        ),
    ],
)
def test_oef_adaptive_relaxation_dtypes_and_extreme_scales(backend: str, device: str, dtype: torch.dtype) -> None:
    # Plain-English purpose:
    #   Ensure `relaxation="adaptive"` produces finite outputs and finite gradients
    #   across all supported dtypes (`float64`, `float32`, `float16`, `bfloat16`) and
    #   extreme signal scales (`1e-5` and `1e6`) without overflow or `0/0` NaNs.
    # Tensors:
    #   - signal: shape (2, 3, 48), dtype `dtype` on `device`, noisy sine (seed=1030).
    #   - extreme float32 signals: scaled by `1e-5` and `1e6` when `dtype == torch.float32`.
    signal, mask, timeline, f_min, beta, f_d = _make_oef_inputs(2, 3, 48, device=device, dtype=dtype, seed=1030)
    s = signal.clone().requires_grad_(True)
    fm = f_min.clone().requires_grad_(True)
    bt = beta.clone().requires_grad_(True)
    fd = f_d.clone().requires_grad_(True)

    eps = 1e-4 if dtype == torch.float16 else 1e-6
    out = OneEuroFilter(eps=eps, n_loops=8, backend=backend, relaxation="adaptive")(s, mask, timeline, fm, bt, fd)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    out.sum().backward()
    for g in (s.grad, fm.grad, bt.grad, fd.grad):
        assert g is not None and torch.isfinite(g).all()

    if dtype == torch.float32:
        for scale in (1e-5, 1e6):
            s_ext = (signal * scale).detach().requires_grad_(True)
            fm_ext = f_min.clone().requires_grad_(True)
            bt_ext = (beta / max(scale, 1.0)).detach().requires_grad_(True)
            fd_ext = f_d.clone().requires_grad_(True)
            out_ext = OneEuroFilter(n_loops=8, backend=backend, relaxation="adaptive")(
                s_ext, mask, timeline, fm_ext, bt_ext, fd_ext
            )
            assert torch.isfinite(out_ext).all()
            (out_ext / scale).sum().backward()
            for g in (s_ext.grad, fm_ext.grad, bt_ext.grad, fd_ext.grad):
                assert g is not None and torch.isfinite(g).all()


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
def test_oef_adaptive_relaxation_degenerate_and_constant_inputs(backend: str, device: str) -> None:
    # Plain-English purpose:
    #   Verify that degenerate cases where residuals vanish (`r == 0`) or sequences are
    #   trivial (`T=1`, constant signal, all-masked sequence, single valid frame) never
    #   cause `0/0` NaNs in the adaptive weight update or backward pass.
    # Tensors:
    #   - T=1 sequence: shape (2, 3, 1), dtype float32 on `device`.
    #   - Constant, all-masked, and single-valid-frame sequences: shape (2, 3, 24),
    #     dtype float32 on `device`, run with `n_loops=6, relaxation="adaptive"`.
    f_min = torch.full((3,), 0.5, dtype=torch.float32, device=device)
    beta = torch.full((3,), 1.0, dtype=torch.float32, device=device)
    f_d = torch.full((3,), 1.0, dtype=torch.float32, device=device)
    oef = OneEuroFilter(n_loops=6, backend=backend, relaxation="adaptive")

    # 1. T = 1
    s_t1 = torch.full((2, 3, 1), 3.5, dtype=torch.float32, device=device, requires_grad=True)
    m_t1 = torch.ones((2, 1), dtype=torch.bool, device=device)
    tl_t1 = torch.zeros((2, 1), dtype=torch.float32, device=device)
    out_t1 = oef(s_t1, m_t1, tl_t1, f_min, beta, f_d)
    torch.testing.assert_close(out_t1, s_t1, atol=1e-6, rtol=1e-6)
    out_t1.sum().backward()
    assert s_t1.grad is not None and torch.isfinite(s_t1.grad).all()

    # 2. Constant signal (zero velocity & zero fixed-point residual after loop 0)
    T = 24
    tl = torch.linspace(0.0, 1.0, T, dtype=torch.float32, device=device).unsqueeze(0).expand(2, T).contiguous()
    m_all = torch.ones((2, T), dtype=torch.bool, device=device)
    s_const = torch.full((2, 3, T), 2.25, dtype=torch.float32, device=device, requires_grad=True)
    fm_c = f_min.clone().requires_grad_(True)
    bt_c = beta.clone().requires_grad_(True)
    fd_c = f_d.clone().requires_grad_(True)
    out_const = oef(s_const, m_all, tl, fm_c, bt_c, fd_c)
    torch.testing.assert_close(out_const, s_const, atol=1e-5, rtol=1e-5)
    out_const.sum().backward()
    for g in (s_const.grad, fm_c.grad, bt_c.grad, fd_c.grad):
        assert g is not None and torch.isfinite(g).all()

    # 3. All-masked sequence
    s_masked = torch.full((2, 3, T), 9.0, dtype=torch.float32, device=device, requires_grad=True)
    m_none = torch.zeros((2, T), dtype=torch.bool, device=device)
    out_none = oef(s_masked, m_none, tl, f_min, beta, f_d)
    torch.testing.assert_close(out_none, torch.zeros_like(out_none), atol=1e-6, rtol=0.0)
    out_none.sum().backward()
    assert s_masked.grad is not None and torch.isfinite(s_masked.grad).all()

    # 4. Single valid frame
    s_one = torch.full((2, 3, T), -4.0, dtype=torch.float32, device=device, requires_grad=True)
    m_one = torch.zeros((2, T), dtype=torch.bool, device=device)
    m_one[:, 7] = True
    out_one = oef(s_one, m_one, tl, f_min, beta, f_d)
    torch.testing.assert_close(out_one[:, :, :7], torch.zeros_like(out_one[:, :, :7]), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(out_one[:, :, 7:], s_one[:, :, 7:8].expand(-1, -1, T - 7), atol=1e-5, rtol=1e-5)
    out_one.sum().backward()
    assert s_one.grad is not None and torch.isfinite(s_one.grad).all()


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
def test_oef_learnable_module_multi_step_training_stability(backend: str, device: str) -> None:
    # Plain-English purpose:
    #   Verify that `OneEuroFilterModule` remains numerically stable across 10 Adam
    #   optimizer steps even when initialized with a large speed-adaptation `beta`,
    #   with finite parameters/gradients throughout and decreasing training loss.
    # Tensors:
    #   - signal: shape (2, 3, 64), dtype float32 on `device`, 1.5 Hz sine + 0.4 * N(0, 1) (seed=1040).
    #   - target: shape (2, 3, 64), dtype float32 on `device`, clean 1.5 Hz sine wave.
    #   - module parameters: `beta` initialized to 2.0 via `mod.beta.data.fill_(2.0)`.
    T = 64
    gen = torch.Generator(device="cpu").manual_seed(1040)
    t_base = torch.linspace(0.0, 2.0, T, dtype=torch.float32)
    clean = torch.sin(2.0 * torch.pi * 1.5 * t_base).view(1, 1, T).expand(2, 3, T).to(device)
    signal = clean + 0.4 * torch.randn((2, 3, T), dtype=torch.float32, generator=gen).to(device)
    mask = torch.ones((2, T), dtype=torch.bool, device=device)
    timeline = t_base.unsqueeze(0).expand(2, T).contiguous().to(device)

    mod = OneEuroFilterModule(n_channels=3, n_loops=8, backend=backend, relaxation="adaptive").to(device)
    with torch.no_grad():
        mod.beta.fill_(2.0)
    opt = torch.optim.Adam(mod.parameters(), lr=5e-2)

    losses: list[float] = []
    for _ in range(10):
        opt.zero_grad()
        pred = mod(signal, mask, timeline)
        loss = torch.nn.functional.mse_loss(pred, clean)
        loss.backward()
        assert torch.isfinite(loss)
        for p in mod.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
        opt.step()
        for p in mod.parameters():
            assert torch.isfinite(p).all()
        losses.append(loss.item())

    assert losses[-1] < losses[0]
