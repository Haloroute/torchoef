"""End-to-end tests for `OneEuroFilter` and `OneEuroFilterModule` across all backends."""

from __future__ import annotations

import inspect
import pytest
import torch

from torchoef import OneEuroFilter, OneEuroFilterModule
from torchoef.oef import _one_euro_filter_approx_fn, _one_euro_filter_exact_fn
from torchoef.utils import _load_loop_fn, _load_scan_fn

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

    oef = OneEuroFilter(n_loops=1, backend=backend, mode="approx")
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

    out_1 = OneEuroFilter(n_loops=1, backend=backend, mode="approx")(signal, mask, timeline, f_min, beta, f_d)
    out_8 = OneEuroFilter(n_loops=8, backend=backend, mode="approx")(signal, mask, timeline, f_min, beta, f_d)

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

    oef = OneEuroFilter(n_loops=8, backend=backend, mode="approx")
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

    oef = OneEuroFilter(eps=1e-4, n_loops=8, backend=backend, mode="approx")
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
    out_full = OneEuroFilter(n_loops=4, skip_grad=False, backend=backend, mode="approx")(
        s_full, mask, timeline, fm_full, b_full, fd_full
    )
    out_full.backward(grad_output)

    s_skip = signal.clone().requires_grad_(True)
    fm_skip = f_min.clone().requires_grad_(True)
    b_skip = beta.clone().requires_grad_(True)
    fd_skip = f_d.clone().requires_grad_(True)
    out_skip = OneEuroFilter(n_loops=4, skip_grad=True, backend=backend, mode="approx")(
        s_skip, mask, timeline, fm_skip, b_skip, fd_skip
    )
    out_skip.backward(grad_output)

    torch.testing.assert_close(out_skip, out_full, atol=1e-6, rtol=1e-6)
    for g in (s_skip.grad, fm_skip.grad, b_skip.grad, fd_skip.grad):
        assert g is not None and torch.isfinite(g).all()

    # Case B: n_loops = 1 -> gradients must match identically
    s_1a = signal.clone().requires_grad_(True)
    s_1b = signal.clone().requires_grad_(True)
    OneEuroFilter(n_loops=1, skip_grad=False, backend=backend, mode="approx")(s_1a, mask, timeline, f_min, beta, f_d).backward(
        grad_output
    )
    OneEuroFilter(n_loops=1, skip_grad=True, backend=backend, mode="approx")(s_1b, mask, timeline, f_min, beta, f_d).backward(
        grad_output
    )
    torch.testing.assert_close(s_1a.grad, s_1b.grad, atol=1e-6, rtol=1e-6)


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

    mod = OneEuroFilterModule(n_channels=4, n_loops=4, backend=backend, mode="approx").to(device)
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
        out = OneEuroFilter(n_loops=4, backend=b, mode="approx")(s, mask, timeline, fm, bt, fd)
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


def test_oef_invalid_constructor_arguments() -> None:
    # Plain-English purpose:
    #   Make sure `OneEuroFilter` and `OneEuroFilterModule` immediately reject invalid
    #   configuration settings (such as zero/negative `eps`, zero loops, zero channels,
    #   an unknown backend name, or an unknown mode) with a clear error message.
    # Tensors:
    #   - None (constructor-only validation test; no tensors are allocated).
    with pytest.raises(AssertionError):
        OneEuroFilter(eps=0.0)
    with pytest.raises(AssertionError):
        OneEuroFilter(n_loops=0)
    with pytest.raises(AssertionError):
        OneEuroFilter(backend="unknown")  # type: ignore[arg-type]
    with pytest.raises(AssertionError):
        OneEuroFilter(mode="unknown")  # type: ignore[arg-type]

    with pytest.raises(AssertionError):
        OneEuroFilterModule(n_channels=0)
    with pytest.raises(AssertionError):
        OneEuroFilterModule(n_channels=3, eps=-1e-6)
    with pytest.raises(AssertionError):
        OneEuroFilterModule(n_channels=3, n_loops=0)
    with pytest.raises(AssertionError):
        OneEuroFilterModule(n_channels=3, backend="unknown")  # type: ignore[arg-type]
    with pytest.raises(AssertionError):
        OneEuroFilterModule(n_channels=3, mode="unknown")  # type: ignore[arg-type]


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
def test_oef_per_channel_mask_matches_true_sequential_filter(backend: str, device: str) -> None:
    # Plain-English purpose:
    #   When different channels have independent dropout patterns (e.g., individual
    #   skeleton joints or sensor axes losing tracking at different frames), a 3D
    #   `(N, C, T)` mask must filter each channel strictly according to its own valid
    #   frames without leaking masked values or timestamps across channels.
    # Tensors:
    #   - signal: shape (2, 4, 28), dtype float32 on `device`, 1.5 Hz sine wave + 0.2 * N(0, 1)
    #     jitter (seed=1011), with masked entries poisoned with `999.0`.
    #   - mask: shape (2, 4, 28), dtype bool on `device`, heterogeneous per-channel patterns:
    #     (0, 0) has leading/interior/trailing gaps [4..11] & [17..23],
    #     (0, 1) has a single valid frame at index 12,
    #     (0, 2) is all False, (0, 3) is all True,
    #     (1, 0) has an interior gap [8..13], (1, 1) has valid [7..19],
    #     (1, 2) has sparse valid frames [2, 9, 10, 21], (1, 3) is all False.
    #   - timeline: shape (2, 28), dtype float32 on `device`, `torch.linspace(0.0, 2.0, 28)`
    #     expanded to (2, 28).
    #   - f_min, beta, f_d: shape (4,), dtype float32 on `device`, `beta` set to 0.1,
    #     `f_min` in [0.5, 2.0], `f_d` in [0.8, 2.5] (seed=1011).
    signal, _, timeline, f_min, _, f_d = _make_oef_inputs(2, 4, 28, device=device, seed=1011)
    beta = torch.full((4,), 0.1, dtype=torch.float32, device=device)

    mask = torch.zeros((2, 4, 28), dtype=torch.bool, device=device)
    mask[0, 0, 4:12] = True
    mask[0, 0, 17:24] = True
    mask[0, 1, 12] = True
    # mask[0, 2, :] stays all False
    mask[0, 3, :] = True

    mask[1, 0, :] = True
    mask[1, 0, 8:14] = False
    mask[1, 1, 7:20] = True
    mask[1, 2, [2, 9, 10, 21]] = True
    # mask[1, 3, :] stays all False

    # Poison masked entries to verify they never leak into valid outputs
    signal = torch.where(mask, signal, torch.full_like(signal, 999.0))

    oef = OneEuroFilter(n_loops=8, backend=backend, mode="approx")
    actual = oef(signal, mask, timeline, f_min, beta, f_d)
    expected = sequential_true_oef_ref(signal, mask, timeline, f_min, beta, f_d, eps=oef.eps)

    assert torch.isfinite(actual).all()
    # All-masked channels must remain identically zero
    torch.testing.assert_close(actual[0, 2], torch.zeros_like(actual[0, 2]), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(actual[1, 3], torch.zeros_like(actual[1, 3]), atol=1e-6, rtol=0.0)
    # Leading masked frames before first valid frame must remain zero
    torch.testing.assert_close(actual[0, 0, :4], torch.zeros_like(actual[0, 0, :4]), atol=1e-6, rtol=0.0)
    # Single valid frame must hold its value forward across trailing masks
    torch.testing.assert_close(
        actual[0, 1, 12:],
        signal[0, 1, 12:13].expand(16),
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        actual.detach().to(device="cpu", dtype=torch.float64),
        expected,
        atol=1e-3,
        rtol=1e-3,
    )

    # Expanding a shared 2D mask to 3D (N, C, T) must match the 2D mask path exactly
    mask_2d = mask[:, 0, :].contiguous()
    out_2d = oef(signal, mask_2d, timeline, f_min, beta, f_d)
    out_3d_shared = oef(signal, mask_2d.unsqueeze(1).expand_as(signal), timeline, f_min, beta, f_d)
    torch.testing.assert_close(out_3d_shared, out_2d, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
def test_oef_per_channel_mask_learnable_module_training_step(backend: str, device: str) -> None:
    # Plain-English purpose:
    #   Verify that `OneEuroFilterModule` trains cleanly with a per-channel 3D `(N, C, T)`
    #   mask: all learnable parameters (`f_min`, `beta`, `f_d`) and the input signal receive
    #   finite, non-zero gradients and update after an optimizer step.
    # Tensors:
    #   - signal: shape (2, 4, 64), dtype float32 on `device`, 1.5 Hz sine wave + 0.2 * N(0, 1)
    #     noise (seed=1012), with `requires_grad=True`.
    #   - mask: shape (2, 4, 64), dtype bool on `device`, with distinct masked intervals per
    #     channel.
    #   - timeline: shape (2, 64), dtype float32 on `device`, `torch.linspace(0.0, 2.0, 64)`
    #     expanded to (2, 64).
    #   - target: shape (2, 4, 64), dtype float32 on `device`, clean 1.5 Hz sine wave.
    signal, _, timeline, _, _, _ = _make_oef_inputs(2, 4, 64, device=device, seed=1012)
    mask = torch.ones((2, 4, 64), dtype=torch.bool, device=device)
    mask[:, 0, :6] = False
    mask[:, 1, 15:25] = False
    mask[:, 2, 45:] = False
    mask[1, 3, 20:30] = False

    signal.requires_grad_(True)
    target = torch.sin(2.0 * torch.pi * 1.5 * timeline).unsqueeze(1).expand_as(signal)

    mod = OneEuroFilterModule(n_channels=4, n_loops=4, backend=backend, mode="approx").to(device)
    opt = torch.optim.Adam(mod.parameters(), lr=1e-2)

    before = [p.detach().clone() for p in mod.parameters()]
    pred = mod(signal, mask, timeline)
    loss = torch.nn.functional.mse_loss(pred[mask], target[mask])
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
def test_oef_per_channel_mask_cross_backend_parity_forward_and_backward() -> None:
    # Plain-English purpose:
    #   Check that all available GPU backends (`torch`, `triton`, and `cuda`) compute
    #   virtually identical forward outputs and backward gradients when given a
    #   heterogeneous per-channel 3D `(N, C, T)` mask.
    # Tensors:
    #   - signal: shape (2, 4, 150), dtype float32 on CUDA, 1.5 Hz sine wave + 0.2 * N(0, 1)
    #     noise (seed=1013), cloned with `requires_grad=True` per backend.
    #   - mask: shape (2, 4, 150), dtype bool on CUDA, per-channel gaps and an all-masked
    #     channel (batch 1, channel 3).
    #   - timeline: shape (2, 150), dtype float32 on CUDA, `torch.linspace(0.0, 2.0, 150)`
    #     expanded to (2, 150).
    #   - f_min, beta, f_d: shape (4,), dtype float32 on CUDA (seed=1013), cloned with
    #     `requires_grad=True` per backend.
    #   - grad_output: shape (2, 4, 150), dtype float32 on CUDA, standard normal N(0, 1)
    #     (seed=1014).
    backends = ["torch"]
    if TRITON_AVAILABLE:
        backends.append("triton")
    if CUDA_EXT_AVAILABLE:
        backends.append("cuda")
    if len(backends) < 2:
        pytest.skip("Need at least two CUDA-capable backends to test parity")

    signal, _, timeline, f_min, beta, f_d = _make_oef_inputs(2, 4, 150, device="cuda", seed=1013)
    mask = torch.ones((2, 4, 150), dtype=torch.bool, device="cuda")
    mask[:, 0, :10] = False
    mask[:, 1, 40:55] = False
    mask[:, 2, 120:] = False
    mask[0, 3, 70:80] = False
    mask[1, 3, :] = False

    grad_output = torch.randn((2, 4, 150), dtype=torch.float32, generator=torch.Generator().manual_seed(1014)).to("cuda")

    results: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for b in backends:
        s = signal.clone().requires_grad_(True)
        fm = f_min.clone().requires_grad_(True)
        bt = beta.clone().requires_grad_(True)
        fd = f_d.clone().requires_grad_(True)
        out = OneEuroFilter(n_loops=4, backend=b, mode="approx")(s, mask, timeline, fm, bt, fd)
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


@pytest.mark.parametrize("mode", ["exact", "approx"])
def test_oef_invalid_mask_shapes(mode: str) -> None:
    # Plain-English purpose:
    #   Ensure `OneEuroFilter` and `OneEuroFilterModule` reject any mask whose shape is
    #   neither `(N, T)` nor `(N, C, T)` (including broadcast-style `(N, 1, T)` when `C > 1`,
    #   mismatched batch/channel/time sizes, and 1D/4D masks) in both modes.
    # Tensors:
    #   - signal: shape (2, 3, 16), dtype float32 on CPU (seed=1015).
    #   - timeline: shape (2, 16), dtype float32 on CPU.
    #   - f_min, beta, f_d: shape (3,), dtype float32 on CPU.
    #   - invalid_masks: boolean tensors with shapes (2, 1, 16), (2, 4, 16), (3, 16),
    #     (2, 15), (16,), and (2, 3, 1, 16).
    signal, _, timeline, f_min, beta, f_d = _make_oef_inputs(2, 3, 16, device="cpu", seed=1015)
    oef = OneEuroFilter(n_loops=2, backend="torch", mode=mode)
    mod = OneEuroFilterModule(n_channels=3, n_loops=2, backend="torch", mode=mode)

    invalid_shapes = [
        (2, 1, 16),
        (2, 4, 16),
        (3, 16),
        (2, 15),
        (16,),
        (2, 3, 1, 16),
    ]
    for shape in invalid_shapes:
        bad_mask = torch.ones(shape, dtype=torch.bool)
        with pytest.raises(AssertionError, match="mask shape"):
            oef(signal, bad_mask, timeline, f_min, beta, f_d)
        with pytest.raises(AssertionError, match="mask shape"):
            mod(signal, bad_mask, timeline)


def test_oef_api_signature_defaults_and_preloaded_fn() -> None:
    # Plain-English purpose:
    #   Verify the public constructor signatures (`mode` immediately after `backend`,
    #   defaulting to `"exact"`), preloaded `_kernel_fn` / `oef_fn` wiring across all
    #   available backends (`torch`, `triton`, `cuda`) in both `"exact"` and `"approx"`
    #   modes, and `_load_scan_fn` / `_load_loop_fn` loader behavior and error handling.
    # Tensors:
    #   - None (API signature and backend loader inspection test).
    for cls in (OneEuroFilter, OneEuroFilterModule):
        params = list(inspect.signature(cls.__init__).parameters.keys())
        backend_idx = params.index("backend")
        assert params[backend_idx + 1] == "mode"
        assert inspect.signature(cls.__init__).parameters["mode"].default == "exact"

    assert callable(_load_scan_fn)
    assert callable(_load_loop_fn)
    assert callable(_one_euro_filter_exact_fn)
    assert callable(_one_euro_filter_approx_fn)

    available_backends = ["torch"]
    if TRITON_AVAILABLE:
        available_backends.append("triton")
    if CUDA_EXT_AVAILABLE:
        available_backends.append("cuda")

    for backend in available_backends:
        expected_loop_fn = _load_loop_fn(backend)
        expected_scan_fn = _load_scan_fn(backend)
        assert callable(expected_loop_fn)
        assert callable(expected_scan_fn)

        oef_exact = OneEuroFilter(backend=backend)
        assert oef_exact.mode == "exact"
        assert oef_exact._kernel_fn is expected_loop_fn
        assert callable(oef_exact.oef_fn)

        mod_exact = OneEuroFilterModule(n_channels=3, backend=backend)
        assert mod_exact.mode == "exact"
        assert mod_exact._kernel_fn is expected_loop_fn
        assert callable(mod_exact.oef_fn)

        oef_approx = OneEuroFilter(backend=backend, mode="approx")
        assert oef_approx.mode == "approx"
        assert oef_approx._kernel_fn is expected_scan_fn
        assert callable(oef_approx.oef_fn)

        mod_approx = OneEuroFilterModule(n_channels=3, backend=backend, mode="approx")
        assert mod_approx.mode == "approx"
        assert mod_approx._kernel_fn is expected_scan_fn
        assert callable(mod_approx.oef_fn)

    with pytest.raises(ValueError):
        _load_scan_fn("unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _load_loop_fn("unknown")  # type: ignore[arg-type]


def test_oef_exact_fn_direct_positional_call() -> None:
    # Plain-English purpose:
    #   Confirm `_one_euro_filter_exact_fn` accepts its 6 tensor arguments positionally
    #   with keyword-only `loop_fn` (matching `_one_euro_filter_approx_fn`'s `scan_fn`
    #   convention) and matches the float64 textbook filter to 1e-12.
    # Tensors:
    #   - signal, mask, timeline, f_min, beta, f_d: shape (2, 3, 48), dtype float64 on CPU
    #     (seed=2001).
    signal, mask, timeline, f_min, beta, f_d = _make_oef_inputs(
        2, 3, 48, device="cpu", dtype=torch.float64, seed=2001
    )
    actual = _one_euro_filter_exact_fn(
        signal, mask, timeline, f_min, beta, f_d, loop_fn=_load_loop_fn("torch")
    )
    expected = sequential_true_oef_ref(signal, mask, timeline, f_min, beta, f_d, eps=1e-6)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
@pytest.mark.parametrize(
    "dtype,atol,rtol",
    [
        pytest.param(torch.float32, 1e-5, 1e-5, id="float32"),
        pytest.param(torch.float64, 1e-12, 1e-12, id="float64"),
    ],
)
def test_oef_exact_matches_true_sequential_filter(
    backend: str, device: str, dtype: torch.dtype, atol: float, rtol: float
) -> None:
    # Plain-English purpose:
    #   Verify that default `mode="exact"` matches the frame-by-frame textbook One-Euro
    #   filter across every backend (`torch`, `triton`, `cuda`) in both `float32` and
    #   `float64`, independent of `n_loops`.
    # Tensors:
    #   - signal, mask, timeline, f_min, beta, f_d: shape (2, 3, 96), dtype in
    #     {float32, float64} on `device` (seed=2002).
    signal, mask, timeline, f_min, beta, f_d = _make_oef_inputs(
        2, 3, 96, device=device, dtype=dtype, seed=2002
    )
    oef = OneEuroFilter(n_loops=1, backend=backend)  # default mode="exact" ignores n_loops
    actual = oef(signal, mask, timeline, f_min, beta, f_d)
    expected = sequential_true_oef_ref(signal, mask, timeline, f_min, beta, f_d, eps=oef.eps)

    torch.testing.assert_close(
        actual.detach().to(device="cpu", dtype=torch.float64),
        expected,
        atol=atol,
        rtol=rtol,
    )


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
def test_oef_exact_masks_irregular_timestamps_and_edge_lengths(backend: str, device: str) -> None:
    # Plain-English purpose:
    #   Verify exact mode across all backends on tricky real-world edge cases: 2D and 3D
    #   masks with leading/interior/trailing gaps, single valid frame, all-masked rows,
    #   poisoned masked values (`999.0`), 2D-vs-3D mask equivalence, irregular/duplicate
    #   timestamps (`delta_t == 0`), and boundary sequence lengths `T in {0, 1}`.
    # Tensors:
    #   - 2D mask case: shape (4, 2, 24), float32 on `device` (seed=2003).
    #   - 3D mask case: shape (2, 4, 28), float32 on `device` (seed=2004).
    #   - Irregular/duplicate timestamps case: shape (2, 3, 40), float32 (seeds=2005, 2006).
    #   - Boundary length cases: shapes (2, 3, 0) and (2, 3, 1), float32 (seed=2007).
    # 2D mask with leading/interior/trailing gaps, single valid frame, all-masked, all-valid
    signal, _, timeline, f_min, _, f_d = _make_oef_inputs(4, 2, 24, device=device, seed=2003)
    beta = torch.full((2,), 0.1, dtype=torch.float32, device=device)

    mask_2d = torch.zeros((4, 24), dtype=torch.bool, device=device)
    mask_2d[0, 3:10] = True
    mask_2d[0, 14:20] = True
    mask_2d[1, 10] = True
    mask_2d[3, :] = True
    poisoned_2d = torch.where(mask_2d.unsqueeze(1), signal, torch.full_like(signal, 999.0))

    oef = OneEuroFilter(backend=backend)
    actual_2d = oef(poisoned_2d, mask_2d, timeline, f_min, beta, f_d)
    expected_2d = sequential_true_oef_ref(poisoned_2d, mask_2d, timeline, f_min, beta, f_d, eps=oef.eps)

    assert torch.isfinite(actual_2d).all()
    torch.testing.assert_close(actual_2d[2], torch.zeros_like(actual_2d[2]), atol=0.0, rtol=0.0)
    torch.testing.assert_close(actual_2d[0, :, :3], torch.zeros_like(actual_2d[0, :, :3]), atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        actual_2d[1, :, 10:],
        poisoned_2d[1, :, 10:11].expand(-1, 14),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        actual_2d.detach().to(device="cpu", dtype=torch.float64),
        expected_2d,
        atol=1e-5,
        rtol=1e-5,
    )

    # 3D per-channel mask with heterogeneous patterns and 2D-vs-3D equivalence
    signal_3d, _, timeline_3d, f_min_3d, _, f_d_3d = _make_oef_inputs(2, 4, 28, device=device, seed=2004)
    beta_3d = torch.full((4,), 0.1, dtype=torch.float32, device=device)
    mask_3d = torch.zeros((2, 4, 28), dtype=torch.bool, device=device)
    mask_3d[0, 0, 4:12] = True
    mask_3d[0, 0, 17:24] = True
    mask_3d[0, 1, 12] = True
    mask_3d[0, 3, :] = True
    mask_3d[1, 0, :] = True
    mask_3d[1, 0, 8:14] = False
    mask_3d[1, 1, 7:20] = True
    mask_3d[1, 2, [2, 9, 10, 21]] = True
    poisoned_3d = torch.where(mask_3d, signal_3d, torch.full_like(signal_3d, 999.0))

    actual_3d = oef(poisoned_3d, mask_3d, timeline_3d, f_min_3d, beta_3d, f_d_3d)
    expected_3d = sequential_true_oef_ref(poisoned_3d, mask_3d, timeline_3d, f_min_3d, beta_3d, f_d_3d, eps=oef.eps)
    torch.testing.assert_close(
        actual_3d.detach().to(device="cpu", dtype=torch.float64),
        expected_3d,
        atol=1e-5,
        rtol=1e-5,
    )

    shared_2d = mask_3d[:, 0, :].contiguous()
    out_2d = oef(poisoned_3d, shared_2d, timeline_3d, f_min_3d, beta_3d, f_d_3d)
    out_3d_shared = oef(poisoned_3d, shared_2d.unsqueeze(1).expand_as(poisoned_3d), timeline_3d, f_min_3d, beta_3d, f_d_3d)
    torch.testing.assert_close(out_3d_shared, out_2d, atol=1e-6, rtol=1e-6)

    # Irregular and duplicate timestamps
    s_irr, m_irr, _, fm_irr, b_irr, fd_irr = _make_oef_inputs(2, 3, 40, device=device, seed=2005)
    dt_steps = torch.empty((2, 40), dtype=torch.float32).uniform_(
        0.005, 0.08, generator=torch.Generator(device="cpu").manual_seed(2006)
    )
    dt_steps[:, 12] = 0.0
    dt_steps[:, 27] = 0.0
    t_irr = torch.cumsum(dt_steps, dim=-1).to(device)
    oef_irr = OneEuroFilter(eps=1e-4, backend=backend)
    actual_irr = oef_irr(s_irr, m_irr, t_irr, fm_irr, b_irr, fd_irr)
    expected_irr = sequential_true_oef_ref(s_irr, m_irr, t_irr, fm_irr, b_irr, fd_irr, eps=1e-4)
    torch.testing.assert_close(
        actual_irr.detach().to(device="cpu", dtype=torch.float64),
        expected_irr,
        atol=1e-5,
        rtol=1e-5,
    )

    # Edge cases: T == 0 and T == 1
    for length in (0, 1):
        s_e, m_e, t_e, fm_e, b_e, fd_e = _make_oef_inputs(2, 3, max(length, 1), device=device, seed=2007)
        s_e = s_e[:, :, :length]
        m_e = m_e[:, :length]
        t_e = t_e[:, :length]
        actual_e = oef(s_e, m_e, t_e, fm_e, b_e, fd_e)
        expected_e = sequential_true_oef_ref(s_e, m_e, t_e, fm_e, b_e, fd_e, eps=oef.eps)
        assert actual_e.shape == (2, 3, length)
        torch.testing.assert_close(
            actual_e.detach().to(device="cpu", dtype=torch.float64),
            expected_e,
            atol=1e-6,
            rtol=1e-6,
        )


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
@pytest.mark.parametrize("mask_ndim", [2, 3])
def test_oef_exact_gradcheck(backend: str, device: str, mask_ndim: int) -> None:
    # Plain-English purpose:
    #   Run PyTorch finite-difference `gradcheck` in float64 on `_one_euro_filter_exact_fn`
    #   across all backends (`torch`, `triton`, `cuda`) with both 2D and 3D masks containing
    #   leading/interior/trailing gaps and an all-masked channel.
    # Tensors:
    #   - signal, timeline, f_min, beta, f_d: shape (2, 2, 10), dtype float64 on `device`
    #     (seed=2008 + mask_ndim), with `requires_grad=True` on signal and filter params.
    signal, _, timeline, f_min, beta, f_d = _make_oef_inputs(
        2, 2, 10, device=device, dtype=torch.float64, seed=2008 + mask_ndim
    )
    if mask_ndim == 2:
        mask = torch.ones((2, 10), dtype=torch.bool, device=device)
        mask[0, :2] = False
        mask[0, 5:7] = False
        mask[1, 8:] = False
    else:
        mask = torch.ones((2, 2, 10), dtype=torch.bool, device=device)
        mask[0, 0, :2] = False
        mask[0, 1, 4:6] = False
        mask[1, 0, 7:] = False
        mask[1, 1, :] = False

    signal.requires_grad_(True)
    f_min.requires_grad_(True)
    beta.requires_grad_(True)
    f_d.requires_grad_(True)

    loop_fn = _load_loop_fn(backend)
    torch.autograd.gradcheck(
        lambda s, fm, bt, fd: _one_euro_filter_exact_fn(
            s, mask, timeline, fm, bt, fd, eps=1e-6, loop_fn=loop_fn
        ),
        (signal, f_min, beta, f_d),
    )


@pytest.mark.parametrize("backend,device", ALL_BACKEND_PARAMS)
@pytest.mark.parametrize("mask_ndim", [2, 3])
def test_oef_exact_learnable_module_training_and_all_masked_grad(
    backend: str, device: str, mask_ndim: int
) -> None:
    # Plain-English purpose:
    #   Verify that `OneEuroFilterModule` in default `mode="exact"` trains cleanly across
    #   all backends for both 2D and 3D masks (finite non-zero gradients and parameter
    #   updates) and produces exact finite zero gradients when every frame is masked out.
    # Tensors:
    #   - signal, timeline: shape (2, 4, 48), float32 on `device` (seed=2010 + mask_ndim).
    #   - mask: shape (2, 48) or (2, 4, 48), bool on `device`.
    signal, mask_2d, timeline, _, _, _ = _make_oef_inputs(2, 4, 48, device=device, seed=2010 + mask_ndim)
    if mask_ndim == 2:
        mask = mask_2d
    else:
        mask = torch.ones((2, 4, 48), dtype=torch.bool, device=device)
        mask[:, 0, :5] = False
        mask[:, 1, 15:22] = False
        mask[:, 2, 38:] = False

    signal.requires_grad_(True)
    target = torch.sin(2.0 * torch.pi * 1.5 * timeline).unsqueeze(1).expand_as(signal)

    mod = OneEuroFilterModule(n_channels=4, backend=backend).to(device)  # default mode="exact"
    opt = torch.optim.Adam(mod.parameters(), lr=1e-2)

    before = [p.detach().clone() for p in mod.parameters()]
    pred = mod(signal, mask, timeline)
    loss_mask = mask.unsqueeze(1).expand_as(signal) if mask_ndim == 2 else mask
    loss = torch.nn.functional.mse_loss(pred[loss_mask], target[loss_mask])
    loss.backward()

    assert signal.grad is not None and torch.isfinite(signal.grad).all()
    for name, p in mod.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"

    opt.step()
    for prev, curr in zip(before, mod.parameters()):
        assert not torch.equal(prev, curr.detach())

    # All-masked backward pass must produce finite zero gradients
    s_empty = signal.detach().clone().requires_grad_(True)
    m_empty = torch.zeros_like(mask, dtype=torch.bool)
    mod.zero_grad()
    out_empty = mod(s_empty, m_empty, timeline)
    out_empty.sum().backward()
    torch.testing.assert_close(s_empty.grad, torch.zeros_like(s_empty.grad), atol=0.0, rtol=0.0)
    for name, p in mod.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        torch.testing.assert_close(p.grad, torch.zeros_like(p.grad), atol=0.0, rtol=0.0)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU required for cross-backend parity")
def test_oef_exact_cross_backend_parity_forward_and_backward() -> None:
    # Plain-English purpose:
    #   Check that all available GPU backends (`torch`, `triton`, and `cuda`) compute
    #   virtually identical forward outputs and training gradients in `mode="exact"` for
    #   a 2D `(N, T)` mask with leading, interior, and trailing gaps.
    # Tensors:
    #   - signal, mask, timeline, f_min, beta, f_d: shape (2, 4, 150), float32 on CUDA
    #     (seed=2020); grad_output: shape (2, 4, 150), standard normal N(0, 1) (seed=2021).
    backends = ["torch"]
    if TRITON_AVAILABLE:
        backends.append("triton")
    if CUDA_EXT_AVAILABLE:
        backends.append("cuda")
    if len(backends) < 2:
        pytest.skip("Need at least two CUDA-capable backends to test parity")

    signal, mask, timeline, f_min, beta, f_d = _make_oef_inputs(2, 4, 150, device="cuda", seed=2020)
    mask[:, :5] = False
    mask[:, 40:46] = False
    mask[:, 140:] = False
    grad_output = torch.randn(
        (2, 4, 150), dtype=torch.float32, generator=torch.Generator().manual_seed(2021)
    ).to("cuda")

    results: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for b in backends:
        s = signal.clone().requires_grad_(True)
        fm = f_min.clone().requires_grad_(True)
        bt = beta.clone().requires_grad_(True)
        fd = f_d.clone().requires_grad_(True)
        out = OneEuroFilter(backend=b, mode="exact")(s, mask, timeline, fm, bt, fd)
        out.backward(grad_output)
        results[b] = (out.detach(), s.grad.detach(), fm.grad.detach(), bt.grad.detach(), fd.grad.detach())

    ref_out, ref_ds, ref_dfm, ref_dbt, ref_dfd = results["torch"]
    for b in backends[1:]:
        out, ds, dfm, dbt, dfd = results[b]
        torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ds, ref_ds, atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(dfm, ref_dfm, atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(dbt, ref_dbt, atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(dfd, ref_dfd, atol=5e-4, rtol=5e-4)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU required for cross-backend parity")
def test_oef_exact_per_channel_mask_cross_backend_parity_forward_and_backward() -> None:
    # Plain-English purpose:
    #   Check that all available GPU backends (`torch`, `triton`, and `cuda`) compute
    #   virtually identical forward outputs and training gradients in `mode="exact"` for
    #   a heterogeneous 3D `(N, C, T)` per-channel mask (including an all-masked channel).
    # Tensors:
    #   - signal, timeline, f_min, beta, f_d: shape (2, 4, 150), float32 on CUDA (seed=2022).
    #   - mask: shape (2, 4, 150), bool on CUDA; grad_output: N(0, 1) (seed=2023).
    backends = ["torch"]
    if TRITON_AVAILABLE:
        backends.append("triton")
    if CUDA_EXT_AVAILABLE:
        backends.append("cuda")
    if len(backends) < 2:
        pytest.skip("Need at least two CUDA-capable backends to test parity")

    signal, _, timeline, f_min, beta, f_d = _make_oef_inputs(2, 4, 150, device="cuda", seed=2022)
    mask = torch.ones((2, 4, 150), dtype=torch.bool, device="cuda")
    mask[:, 0, :10] = False
    mask[:, 1, 40:55] = False
    mask[:, 2, 120:] = False
    mask[0, 3, 70:80] = False
    mask[1, 3, :] = False

    grad_output = torch.randn(
        (2, 4, 150), dtype=torch.float32, generator=torch.Generator().manual_seed(2023)
    ).to("cuda")

    results: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for b in backends:
        s = signal.clone().requires_grad_(True)
        fm = f_min.clone().requires_grad_(True)
        bt = beta.clone().requires_grad_(True)
        fd = f_d.clone().requires_grad_(True)
        out = OneEuroFilter(backend=b, mode="exact")(s, mask, timeline, fm, bt, fd)
        out.backward(grad_output)
        results[b] = (out.detach(), s.grad.detach(), fm.grad.detach(), bt.grad.detach(), fd.grad.detach())

    ref_out, ref_ds, ref_dfm, ref_dbt, ref_dfd = results["torch"]
    for b in backends[1:]:
        out, ds, dfm, dbt, dfd = results[b]
        torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ds, ref_ds, atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(dfm, ref_dfm, atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(dbt, ref_dbt, atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(dfd, ref_dfd, atol=5e-4, rtol=5e-4)
