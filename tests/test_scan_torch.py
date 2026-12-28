"""Tests for the pure-PyTorch reference scan kernel (`torchoef.backends.accelerated_scan.torch_kernel`)."""

from __future__ import annotations

import pytest
import torch

from torchoef.backends.accelerated_scan.torch_kernel import scan

from conftest import (
    CUDA_AVAILABLE,
    assert_scan_close,
    make_stable_scan_inputs,
    sequential_scan_backward_ref,
    sequential_scan_ref,
)


DEVICES = ["cpu", "cuda"] if CUDA_AVAILABLE else ["cpu"]


@pytest.mark.parametrize("device", DEVICES)
def test_ref_scan_hand_calculated_example(device: str) -> None:
    # Plain-English purpose:
    #   Verify that the PyTorch scan produces the exact numbers you would get by
    #   calculating a simple running total with a 50% carryover on paper:
    #   step 0 = 1.0, step 1 = 0.5*1.0 + 2.0 = 2.5, step 2 = 0.5*2.5 + 3.0 = 4.25,
    #   step 3 = 0.5*4.25 + 4.0 = 6.125.
    # Tensors:
    #   - gates: shape (1, 1, 4), dtype float32, filled with constant 0.5 via
    #     `torch.full((1, 1, 4), 0.5, dtype=torch.float32, device=device)`.
    #   - tokens: shape (1, 1, 4), dtype float32, literal sequence [[[1.0, 2.0, 3.0, 4.0]]]
    #     created via `torch.tensor([[[1.0, 2.0, 3.0, 4.0]]], dtype=torch.float32, device=device)`.
    #   - expected: shape (1, 1, 4), dtype float32, exact hand-computed values
    #     [[[1.0, 2.5, 4.25, 6.125]]].
    gates = torch.full((1, 1, 4), 0.5, dtype=torch.float32, device=device)
    tokens = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]], dtype=torch.float32, device=device)
    expected = torch.tensor([[[1.0, 2.5, 4.25, 6.125]]], dtype=torch.float32, device=device)

    actual = scan(gates, tokens)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("T", [1, 2, 7, 16, 33, 128, 257])
def test_ref_scan_forward_and_backward_various_lengths(device: str, T: int) -> None:
    # Plain-English purpose:
    #   Check that the PyTorch parallel scan computes the exact same forward results
    #   and training gradients as a slow one-step-at-a-time calculation, for both
    #   power-of-two lengths (2, 16, 128) and irregular lengths (1, 7, 33, 257) that
    #   require internal padding.
    # Tensors:
    #   - gates: shape (2, 3, T) with T in {1, 2, 7, 16, 33, 128, 257}, dtype float32,
    #     sampled uniformly in [0.5, 0.99] using a fixed CPU generator (seed=100 + T),
    #     moved to `device` with `requires_grad=True`.
    #   - tokens: shape (2, 3, T), dtype float32, sampled from standard normal N(0, 1)
    #     using the same fixed CPU generator (seed=100 + T), moved to `device` with
    #     `requires_grad=True`.
    #   - grad_output: shape (2, 3, T), dtype float32, sampled from standard normal N(0, 1)
    #     using a fixed CPU generator (seed=200 + T), moved to `device`.
    shape = (2, 3, T)
    gates, tokens = make_stable_scan_inputs(shape, dtype=torch.float32, device=device, seed=100 + T)
    gates.requires_grad_(True)
    tokens.requires_grad_(True)

    grad_gen = torch.Generator(device="cpu").manual_seed(200 + T)
    grad_output = torch.randn(shape, dtype=torch.float32, generator=grad_gen).to(device)

    actual = scan(gates, tokens)
    actual.backward(grad_output)

    expected_fwd = sequential_scan_ref(gates, tokens, reverse=False)
    expected_dg, expected_dt = sequential_scan_backward_ref(gates, tokens, grad_output)

    assert_scan_close(actual, expected_fwd, dtype=torch.float32, backward=False)
    assert_scan_close(gates.grad, expected_dg, dtype=torch.float32, backward=True)
    assert_scan_close(tokens.grad, expected_dt, dtype=torch.float32, backward=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("T", [1, 5, 16, 37])
def test_ref_scan_reverse_mode(device: str, T: int) -> None:
    # Plain-English purpose:
    #   Verify that running the PyTorch scan backwards in time (from the last frame
    #   back to the first frame) matches a step-by-step reverse calculation.
    # Tensors:
    #   - gates: shape (2, 4, T) with T in {1, 5, 16, 37}, dtype float32, sampled
    #     uniformly in [0.5, 0.99] with fixed CPU generator (seed=300 + T).
    #   - tokens: shape (2, 4, T), dtype float32, sampled from standard normal N(0, 1)
    #     with the same fixed CPU generator (seed=300 + T).
    shape = (2, 4, T)
    gates, tokens = make_stable_scan_inputs(shape, dtype=torch.float32, device=device, seed=300 + T)

    actual = scan(gates, tokens, reverse=True)
    expected = sequential_scan_ref(gates, tokens, reverse=True)

    assert_scan_close(actual, expected, dtype=torch.float32, backward=False)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0, 3, 16), (2, 0, 16), (2, 3, 0)])
def test_ref_scan_empty_tensors(device: str, shape: tuple[int, int, int]) -> None:
    # Plain-English purpose:
    #   Ensure that giving the PyTorch scan an empty batch, zero channels, or a
    #   zero-length recording does not crash and returns an empty tensor of the exact
    #   same shape (and supports backprop without errors).
    # Tensors:
    #   - gates: shape in {(0, 3, 16), (2, 0, 16), (2, 3, 0)}, dtype float32, created
    #     via `torch.empty(shape, dtype=torch.float32, device=device, requires_grad=True)`.
    #   - tokens: same shape and dtype as `gates`, created via
    #     `torch.empty(shape, dtype=torch.float32, device=device, requires_grad=True)`.
    #   - grad_output: same shape and dtype as `gates`, created via `torch.empty_like(actual)`.
    gates = torch.empty(shape, dtype=torch.float32, device=device, requires_grad=True)
    tokens = torch.empty(shape, dtype=torch.float32, device=device, requires_grad=True)

    actual = scan(gates, tokens)
    assert actual.shape == shape
    actual.backward(torch.empty_like(actual))
    assert gates.grad is not None and gates.grad.shape == shape
    assert tokens.grad is not None and tokens.grad.shape == shape


@pytest.mark.parametrize("device", DEVICES)
def test_ref_scan_non_contiguous_inputs(device: str) -> None:
    # Plain-English purpose:
    #   Make sure the PyTorch scan still gives the right answer when input data is
    #   stored in a transposed (non-standard) memory layout rather than packed
    #   sequentially along time.
    # Tensors:
    #   - gates_base: shape (2, 35, 4), dtype float32, uniform in [0.5, 0.99] (seed=401),
    #     transposed via `.transpose(1, 2)` to non-contiguous shape (2, 4, 35).
    #   - tokens_base: shape (2, 35, 4), dtype float32, standard normal N(0, 1) (seed=402),
    #     transposed via `.transpose(1, 2)` to non-contiguous shape (2, 4, 35).
    g1 = torch.Generator(device="cpu").manual_seed(401)
    g2 = torch.Generator(device="cpu").manual_seed(402)
    gates = torch.empty((2, 35, 4), dtype=torch.float32).uniform_(0.5, 0.99, generator=g1).to(device).transpose(1, 2)
    tokens = torch.randn((2, 35, 4), dtype=torch.float32, generator=g2).to(device).transpose(1, 2)
    assert not gates.is_contiguous() and not tokens.is_contiguous()

    actual = scan(gates, tokens)
    expected = sequential_scan_ref(gates.contiguous(), tokens.contiguous())
    assert_scan_close(actual, expected, dtype=torch.float32, backward=False)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.float16, torch.bfloat16])
def test_ref_scan_supported_dtypes(device: str, dtype: torch.dtype) -> None:
    # Plain-English purpose:
    #   Verify that the PyTorch scan works accurately across different numeric
    #   precisions—from high-precision 64-bit numbers down to compact 16-bit formats
    #   commonly used to save GPU memory.
    # Tensors:
    #   - gates: shape (2, 4, 48), dtype in {float64, float32, float16, bfloat16},
    #     sampled uniformly in [0.5, 0.95] using fixed CPU generator (seed=501) and cast
    #     to `dtype` on `device`.
    #   - tokens: shape (2, 4, 48), same dtype and device, sampled from standard normal
    #     N(0, 1) using fixed CPU generator (seed=501).
    shape = (2, 4, 48)
    gates, tokens = make_stable_scan_inputs(
        shape, dtype=dtype, device=device, seed=501, gate_low=0.5, gate_high=0.95
    )

    actual = scan(gates, tokens)
    expected = sequential_scan_ref(gates, tokens)

    assert actual.dtype == dtype
    assert_scan_close(actual, expected, dtype=dtype, backward=False)
