"""Tests for all custom CUDA C++ warp-scan kernels (`torchoef.backends.accelerated_scan.cuda_kernel`)."""

from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from conftest import (
    assert_scan_close,
    make_stable_scan_inputs,
    requires_cuda_ext,
    sequential_scan_backward_ref,
    sequential_scan_ref,
)


pytestmark = [pytest.mark.cuda, requires_cuda_ext]


def _run_cuda_fwd_bwd_check(
    shape: tuple[int, int, int],
    *,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
    gate_low: float = 0.5,
    gate_high: float = 0.99,
) -> None:
    from torchoef.backends.accelerated_scan.cuda_kernel import scan

    gates, tokens = make_stable_scan_inputs(
        shape, dtype=dtype, device="cuda", seed=seed, gate_low=gate_low, gate_high=gate_high
    )
    gates.requires_grad_(True)
    tokens.requires_grad_(True)

    grad_gen = torch.Generator(device="cpu").manual_seed(seed + 2000)
    grad_output = torch.randn(shape, dtype=torch.float32, generator=grad_gen).to(device="cuda", dtype=dtype)

    actual = scan(gates, tokens)
    actual.backward(grad_output)

    expected_fwd = sequential_scan_ref(gates, tokens)
    expected_dg, expected_dt = sequential_scan_backward_ref(gates, tokens, grad_output)

    assert actual.dtype == dtype
    assert_scan_close(actual, expected_fwd, dtype=dtype, backward=False)
    assert_scan_close(gates.grad, expected_dg, dtype=dtype, backward=True)
    assert_scan_close(tokens.grad, expected_dt, dtype=dtype, backward=True)


@pytest.mark.parametrize("shape", [(0, 4, 32), (2, 0, 32), (2, 4, 0), (2, 4, 1)])
def test_cuda_scan_empty_and_single_step(shape: tuple[int, int, int]) -> None:
    # Plain-English purpose:
    #   Verify that the custom CUDA C++ kernel safely handles empty inputs (zero batch,
    #   zero channels, or zero frames) and single-frame sequences without crashing and
    #   returns mathematically exact forward outputs and gradients.
    # Tensors:
    #   - gates: shape in {(0, 4, 32), (2, 0, 32), (2, 4, 0), (2, 4, 1)}, dtype float32
    #     on CUDA, sampled uniformly in [0.5, 0.99] (seed=210) with `requires_grad=True`.
    #   - tokens: same shape, dtype float32 on CUDA, sampled from standard normal N(0, 1)
    #     (seed=210) with `requires_grad=True`.
    #   - grad_output: same shape, dtype float32 on CUDA, sampled from standard normal
    #     N(0, 1) (seed=2210).
    _run_cuda_fwd_bwd_check(shape, dtype=torch.float32, seed=210)


@pytest.mark.parametrize(
    "T",
    [
        5,    # <= 4*vec (16), non-vector-aligned (exactVec=False)
        16,   # <= 4*vec (16), vector-aligned (exactVec=True)
        25,   # <= 8*vec (32), exactVec=False
        32,   # <= 8*vec (32), exactVec=True
        50,   # <= 16*vec (64), exactVec=False
        64,   # <= 16*vec (64), exactVec=True
        100,  # <= 32*vec (128), exactVec=True (multiple of 4)
        113,  # <= 32*vec (128), exactVec=False
        200,  # <= 64*vec (256), exactVec=True
        251,  # <= 64*vec (256), exactVec=False
    ],
)
def test_cuda_scan_short_multi_seq_tiers(T: int) -> None:
    # Plain-English purpose:
    #   Test all 5 "short sequence" CUDA C++ kernel variants (which bundle several short
    #   recordings of up to 256 frames into a single GPU block for speed), checking both
    #   cleanly divisible lengths and odd lengths against exact step-by-step math.
    # Tensors:
    #   - gates: shape (3, 7, T) with T in {5, 16, 25, 32, 50, 64, 100, 113, 200, 251},
    #     dtype float32 on CUDA, sampled uniformly in [0.5, 0.99] (seed=220 + T) with
    #     `requires_grad=True`.
    #   - tokens: shape (3, 7, T), dtype float32 on CUDA, sampled from standard normal
    #     N(0, 1) (seed=220 + T) with `requires_grad=True`.
    #   - grad_output: shape (3, 7, T), dtype float32 on CUDA, sampled from standard
    #     normal N(0, 1) (seed=2220 + T).
    _run_cuda_fwd_bwd_check((3, 7, T), dtype=torch.float32, seed=220 + T)


@pytest.mark.parametrize(
    "shape",
    [
        (2, 4, 400),   # <= 128*vec (512), 4 warps, exactVec=True
        (2, 4, 509),   # <= 128*vec (512), 4 warps, exactVec=False
        (2, 4, 777),   # <= 256*vec (1024), 8 warps, exactVec=False
        (2, 4, 1024),  # <= 256*vec (1024), 8 warps, exactVec=True
        (2, 4, 1503),  # <= 512*vec (2048), 16 warps, exactVec=False
        (2, 4, 2048),  # <= 512*vec (2048), 16 warps, exactVec=True
        (1, 4, 3003),  # <= 1024*vec (4096) & num_seqs < fullWaveBlocks, 16 warps (2*vec steps), exactVec=False
        (1, 4, 4096),  # <= 1024*vec (4096) & num_seqs < fullWaveBlocks, 16 warps (2*vec steps), exactVec=True
    ],
)
def test_cuda_scan_single_chunk_medium_tiers(shape: tuple[int, int, int]) -> None:
    # Plain-English purpose:
    #   Test all "medium length" CUDA C++ single-chunk kernels (400 to 4,096 frames,
    #   using 4, 8, or 16 GPU thread warps per sequence) to verify forward results and
    #   training gradients match exact step-by-step math.
    # Tensors:
    #   - gates: shape in {(2, 4, 400), (2, 4, 509), (2, 4, 777), (2, 4, 1024),
    #     (2, 4, 1503), (2, 4, 2048), (1, 4, 3003), (1, 4, 4096)}, dtype float32 on CUDA,
    #     sampled uniformly in [0.5, 0.99] (seed=230 + T) with `requires_grad=True`.
    #   - tokens: same shape, dtype float32 on CUDA, sampled from standard normal N(0, 1)
    #     (seed=230 + T) with `requires_grad=True`.
    #   - grad_output: same shape, dtype float32 on CUDA, sampled from standard normal
    #     N(0, 1) (seed=2230 + T).
    _run_cuda_fwd_bwd_check(shape, dtype=torch.float32, seed=230 + shape[2])


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((1, 4, 16384), torch.float32),   # nTiles >= 4 (exactVec=True) -> scan_decoupled fp32
        ((1, 4, 20003), torch.float32),   # nTiles >= 4 (exactVec=False) -> scan_decoupled fp32
        ((1, 4, 33000), torch.float16),   # nTiles >= 4 (kVecElems=8) -> scan_decoupled fp16
        ((1, 4, 33003), torch.bfloat16),  # nTiles >= 4 (exactVec=False, kVecElems=8) -> scan_decoupled bf16
    ],
)
def test_cuda_scan_decoupled_lookback_kernel(shape: tuple[int, int, int], dtype: torch.dtype) -> None:
    # Plain-English purpose:
    #   Verify the CUDA C++ "decoupled lookback" kernel—which splits very long
    #   recordings (16,000 to 33,000+ frames) across multiple cooperative GPU tiles—
    #   produces accurate forward outputs and backward gradients across fp32, fp16,
    #   and bf16.
    # Tensors:
    #   - gates: (shape, dtype) in {((1, 4, 16384), float32), ((1, 4, 20003), float32),
    #     ((1, 4, 33000), float16), ((1, 4, 33003), bfloat16)} on CUDA, sampled
    #     uniformly in [0.5, 0.95] (seed=240 + T) with `requires_grad=True`.
    #   - tokens: same shape and dtype on CUDA, sampled from standard normal N(0, 1)
    #     (seed=240 + T) with `requires_grad=True`.
    #   - grad_output: same shape and dtype on CUDA, sampled from standard normal N(0, 1)
    #     (seed=2240 + T).
    _run_cuda_fwd_bwd_check(shape, dtype=dtype, seed=240 + shape[2], gate_low=0.5, gate_high=0.95)


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((2, 100, 4500), torch.float32),  # num_seqs=200 bypasses decoupled -> multi-chunk fp32 (kSingleChunk=false)
        ((2, 100, 4503), torch.float32),  # num_seqs=200, exactVec=False -> multi-chunk fp32
        ((2, 100, 9000), torch.float16),  # num_seqs=200, T > 512*8 -> multi-chunk fp16 (fwd 16-warp / bwd 8-warp)
    ],
)
def test_cuda_scan_multi_chunk_fallback_kernel(shape: tuple[int, int, int], dtype: torch.dtype) -> None:
    # Plain-English purpose:
    #   Verify the CUDA C++ "multi-chunk fallback" kernel—used when there are many
    #   long sequences at once (200 sequences of 4,500 to 9,000 frames), so each GPU
    #   block loops over multiple chunks sequentially—matches exact step-by-step math.
    # Tensors:
    #   - gates: (shape, dtype) in {((2, 100, 4500), float32), ((2, 100, 4503), float32),
    #     ((2, 100, 9000), float16)} on CUDA, sampled uniformly in [0.5, 0.95]
    #     (seed=250 + T) with `requires_grad=True`.
    #   - tokens: same shape and dtype on CUDA, sampled from standard normal N(0, 1)
    #     (seed=250 + T) with `requires_grad=True`.
    #   - grad_output: same shape and dtype on CUDA, sampled from standard normal N(0, 1)
    #     (seed=2250 + T).
    _run_cuda_fwd_bwd_check(shape, dtype=dtype, seed=250 + shape[2], gate_low=0.5, gate_high=0.95)


@pytest.mark.parametrize("T", [131, 1029, 17003])
def test_cuda_scan_unaligned_pointer_paths(T: int) -> None:
    # Plain-English purpose:
    #   Check that the CUDA C++ short, medium, and decoupled kernels all work correctly
    #   even when input arrays start at a non-16-byte-aligned memory address (`aligned16=false`),
    #   which disables 128-bit vectorized loads and exercises the scalar memory path.
    # Tensors:
    #   - gates_buf: shape (3, 1, T) with T in {131, 1029, 17003}, dtype float32 on CUDA,
    #     uniform in [0.5, 0.99] (seed=260 + T); sliced as `gates = gates_buf[1:]` ->
    #     contiguous shape (2, 1, T) with `data_ptr() % 16 != 0` and `requires_grad=True`.
    #   - tokens_buf: shape (3, 1, T), dtype float32 on CUDA, standard normal N(0, 1)
    #     (seed=260 + T); sliced as `tokens = tokens_buf[1:]` -> contiguous shape (2, 1, T)
    #     with `data_ptr() % 16 != 0` and `requires_grad=True`.
    #   - grad_output: shape (2, 1, T), dtype float32 on CUDA, standard normal N(0, 1)
    #     (seed=2260 + T).
    from torchoef.backends.accelerated_scan.cuda_kernel import scan

    gates_buf, tokens_buf = make_stable_scan_inputs((3, 1, T), dtype=torch.float32, device="cuda", seed=260 + T)
    gates = gates_buf[1:].detach().requires_grad_(True)
    tokens = tokens_buf[1:].detach().requires_grad_(True)
    assert gates.is_contiguous() and (gates.data_ptr() % 16 != 0)
    assert tokens.is_contiguous() and (tokens.data_ptr() % 16 != 0)

    grad_gen = torch.Generator(device="cpu").manual_seed(2260 + T)
    grad_output = torch.randn((2, 1, T), dtype=torch.float32, generator=grad_gen).to("cuda")

    actual = scan(gates, tokens)
    actual.backward(grad_output)

    expected_fwd = sequential_scan_ref(gates, tokens)
    expected_dg, expected_dt = sequential_scan_backward_ref(gates, tokens, grad_output)
    assert_scan_close(actual, expected_fwd, dtype=torch.float32, backward=False)
    assert_scan_close(gates.grad, expected_dg, dtype=torch.float32, backward=True)
    assert_scan_close(tokens.grad, expected_dt, dtype=torch.float32, backward=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("T", [37, 256, 1500])
def test_cuda_scan_dtypes(dtype: torch.dtype, T: int) -> None:
    # Plain-English purpose:
    #   Confirm that the CUDA C++ kernels produce accurate forward outputs and gradients
    #   across all three supported GPU precisions: 32-bit float, 16-bit half (`float16`),
    #   and brain-float 16 (`bfloat16`).
    # Tensors:
    #   - gates: shape (2, 4, T) with T in {37, 256, 1500}, dtype in {float32, float16,
    #     bfloat16} on CUDA, sampled uniformly in [0.5, 0.95] (seed=270 + T) with
    #     `requires_grad=True`.
    #   - tokens: same shape and dtype on CUDA, sampled from standard normal N(0, 1)
    #     (seed=270 + T) with `requires_grad=True`.
    #   - grad_output: same shape and dtype on CUDA, sampled from standard normal N(0, 1)
    #     (seed=2270 + T).
    _run_cuda_fwd_bwd_check((2, 4, T), dtype=dtype, seed=270 + T, gate_low=0.5, gate_high=0.95)


def test_cuda_scan_non_contiguous_inputs() -> None:
    # Plain-English purpose:
    #   Verify that passing transposed (non-contiguous) GPU tensors to the CUDA C++
    #   kernel still yields accurate forward outputs and backward gradients.
    # Tensors:
    #   - gates_raw: shape (2, 95, 4), dtype float32 on CUDA, uniform in [0.5, 0.99]
    #     (seed=280), transposed via `.transpose(1, 2)` to non-contiguous shape (2, 4, 95).
    #   - tokens_raw: shape (2, 95, 4), dtype float32 on CUDA, standard normal N(0, 1)
    #     (seed=281), transposed via `.transpose(1, 2)` to non-contiguous shape (2, 4, 95).
    #   - grad_raw: shape (2, 95, 4), dtype float32 on CUDA, standard normal N(0, 1)
    #     (seed=282), transposed via `.transpose(1, 2)` to non-contiguous shape (2, 4, 95).
    from torchoef.backends.accelerated_scan.cuda_kernel import scan

    g0 = torch.Generator(device="cpu").manual_seed(280)
    g1 = torch.Generator(device="cpu").manual_seed(281)
    g2 = torch.Generator(device="cpu").manual_seed(282)
    gates = torch.empty((2, 95, 4), dtype=torch.float32).uniform_(0.5, 0.99, generator=g0).to("cuda").transpose(1, 2)
    tokens = torch.randn((2, 95, 4), dtype=torch.float32, generator=g1).to("cuda").transpose(1, 2)
    grad_output = torch.randn((2, 95, 4), dtype=torch.float32, generator=g2).to("cuda").transpose(1, 2)
    gates.requires_grad_(True)
    tokens.requires_grad_(True)
    assert not gates.is_contiguous() and not tokens.is_contiguous() and not grad_output.is_contiguous()

    actual = scan(gates, tokens)
    actual.backward(grad_output)

    expected_fwd = sequential_scan_ref(gates.contiguous(), tokens.contiguous())
    expected_dg, expected_dt = sequential_scan_backward_ref(
        gates.contiguous(), tokens.contiguous(), grad_output.contiguous()
    )
    assert_scan_close(actual, expected_fwd, dtype=torch.float32, backward=False)
    assert_scan_close(gates.grad, expected_dg, dtype=torch.float32, backward=True)
    assert_scan_close(tokens.grad, expected_dt, dtype=torch.float32, backward=True)


def test_cuda_scan_fake_tensor_and_validation() -> None:
    # Plain-English purpose:
    #   Verify that (1) PyTorch's fake-tensor tracer (used by `torch.compile`) can infer
    #   shapes and dtypes for the CUDA C++ ops without running GPU kernels, and (2)
    #   unsupported inputs (CPU tensors, unsupported `float64` precision, 2D arrays, or
    #   mismatched shapes/dtypes) raise clear errors.
    # Tensors:
    #   - Fake tensors (inside `FakeTensorMode`): `fg`, `ft`, `fdo` of shape (2, 4, 128),
    #     dtype float32 on CUDA, via `torch.empty((2, 4, 128), dtype=torch.float32, device="cuda")`.
    #   - Invalid CPU tensors: shape (2, 4, 16), dtype float32 on CPU via `torch.ones(...)`.
    #   - Unsupported float64 CUDA tensors: shape (2, 4, 16), dtype float64 on CUDA via `torch.ones(...)`.
    #   - Invalid 2D CUDA tensors: shape (4, 16), dtype float32 on CUDA via `torch.ones(...)`.
    #   - Mismatched-shape CUDA tensors: shape (2, 4, 16) vs (2, 4, 12), dtype float32 on CUDA.
    #   - Mismatched-dtype CUDA tensors: float32 vs float16, both shape (2, 4, 16) on CUDA.
    from torchoef.backends.accelerated_scan.cuda_kernel import scan, warp_backward, warp_forward

    with FakeTensorMode():
        fg = torch.empty((2, 4, 128), dtype=torch.float32, device="cuda")
        ft = torch.empty((2, 4, 128), dtype=torch.float32, device="cuda")
        fdo = torch.empty((2, 4, 128), dtype=torch.float32, device="cuda")
        fout = warp_forward(fg, ft)
        fdg, fdt = warp_backward(fout, fg, fdo)
        assert fout.shape == (2, 4, 128) and fout.dtype == torch.float32
        assert fdg.shape == (2, 4, 128) and fdt.shape == (2, 4, 128)

    with pytest.raises((RuntimeError, NotImplementedError)):
        scan(torch.ones((2, 4, 16)), torch.ones((2, 4, 16)))

    with pytest.raises(RuntimeError):
        scan(
            torch.ones((2, 4, 16), dtype=torch.float64, device="cuda"),
            torch.ones((2, 4, 16), dtype=torch.float64, device="cuda"),
        )

    with pytest.raises(RuntimeError):
        scan(torch.ones((4, 16), device="cuda"), torch.ones((4, 16), device="cuda"))

    with pytest.raises(RuntimeError):
        scan(torch.ones((2, 4, 16), device="cuda"), torch.ones((2, 4, 12), device="cuda"))

    with pytest.raises(RuntimeError):
        scan(
            torch.ones((2, 4, 16), dtype=torch.float32, device="cuda"),
            torch.ones((2, 4, 16), dtype=torch.float16, device="cuda"),
        )
