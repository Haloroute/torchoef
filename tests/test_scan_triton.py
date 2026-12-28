"""Tests for all Triton GPU scan kernels (`torchoef.backends.accelerated_scan.triton_kernel`)."""

from __future__ import annotations

import warnings

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from conftest import (
    assert_scan_close,
    make_stable_scan_inputs,
    requires_triton,
    sequential_scan_backward_ref,
    sequential_scan_ref,
)


pytestmark = [pytest.mark.triton, requires_triton]


def _run_triton_fwd_bwd_check(
    shape: tuple[int, int, int],
    *,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> None:
    from torchoef.backends.accelerated_scan.triton_kernel import scan

    gates, tokens = make_stable_scan_inputs(shape, dtype=dtype, device="cuda", seed=seed)
    gates.requires_grad_(True)
    tokens.requires_grad_(True)

    grad_gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
    grad_output = torch.randn(shape, dtype=torch.float32, generator=grad_gen).to(device="cuda", dtype=dtype)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        actual = scan(gates, tokens)
        actual.backward(grad_output)

    expected_fwd = sequential_scan_ref(gates, tokens)
    expected_dg, expected_dt = sequential_scan_backward_ref(gates, tokens, grad_output)

    assert actual.dtype == dtype
    assert_scan_close(actual, expected_fwd, dtype=dtype, backward=False)
    assert_scan_close(gates.grad, expected_dg, dtype=dtype, backward=True)
    assert_scan_close(tokens.grad, expected_dt, dtype=dtype, backward=True)


@pytest.mark.parametrize("shape", [(0, 4, 32), (2, 0, 32), (2, 4, 0), (2, 4, 1)])
def test_triton_scan_empty_and_single_step(shape: tuple[int, int, int]) -> None:
    # Plain-English purpose:
    #   Check that the Triton GPU kernel handles boundary cases safely—empty inputs
    #   with zero items or zero length, and a single-frame recording—without crashing
    #   and with mathematically correct gradients (zero gate gradient when T=1).
    # Tensors:
    #   - gates: shape in {(0, 4, 32), (2, 0, 32), (2, 4, 0), (2, 4, 1)}, dtype float32
    #     on CUDA, sampled uniformly in [0.5, 0.99] (seed=10) with `requires_grad=True`.
    #   - tokens: same shape, dtype float32 on CUDA, sampled from standard normal N(0, 1)
    #     (seed=10) with `requires_grad=True`.
    #   - grad_output: same shape, dtype float32 on CUDA, sampled from standard normal
    #     N(0, 1) (seed=1010).
    _run_triton_fwd_bwd_check(shape, dtype=torch.float32, seed=10)


@pytest.mark.parametrize(
    "shape",
    [
        (2, 4, 7),      # T <= 512, FULL_T=False, small num_seqs (8 <= 64)
        (2, 4, 16),     # T <= 512, FULL_T=True, small num_seqs (8 <= 64)
        (2, 4, 300),    # T <= 512, FULL_T=False, medium short length
        (2, 4, 512),    # T <= 512, FULL_T=True, upper edge of short_2d path
        (4, 24, 64),    # T <= 512, FULL_T=True, larger num_seqs (96 > 64) autotune bucket
        (4, 24, 137),   # T <= 512, FULL_T=False, larger num_seqs (96 > 64) autotune bucket
    ],
)
def test_triton_scan_short_2d_kernel(shape: tuple[int, int, int]) -> None:
    # Plain-English purpose:
    #   Verify the Triton "short 2D" GPU kernel (used for recordings up to 512 frames
    #   that packs multiple channels per GPU block) produces accurate forward values
    #   and training gradients for both exact power-of-two and irregular lengths, and
    #   for both small and large channel counts.
    # Tensors:
    #   - gates: shape in {(2, 4, 7), (2, 4, 16), (2, 4, 300), (2, 4, 512), (4, 24, 64),
    #     (4, 24, 137)}, dtype float32 on CUDA, sampled uniformly in [0.5, 0.99]
    #     (seed=20 + T) with `requires_grad=True`.
    #   - tokens: same shape, dtype float32 on CUDA, sampled from standard normal N(0, 1)
    #     (seed=20 + T) with `requires_grad=True`.
    #   - grad_output: same shape, dtype float32 on CUDA, sampled from standard normal
    #     N(0, 1) (seed=1020 + T).
    _run_triton_fwd_bwd_check(shape, dtype=torch.float32, seed=20 + shape[2])


@pytest.mark.parametrize(
    "shape",
    [
        (2, 4, 1024),   # 512 < T <= 2048, power-of-2 -> _fwd_single_1d & _bwd_single_1d (FULL=True)
        (2, 4, 2048),   # 512 < T <= 2048, power-of-2 -> _fwd_single_1d & _bwd_single_1d (FULL=True)
        (1, 4, 3000),   # 2048 < T <= 4096, num_seqs < 4*SM -> _fwd_single_1d & _bwd_single_1d (FULL=False)
        (1, 4, 4096),   # 2048 < T <= 4096, num_seqs < 4*SM -> _fwd_single_1d & _bwd_single_1d (FULL=True)
    ],
)
def test_triton_scan_single_1d_kernel(shape: tuple[int, int, int]) -> None:
    # Plain-English purpose:
    #   Verify the Triton "single-block 1D" GPU kernel (which processes an entire
    #   medium-length recording of 1,024 to 4,096 frames in a single pass on one GPU
    #   core group) matches the exact step-by-step math for forward and backward passes.
    # Tensors:
    #   - gates: shape in {(2, 4, 1024), (2, 4, 2048), (1, 4, 3000), (1, 4, 4096)},
    #     dtype float32 on CUDA, sampled uniformly in [0.5, 0.99] (seed=30 + T) with
    #     `requires_grad=True`.
    #   - tokens: same shape, dtype float32 on CUDA, sampled from standard normal N(0, 1)
    #     (seed=30 + T) with `requires_grad=True`.
    #   - grad_output: same shape, dtype float32 on CUDA, sampled from standard normal
    #     N(0, 1) (seed=1030 + T).
    _run_triton_fwd_bwd_check(shape, dtype=torch.float32, seed=30 + shape[2])


@pytest.mark.parametrize(
    "shape",
    [
        (2, 4, 777),     # Non-power-of-2 in (512, 2048]: forward hits _fwd_multi_1d (head_pad != 0), bwd hits _bwd_single_1d
        (2, 4, 1500),    # Non-power-of-2 in (512, 2048]: forward hits _fwd_multi_1d (head_pad == 0), bwd hits _bwd_single_1d
        (2, 100, 4500),  # Large num_seqs (200) + T > 4096 -> both fwd & bwd hit _fwd_multi_1d / _bwd_multi_1d
    ],
)
def test_triton_scan_multi_1d_kernel(shape: tuple[int, int, int]) -> None:
    # Plain-English purpose:
    #   Verify the Triton "multi-block 1D" GPU kernel (which splits a sequence into
    #   multiple chunks processed sequentially within a block and stitches chunk
    #   boundaries together) gives accurate forward outputs and backward gradients,
    #   including both aligned and misaligned sequence start offsets.
    # Tensors:
    #   - gates: shape in {(2, 4, 777), (2, 4, 1500), (2, 100, 4500)}, dtype float32 on
    #     CUDA, sampled uniformly in [0.5, 0.99] (seed=40 + T) with `requires_grad=True`.
    #   - tokens: same shape, dtype float32 on CUDA, sampled from standard normal N(0, 1)
    #     (seed=40 + T) with `requires_grad=True`.
    #   - grad_output: same shape, dtype float32 on CUDA, sampled from standard normal
    #     N(0, 1) (seed=1040 + T).
    _run_triton_fwd_bwd_check(shape, dtype=torch.float32, seed=40 + shape[2])


@pytest.mark.parametrize(
    "shape",
    [
        (1, 4, 8192),    # num_seqs=4 < 4*SM and T > 4096 (exact multiple of tile size) -> _fwd_decoupled / _bwd_decoupled
        (1, 4, 17003),   # num_seqs=4 < 4*SM and T >= 16384 (non-power-of-2 tail tile) -> _fwd_decoupled / _bwd_decoupled
    ],
)
def test_triton_scan_decoupled_lookback_kernel(shape: tuple[int, int, int]) -> None:
    # Plain-English purpose:
    #   Verify the Triton "decoupled lookback" GPU kernel (which splits very long
    #   recordings across multiple GPU blocks running at the same time and synchronizes
    #   their partial totals) matches exact step-by-step math for both forward and
    #   backward passes.
    # Tensors:
    #   - gates: shape in {(1, 4, 8192), (1, 4, 17003)}, dtype float32 on CUDA, sampled
    #     uniformly in [0.5, 0.99] (seed=50 + T) with `requires_grad=True`.
    #   - tokens: same shape, dtype float32 on CUDA, sampled from standard normal N(0, 1)
    #     (seed=50 + T) with `requires_grad=True`.
    #   - grad_output: same shape, dtype float32 on CUDA, sampled from standard normal
    #     N(0, 1) (seed=1050 + T).
    _run_triton_fwd_bwd_check(shape, dtype=torch.float32, seed=50 + shape[2])


def test_triton_scan_unaligned_pointer_multi_1d() -> None:
    # Plain-English purpose:
    #   Check that the Triton multi-block GPU kernel still produces exact results when
    #   the input arrays begin at an unusual (non-16-byte-aligned) memory address,
    #   forcing the kernel's `VEC=1` safe fallback path.
    # Tensors:
    #   - gates_buf: shape (3, 1, 1503), dtype float32 on CUDA, uniform in [0.5, 0.99]
    #     (seed=60); sliced as `gates = gates_buf[1:]` -> contiguous shape (2, 1, 1503)
    #     whose `data_ptr() % 16 != 0`, with `requires_grad=True`.
    #   - tokens_buf: shape (3, 1, 1503), dtype float32 on CUDA, standard normal N(0, 1)
    #     (seed=60); sliced as `tokens = tokens_buf[1:]` -> contiguous shape (2, 1, 1503)
    #     whose `data_ptr() % 16 != 0`, with `requires_grad=True`.
    #   - grad_output: shape (2, 1, 1503), dtype float32 on CUDA, standard normal N(0, 1)
    #     (seed=1060).
    from torchoef.backends.accelerated_scan.triton_kernel import scan

    gates_buf, tokens_buf = make_stable_scan_inputs((3, 1, 1503), dtype=torch.float32, device="cuda", seed=60)
    gates = gates_buf[1:].detach().requires_grad_(True)
    tokens = tokens_buf[1:].detach().requires_grad_(True)
    assert gates.is_contiguous() and (gates.data_ptr() % 16 != 0)
    assert tokens.is_contiguous() and (tokens.data_ptr() % 16 != 0)

    grad_gen = torch.Generator(device="cpu").manual_seed(1060)
    grad_output = torch.randn((2, 1, 1503), dtype=torch.float32, generator=grad_gen).to("cuda")

    actual = scan(gates, tokens)
    actual.backward(grad_output)

    expected_fwd = sequential_scan_ref(gates, tokens)
    expected_dg, expected_dt = sequential_scan_backward_ref(gates, tokens, grad_output)
    assert_scan_close(actual, expected_fwd, dtype=torch.float32, backward=False)
    assert_scan_close(gates.grad, expected_dg, dtype=torch.float32, backward=True)
    assert_scan_close(tokens.grad, expected_dt, dtype=torch.float32, backward=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("T", [64, 1024, 5000])
def test_triton_scan_dtypes(dtype: torch.dtype, T: int) -> None:
    # Plain-English purpose:
    #   Ensure the Triton GPU kernels accurately handle standard 32-bit floats as well
    #   as compact 16-bit (`float16` and `bfloat16`) formats across short, medium, and
    #   long sequences.
    # Tensors:
    #   - gates: shape (2, 4, T) with T in {64, 1024, 5000}, dtype in {float32, float16,
    #     bfloat16} on CUDA, sampled uniformly in [0.5, 0.95] (seed=70 + T) with
    #     `requires_grad=True`.
    #   - tokens: same shape and dtype on CUDA, sampled from standard normal N(0, 1)
    #     (seed=70 + T) with `requires_grad=True`.
    #   - grad_output: same shape and dtype on CUDA, sampled from standard normal N(0, 1)
    #     (seed=1070 + T).
    from torchoef.backends.accelerated_scan.triton_kernel import scan

    shape = (2, 4, T)
    gates, tokens = make_stable_scan_inputs(
        shape, dtype=dtype, device="cuda", seed=70 + T, gate_low=0.5, gate_high=0.95
    )
    gates.requires_grad_(True)
    tokens.requires_grad_(True)
    grad_gen = torch.Generator(device="cpu").manual_seed(1070 + T)
    grad_output = torch.randn(shape, dtype=torch.float32, generator=grad_gen).to(device="cuda", dtype=dtype)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        actual = scan(gates, tokens)
        actual.backward(grad_output)

    expected_fwd = sequential_scan_ref(gates, tokens)
    expected_dg, expected_dt = sequential_scan_backward_ref(gates, tokens, grad_output)
    assert actual.dtype == dtype
    assert_scan_close(actual, expected_fwd, dtype=dtype, backward=False)
    assert_scan_close(gates.grad, expected_dg, dtype=dtype, backward=True)
    assert_scan_close(tokens.grad, expected_dt, dtype=dtype, backward=True)


def test_triton_scan_non_contiguous_inputs() -> None:
    # Plain-English purpose:
    #   Confirm the Triton GPU kernel automatically handles transposed (non-contiguous)
    #   inputs without corrupting the output or gradients.
    # Tensors:
    #   - gates_raw: shape (2, 73, 4), dtype float32 on CUDA, uniform in [0.5, 0.99]
    #     (seed=80), transposed via `.transpose(1, 2)` to non-contiguous shape (2, 4, 73).
    #   - tokens_raw: shape (2, 73, 4), dtype float32 on CUDA, standard normal N(0, 1)
    #     (seed=81), transposed via `.transpose(1, 2)` to non-contiguous shape (2, 4, 73).
    #   - grad_raw: shape (2, 73, 4), dtype float32 on CUDA, standard normal N(0, 1)
    #     (seed=82), transposed via `.transpose(1, 2)` to non-contiguous shape (2, 4, 73).
    from torchoef.backends.accelerated_scan.triton_kernel import scan

    g0 = torch.Generator(device="cpu").manual_seed(80)
    g1 = torch.Generator(device="cpu").manual_seed(81)
    g2 = torch.Generator(device="cpu").manual_seed(82)
    gates = torch.empty((2, 73, 4), dtype=torch.float32).uniform_(0.5, 0.99, generator=g0).to("cuda").transpose(1, 2)
    tokens = torch.randn((2, 73, 4), dtype=torch.float32, generator=g1).to("cuda").transpose(1, 2)
    grad_output = torch.randn((2, 73, 4), dtype=torch.float32, generator=g2).to("cuda").transpose(1, 2)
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


def test_triton_scan_fake_tensor_and_validation() -> None:
    # Plain-English purpose:
    #   Verify two safety mechanisms for the Triton custom op: (1) PyTorch's shape
    #   tracer (used by `torch.compile`) can predict output shapes without allocating
    #   real GPU memory, and (2) invalid inputs (such as CPU tensors, 2D arrays, or
    #   mismatched shapes/dtypes) are clearly rejected instead of causing silent errors.
    # Tensors:
    #   - Fake tensors (inside `FakeTensorMode`): `fg`, `ft`, `fdo` of shape (2, 4, 128),
    #     dtype float32 on CUDA, created via `torch.empty((2, 4, 128), dtype=torch.float32,
    #     device="cuda")`.
    #   - Invalid CPU tensors: `cpu_g`, `cpu_t` of shape (2, 4, 16), dtype float32 on CPU
    #     via `torch.ones(...)`.
    #   - Invalid 2D CUDA tensors: `g_2d`, `t_2d` of shape (4, 16), dtype float32 on CUDA
    #     via `torch.ones(...)`.
    #   - Mismatched-shape CUDA tensors: `g_a` of shape (2, 4, 16) vs `t_b` of shape
    #     (2, 4, 12), dtype float32 on CUDA via `torch.ones(...)`.
    #   - Mismatched-dtype CUDA tensors: `g_f32` (float32) vs `t_f16` (float16), both
    #     shape (2, 4, 16) on CUDA via `torch.ones(...)`.
    from torchoef.backends.accelerated_scan.triton_kernel import scalar_backward, scalar_forward, scan

    with FakeTensorMode():
        fg = torch.empty((2, 4, 128), dtype=torch.float32, device="cuda")
        ft = torch.empty((2, 4, 128), dtype=torch.float32, device="cuda")
        fdo = torch.empty((2, 4, 128), dtype=torch.float32, device="cuda")
        fout = scalar_forward(fg, ft)
        fdg, fdt = scalar_backward(fout, fg, fdo)
        assert fout.shape == (2, 4, 128) and fout.dtype == torch.float32
        assert fdg.shape == (2, 4, 128) and fdt.shape == (2, 4, 128)

    with pytest.raises(RuntimeError):
        scan(torch.ones((2, 4, 16)), torch.ones((2, 4, 16)))

    with pytest.raises(RuntimeError):
        scan(torch.ones((4, 16), device="cuda"), torch.ones((4, 16), device="cuda"))

    with pytest.raises(RuntimeError):
        scan(torch.ones((2, 4, 16), device="cuda"), torch.ones((2, 4, 12), device="cuda"))

    with pytest.raises(RuntimeError):
        scan(
            torch.ones((2, 4, 16), dtype=torch.float32, device="cuda"),
            torch.ones((2, 4, 16), dtype=torch.float16, device="cuda"),
        )
