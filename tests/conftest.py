"""Shared pytest configuration, backend discovery, and ground-truth reference helpers.

This module allows running the entire test suite (torch, triton, and cuda backends)
directly from the repository checkout without installing `torchoef` via pip:
- Pure-Python backends (`torch` and `triton`) are imported directly from the repo root
  via `[tool.pytest.ini_options] pythonpath = ["."]` in `pyproject.toml`.
- The compiled CUDA C++ extension (`torchoef._C`) is reused if already present (for
  example, after `TORCHOEF_CUDA_TAG=cu13 python setup.py build_ext --inplace` or a wheel
  install). Otherwise, if CUDA and `nvcc` are available, it is automatically compiled
  into PyTorch's extension cache directory and registered as `torchoef._C` for the
  test session—keeping the source tree completely clean.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor


REPO_ROOT = Path(__file__).resolve().parent.parent
CSRC_DIR = REPO_ROOT / "torchoef" / "csrc"


def _has_cuda_device() -> bool:
    return torch.cuda.is_available()


def _has_triton() -> bool:
    return _has_cuda_device() and importlib.util.find_spec("triton") is not None


def _ensure_cuda_extension() -> tuple[bool, str]:
    """Ensure `torchoef._C` is importable on CUDA hosts without requiring `pip install`.

    Returns:
        (is_available, reason_if_unavailable)
    """
    if not _has_cuda_device():
        return False, "No CUDA GPU available"

    # 1. Reuse an already-installed or in-place compiled `torchoef._C` extension.
    try:
        import torchoef._C  # noqa: F401

        return True, ""
    except (ImportError, OSError):
        pass

    # 2. Fallback: JIT-compile `torchoef/csrc/{module.cpp,accelerated_scan.cu,exact_loop.cu}` into Torch's cache
    #    using the exact same macros and NVCC flags defined in `setup.py`.
    try:
        from torch.utils.cpp_extension import CUDA_HOME, load

        if CUDA_HOME is None:
            return False, "torchoef._C is not built and CUDA_HOME was not found"

        is_win = sys.platform == "win32"
        macro_flags = (
            [
                "/DPy_LIMITED_API=0x030a0000",
                "/DTORCH_TARGET_VERSION=0x020a000000000000",
                "/DTORCH_STABLE_ONLY",
            ]
            if is_win
            else [
                "-DPy_LIMITED_API=0x030a0000",
                "-DTORCH_TARGET_VERSION=0x020a000000000000",
                "-DTORCH_STABLE_ONLY",
            ]
        )
        cxx_flags = (["/O2"] if is_win else ["-O3"]) + macro_flags
        nvcc_flags = [
            "-O3",
            "--fmad=false",  # Match setup.py for numerical parity across backends
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-DPy_LIMITED_API=0x030a0000",
            "-DTORCH_TARGET_VERSION=0x020a000000000000",
            "-DTORCH_STABLE_ONLY",
        ]

        mod = load(
            name="_C",
            sources=[
                str(CSRC_DIR / "module.cpp"),
                str(CSRC_DIR / "accelerated_scan.cu"),
                str(CSRC_DIR / "exact_loop.cu"),
            ],
            extra_cflags=cxx_flags,
            extra_cuda_cflags=nvcc_flags,
            is_python_module=True,
            verbose=False,
        )

        import torchoef

        sys.modules["torchoef._C"] = mod
        setattr(torchoef, "_C", mod)
        return True, ""
    except Exception as exc:
        return False, f"Failed to JIT-build torchoef._C for tests: {exc}"


CUDA_AVAILABLE = _has_cuda_device()
TRITON_AVAILABLE = _has_triton()
CUDA_EXT_AVAILABLE, CUDA_EXT_SKIP_REASON = _ensure_cuda_extension()

requires_cuda_ext = pytest.mark.skipif(
    not CUDA_EXT_AVAILABLE,
    reason=CUDA_EXT_SKIP_REASON or "CUDA extension unavailable",
)
requires_triton = pytest.mark.skipif(
    not TRITON_AVAILABLE,
    reason="CUDA GPU and Triton are required",
)


def make_stable_scan_inputs(
    shape: tuple[int, int, int],
    *,
    dtype: torch.dtype,
    device: str | torch.device,
    seed: int = 42,
    gate_low: float = 0.5,
    gate_high: float = 0.99,
) -> tuple[Tensor, Tensor]:
    """Generate numerically well-conditioned `(gates, tokens)` tensors for scan tests.

    Gates are sampled uniformly in `[gate_low, gate_high]` so long sequences stay
    numerically bounded, while tokens are sampled from a standard normal distribution.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    gates = torch.empty(shape, dtype=torch.float32).uniform_(gate_low, gate_high, generator=gen)
    tokens = torch.randn(shape, dtype=torch.float32, generator=gen)
    return gates.to(device=device, dtype=dtype), tokens.to(device=device, dtype=dtype)


def sequential_scan_ref(gates: Tensor, tokens: Tensor, *, reverse: bool = False) -> Tensor:
    """Exact step-by-step float64 recurrence reference for `x_t = a_t * x_{t-1} + b_t`.

    Implemented with an explicit Python loop in double precision (float64) so it serves
    as an independent mathematical ground truth for all parallel kernels.
    """
    a = gates.detach().to(device="cpu", dtype=torch.float64)
    b = tokens.detach().to(device="cpu", dtype=torch.float64)
    B, C, T = b.shape
    if B == 0 or C == 0 or T == 0:
        return torch.empty((B, C, T), dtype=torch.float64)

    out = torch.empty((B, C, T), dtype=torch.float64)
    if not reverse:
        prev = torch.zeros((B, C), dtype=torch.float64)
        for t in range(T):
            prev = a[:, :, t] * prev + b[:, :, t]
            out[:, :, t] = prev
    else:
        nxt = torch.zeros((B, C), dtype=torch.float64)
        for t in range(T - 1, -1, -1):
            nxt = a[:, :, t] * nxt + b[:, :, t]
            out[:, :, t] = nxt
    return out


def sequential_scan_backward_ref(
    gates: Tensor,
    tokens: Tensor,
    grad_output: Tensor,
) -> tuple[Tensor, Tensor]:
    """Exact step-by-step float64 backward reference for `d_gates` and `d_tokens`."""
    a = gates.detach().to(device="cpu", dtype=torch.float64)
    b = tokens.detach().to(device="cpu", dtype=torch.float64)
    do = grad_output.detach().to(device="cpu", dtype=torch.float64)
    B, C, T = b.shape
    if B == 0 or C == 0 or T == 0:
        return torch.empty((B, C, T), dtype=torch.float64), torch.empty((B, C, T), dtype=torch.float64)

    states = sequential_scan_ref(a, b, reverse=False)
    d_tokens = torch.empty((B, C, T), dtype=torch.float64)
    d_gates = torch.empty((B, C, T), dtype=torch.float64)

    nxt = torch.zeros((B, C), dtype=torch.float64)
    for t in range(T - 1, -1, -1):
        a_next = a[:, :, t + 1] if t + 1 < T else torch.zeros((B, C), dtype=torch.float64)
        nxt = a_next * nxt + do[:, :, t]
        d_tokens[:, :, t] = nxt
        prev_state = states[:, :, t - 1] if t > 0 else torch.zeros((B, C), dtype=torch.float64)
        d_gates[:, :, t] = prev_state * nxt

    return d_gates, d_tokens


def sequential_true_oef_ref(
    signal: Tensor,
    mask: Tensor,
    timeline: Tensor,
    f_min: Tensor,
    beta: Tensor,
    f_d: Tensor,
    *,
    eps: float = 1e-6,
) -> Tensor:
    """True sequential (online) One-Euro Filter computed frame-by-frame in float64."""
    x = signal.detach().to(device="cpu", dtype=torch.float64)
    m = mask.detach().to(device="cpu", dtype=torch.bool)
    t = timeline.detach().to(device="cpu", dtype=torch.float64)
    f_min_64 = f_min.detach().to(device="cpu", dtype=torch.float64)
    beta_64 = beta.detach().to(device="cpu", dtype=torch.float64)
    f_d_64 = f_d.detach().to(device="cpu", dtype=torch.float64)

    N, C, T = x.shape
    if m.ndim == 2:
        m = m.unsqueeze(1).expand(N, C, T)
    assert m.shape == (N, C, T), f"Expected mask shape {(N, T)} or {(N, C, T)}, got {tuple(mask.shape)}"
    out = torch.zeros((N, C, T), dtype=torch.float64)

    for n in range(N):
        for c in range(C):
            seen_first = False
            last_t = 0.0
            x_hat = 0.0
            v_hat = 0.0
            f_min_c = float(f_min_64[c])
            beta_c = float(beta_64[c])
            f_d_c = float(f_d_64[c])
            for i in range(T):
                if not m[n, c, i]:
                    out[n, c, i] = x_hat
                    continue
                x_i = float(x[n, c, i])
                t_i = float(t[n, i])
                if not seen_first:
                    seen_first = True
                    last_t = t_i
                    x_hat = x_i
                    v_hat = 0.0
                    out[n, c, i] = x_hat
                    continue

                dt = max(t_i - last_t, eps)
                last_t = t_i
                two_pi_dt = 2.0 * math.pi * dt

                u_d = f_d_c * two_pi_dt
                alpha_d = u_d / (1.0 + u_d)
                v_raw = (x_i - x_hat) / dt
                v_hat = alpha_d * v_raw + (1.0 - alpha_d) * v_hat

                f_c = f_min_c + beta_c * math.hypot(v_hat, eps)
                u_x = f_c * two_pi_dt
                alpha_x = u_x / (1.0 + u_x)
                x_hat = alpha_x * x_i + (1.0 - alpha_x) * x_hat
                out[n, c, i] = x_hat

    return out


def tolerances_for_dtype(dtype: torch.dtype, *, backward: bool = False) -> tuple[float, float]:
    """Return `(atol, rtol)` appropriate for floating-point precision and accumulation."""
    if dtype == torch.float64:
        return (1e-10, 1e-10)
    if dtype == torch.float32:
        return (2e-4, 2e-4) if backward else (1e-4, 1e-4)
    if dtype == torch.float16:
        return (5e-2, 5e-2) if backward else (2e-2, 2e-2)
    if dtype == torch.bfloat16:
        return (1e-1, 1e-1) if backward else (5e-2, 5e-2)
    raise ValueError(f"Unsupported dtype: {dtype}")


def assert_scan_close(
    actual: Tensor,
    expected_fp64: Tensor,
    *,
    dtype: torch.dtype,
    backward: bool = False,
) -> None:
    """Compare kernel output against float64 ground truth with dtype-aware tolerances."""
    atol, rtol = tolerances_for_dtype(dtype, backward=backward)
    torch.testing.assert_close(
        actual.detach().to(device="cpu", dtype=torch.float64),
        expected_fp64.to(device="cpu", dtype=torch.float64),
        atol=atol,
        rtol=rtol,
    )
