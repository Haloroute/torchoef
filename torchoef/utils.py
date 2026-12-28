import importlib.util, sys, torch

from collections.abc import Callable
from torch import Tensor
from typing import Literal, NoReturn


def _raise_triton_import_error(exc: Exception) -> NoReturn:
    if isinstance(exc, ModuleNotFoundError):
        if exc.name == "triton" or (exc.name and exc.name.startswith("triton.")):
            if sys.platform == "win32":
                raise RuntimeError(
                    "Backend 'triton' is not available because 'triton' is not installed. "
                    "On Windows, install it with: pip install triton-windows"
                ) from exc
            raise RuntimeError(
                "Backend 'triton' is not available because 'triton' is not installed. "
                "On Linux, it is normally bundled with CUDA builds of PyTorch (or install it with: pip install triton)."
            ) from exc
        raise RuntimeError(f"Backend 'triton' failed to import: {exc}") from exc
    raise RuntimeError(f"Backend 'triton' failed to initialize: {exc}") from exc


def _raise_cuda_import_error(exc: Exception) -> NoReturn:
    if isinstance(exc, (ImportError, OSError)):
        cuda_ver = torch.version.cuda or "None (CPU-only PyTorch)"
        ext_name = f"{__package__}._C" if __package__ else "torchoef._C"
        if importlib.util.find_spec(ext_name) is None:
            raise RuntimeError(
                "Backend 'cuda' is not available because the pre-built CUDA extension ('torchoef._C') "
                "is not installed. Reinstall 'torchoef' with --extra-index-url pointing to the CUDA wheel index "
                "matching your PyTorch CUDA major version "
                "(https://haloroute.github.io/torchoef/whl/cu12/ for CUDA 12.6+ or "
                "https://haloroute.github.io/torchoef/whl/cu13/ for CUDA 13.0+; "
                f"detected torch.version.cuda={cuda_ver})."
            ) from exc
        raise RuntimeError(
            f"Backend 'cuda' failed to load the compiled CUDA extension ('torchoef._C'): {exc}. "
            "Ensure the installed 'torchoef' CUDA wheel (+cu12 vs +cu13) matches your PyTorch CUDA runtime "
            f"(detected torch.version.cuda={cuda_ver})."
        ) from exc
    raise RuntimeError(f"Backend 'cuda' failed to initialize: {exc}") from exc


def _load_scan_fn(backend: Literal["torch", "cuda", "triton"]) -> Callable[[Tensor, Tensor], Tensor]:
    """Lazily import and return the scan function for the requested backend."""
    if backend == "torch":
        from .backends.accelerated_scan.torch_kernel import scan
        return scan
    if backend == "triton":
        try:
            from .backends.accelerated_scan.triton_kernel import scan
            return scan
        except Exception as e:
            _raise_triton_import_error(e)
    if backend == "cuda":
        try:
            from .backends.accelerated_scan.cuda_kernel import scan
            return scan
        except Exception as e:
            _raise_cuda_import_error(e)
    raise ValueError(f'The backend argument must be in ["torch", "cuda", "triton"], got {backend!r}.')


def _load_loop_fn(backend: Literal["torch", "cuda", "triton"]) -> Callable[..., Tensor]:
    """Lazily import and return the exact recurrence loop function for the requested backend."""
    if backend == "torch":
        from .backends.exact_loop.torch_kernel import exact_loop
        return exact_loop
    if backend == "triton":
        try:
            from .backends.exact_loop.triton_kernel import exact_loop
            return exact_loop
        except Exception as e:
            _raise_triton_import_error(e)
    if backend == "cuda":
        try:
            from .backends.exact_loop.cuda_kernel import exact_loop
            return exact_loop
        except Exception as e:
            _raise_cuda_import_error(e)
    raise ValueError(f'The backend argument must be in ["torch", "cuda", "triton"], got {backend!r}.')
