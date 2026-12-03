# torchoef

Differentiable, parallel approximate [One-Euro filter](https://gery.casiez.net/1euro/) for PyTorch using fixed-point iteration and first-order parallel associative scans.

## Overview

The standard One-Euro filter is sequential across time because its adaptive cutoff frequency depends on the smoothed velocity of the previously filtered signal. `torchoef` approximates it in parallel over the time dimension by iterating fixed-point updates, where each iteration solves two first-order linear recurrences (velocity smoothing and signal smoothing) via parallel associative scan.

- **Variable-length & irregular sampling**: Supports arbitrary ascending timestamps (`timeline`) and frame validity masks (`mask`).
- **Oscillation-damped fixed-point solver**: Uses secant-norm dynamic under-relaxation (`relaxation="adaptive"`, default) to prevent fixed-point oscillation and gradient explosion on noisy, high-`beta`, or large-amplitude signals, with optional fixed relaxation in `(0, 1]`.
- **Fixed-parameter & learnable APIs**: Exposes `OneEuroFilter` (takes explicit `f_min`, `beta`, `f_d` tensors) and `OneEuroFilterModule` (per-channel learnable `f_min`, `beta`, and `f_d` constrained via `softplus`).
- **Memory-efficient gradients**: Optional `skip_grad=True` computes gradients only through the final fixed-point iteration.
- **Scan backends**:
  - `torch` (default): Pure PyTorch parallel scan (CPU & CUDA).
  - `triton`: Triton GPU scan kernel (requires CUDA and Triton; bundled with Linux CUDA PyTorch, or `triton-windows` on Windows).
  - `cuda`: Custom CUDA C++ warp-scan kernel (`torchoef._C`) shipped via pre-built `+cu12` / `+cu13` wheels (Linux `x86_64` & Windows `amd64`) or built from source.

## Installation

Requires Python >= 3.10 and PyTorch >= 2.10.0.

### Standard Install (`torch` and `triton` backends)

```bash
pip install torchoef
```

> On Windows, using `backend="triton"` also requires `pip install triton-windows`.

### Pre-built CUDA Backend (`backend="cuda"`)

Pre-built CUDA wheels (`cp310-abi3` + PyTorch 2.10+ Stable ABI, compatible across Python 3.10+ and PyTorch 2.10+) are hosted on the GitHub Pages wheel index. Choose the index matching your PyTorch CUDA major version (`torch.version.cuda`):

- **CUDA 12.6+ (`+cu12`)**:
  ```bash
  pip install torchoef --extra-index-url https://haloroute.github.io/torchoef/whl/cu12/
  ```
- **CUDA 13.0+ (`+cu13`)**:
  ```bash
  pip install torchoef --extra-index-url https://haloroute.github.io/torchoef/whl/cu13/
  ```

### Building the CUDA Extension from Source

Requires a matching CUDA toolkit (`nvcc`) and `torch>=2.10.0` already installed in the environment:

```bash
TORCHOEF_CUDA_TAG=cu12 pip install --no-build-isolation .
```

or for CUDA 13:
```bash
TORCHOEF_CUDA_TAG=cu13 pip install --no-build-isolation .
```

## Usage

### Fixed-Parameter `OneEuroFilter`

```python
import torch
from torchoef import OneEuroFilter

N, C, T = 2, 3, 128
signal = torch.randn(N, C, T)
mask = torch.ones(N, T, dtype=torch.bool)
timeline = torch.linspace(0.0, 1.0, T).unsqueeze(0).expand(N, T)

f_min = torch.full((C,), 1.0)  # > 0
beta = torch.full((C,), 0.1)   # >= 0
f_d = torch.full((C,), 1.0)    # > 0

oef = OneEuroFilter(
    n_loops=4,
    skip_grad=False,
    backend="torch",  # "torch" | "triton" | "cuda"
)
filtered = oef(signal, mask, timeline, f_min, beta, f_d)
```

### Learnable `OneEuroFilterModule`

```python
import torch
from torchoef import OneEuroFilterModule

N, C, T = 2, 3, 128
signal = torch.randn(N, C, T)
mask = torch.ones(N, T, dtype=torch.bool)
timeline = torch.linspace(0.0, 1.0, T).unsqueeze(0).expand(N, T)

oef = OneEuroFilterModule(
    n_channels=C,
    n_loops=4,
    skip_grad=False,
    backend="torch",
)
filtered = oef(signal, mask, timeline)
```

## API Reference

| Symbol | Key Arguments |
| --- | --- |
| `OneEuroFilter` | `__init__(eps=1e-6, n_loops=4, skip_grad=False, backend="torch", relaxation="adaptive")`; `forward(signal (N, C, T), mask (N, T), timeline (N, T), f_min (C,), beta (C,), f_d (C,)) -> (N, C, T)` |
| `OneEuroFilterModule` | `__init__(n_channels, eps=1e-6, n_loops=4, skip_grad=False, backend="torch", relaxation="adaptive")`; `forward(signal (N, C, T), mask (N, T), timeline (N, T)) -> (N, C, T)` |

- `mask`: `1` / `True` marks valid frames, `0` / `False` marks masked/padding frames.
- `timeline`: Frame timestamps in ascending order per sequence.
- `n_loops`: Number of fixed-point iterations (`>= 1`).
- `relaxation`: Fixed-point relaxation strategy: `"adaptive"` (secant-norm dynamic under-relaxation, default) or a float in `(0, 1]` for constant Krasnoselskii-Mann damping (`1.0` gives undamped Picard iteration).

## Acknowledgements

- Parallel associative scan implementations (`torchoef/accelerated_scan`) are adapted from [proger/accelerated-scan: Accelerated First Order Parallel Associative Scan](https://github.com/proger/accelerated-scan).
- Based on the [1€ Filter](https://gery.casiez.net/1euro/) (Casiez, Roussel, and Vogel, CHI 2012).

## License

MIT License.
