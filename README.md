# torchoef

Differentiable, parallel approximate [One-Euro filter](https://gery.casiez.net/1euro/) for PyTorch using fixed-point iteration and first-order parallel associative scans.

## Overview

The standard One-Euro filter is sequential across time because its adaptive cutoff frequency depends on the smoothed velocity of the previously filtered signal. `torchoef` approximates it in parallel over the time dimension by iterating fixed-point updates, where each iteration solves two first-order linear recurrences (velocity smoothing and signal smoothing) via parallel associative scan.

- **Variable-length & irregular sampling**: Supports arbitrary ascending timestamps (`timeline`) and frame validity masks (`mask`).
- **Fixed-parameter & learnable APIs**: Exposes `OneEuroFilter` (takes explicit `f_min`, `beta`, `f_d` tensors) and `OneEuroFilterModule` (per-channel learnable `f_min`, `beta`, and `f_d` constrained via `softplus`).
- **Memory-efficient gradients**: Optional `skip_grad=True` computes gradients only through the final fixed-point iteration.
- **Scan backends**:
  - `torch` (default): Pure PyTorch parallel scan (CPU & CUDA).
  - `triton`: Triton GPU scan kernel (requires CUDA and Triton).
  - `cuda`: Custom CUDA warp-scan kernel JIT-compiled via `load_inline` (requires CUDA toolkit).

## Installation

Requires Python >= 3.10 and PyTorch >= 2.9.0.

```bash
pip install torchoef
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
| `OneEuroFilter` | `__init__(eps=1e-6, n_loops=4, skip_grad=False, backend="torch")`; `forward(signal (N, C, T), mask (N, T), timeline (N, T), f_min (C,), beta (C,), f_d (C,)) -> (N, C, T)` |
| `OneEuroFilterModule` | `__init__(n_channels, eps=1e-6, n_loops=4, skip_grad=False, backend="torch")`; `forward(signal (N, C, T), mask (N, T), timeline (N, T)) -> (N, C, T)` |

- `mask`: `1` / `True` marks valid frames, `0` / `False` marks masked/padding frames.
- `timeline`: Frame timestamps in ascending order per sequence.
- `n_loops`: Number of fixed-point iterations (`>= 1`).

## Acknowledgements

- Parallel associative scan implementations (`torchoef/accelerated_scan`) are adapted from [proger/accelerated-scan: Accelerated First Order Parallel Associative Scan](https://github.com/proger/accelerated-scan).
- Based on the [1€ Filter](https://gery.casiez.net/1euro/) (Casiez, Roussel, and Vogel, CHI 2012).

## License

MIT License.
