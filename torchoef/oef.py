import torch

import torch.nn.functional as F

from torch import Tensor
from typing import Literal

# Import scan functions
from .accelerated_scan.ref import scan as _torch_scan
try:
    from .accelerated_scan.scalar import scan as _triton_scan
except Exception:
    _triton_scan = None

try:
    from .accelerated_scan.warp import scan as _cuda_scan
except Exception:
    _cuda_scan = None

_SCAN_BACKENDS = {"torch": _torch_scan, "triton": _triton_scan, "cuda": _cuda_scan}


def one_euro_filter(
    signal: Tensor, # (N, C, T)
    mask: Tensor, # (N, T)
    timeline: Tensor, # (N, T)
    f_min: Tensor, # (C,)
    beta: Tensor, # (C,)
    f_d: Tensor, # (C,)
    *,
    n_loops: int = 4,
    skip_grad: bool = False,
    backend: Literal["torch", "cuda", "triton"] = "torch"
) -> Tensor:
    """Calculate the approximate One-Euro filter value in parallel, using fixed-point algorithm and accelerated scan.
    
    Args:
        signal (Tensor):
            Tensor contains input signal to be filtered. Shape (N, C, T).
        mask (Tensor):
            Tensor that masks the frame that don't need to be filtered (like padding values). 1 means valid, 0 means masking. Shape (N, T).
        timeline (Tensor):
            Tensor contains the timepoint of each frame. Must be in ascending order. Shape (N, T).
        f_min (Tensor):
            Tensor contains the f_min parameter (per-channel). Must be greater than 0. Shape (C,).
        beta (Tensor):
            Tensor contains the beta parameter (per-channel). Must be greater than or equal to 0. Shape (C,).
        f_d (Tensor):
            Tensor contains the f_d parameter (per-channel). Must be greater than 0. Shape (C,).
        n_loops (int):
            Number of loops to calculate the approximate value. Muse be greater than 0. Defaults to 4.
        skip_grad (bool):
            Skip the gradient calculation for all loops, except the last one. Defaults to False.
        backend (str):
            Backend to calculate the parallel scan. Defaults to 'torch'.

    Returns:
        Tensor:
            Returned value. Shape (N, C, T).
    """
    # Step 1: Assert the arguments
    assert n_loops > 0, 'The number of loops must be at least 1.'
    scan_fn = _SCAN_BACKENDS.get(backend)
    assert scan_fn is not None, f'Backend {backend} is not available.'

    # Step 2: Expand mask/timeline and classify frame states
    N, C, T = signal.shape
    mask = mask.bool().unsqueeze(1) # (N, 1, T)
    timeline = timeline.unsqueeze(1) # (N, 1, T)
    f_min = f_min.unsqueeze(0).unsqueeze(-1) # (1, C, 1)
    beta = beta.unsqueeze(0).unsqueeze(-1) # (1, C, 1)
    f_d = f_d.unsqueeze(0).unsqueeze(-1) # (1, C, 1)

    c_cum: Tensor = torch.cumsum(mask, dim=-1) # (N, 1, T)
    i_first: Tensor = torch.logical_and(mask, c_cum == 1) # (N, 1, T)
    i_update: Tensor = torch.gt(mask, i_first) # (N, 1, T). Equivalent to torch.logical_and(mask, ~i_first)

    # Step 3: Forward-fill last valid timestamps/signals and compute delta_t
    r_mask: Tensor = ~mask # (N, 1, T)
    x_clean: Tensor = torch.where(mask, signal, 0) # (N, C, T)
    t_ff: Tensor = scan_fn(r_mask.to(timeline.dtype), torch.where(mask, timeline, 0)) # (N, 1, T)
    x_d: Tensor = scan_fn(r_mask.to(signal.dtype).expand(-1, C, -1), x_clean) # (N, C, T)

    eps = 1e-6
    t_ff_prev: Tensor = F.pad(t_ff[:, :, :-1], (1, 0)) # (N, 1, T)
    delta_t: Tensor = torch.where(i_update, (timeline - t_ff_prev).clamp_min(eps), eps) # (N, 1, T)

    # Step 4: Compute derivative filter coefficients
    two_pi_dt: Tensor = 2 * torch.pi * delta_t # (N, 1, T)
    u_d: Tensor = f_d * two_pi_dt # (N, C, T)
    alpha_d: Tensor = u_d / (1 + u_d) # (N, C, T)
    a_d: Tensor = torch.where(i_first, 0, 1 - torch.where(i_update, alpha_d, 0)) # (N, C, T)

    # Step 5: Run fixed-point iterations
    def _fixed_point_step(x_prev: Tensor) -> Tensor:
        # Step 5.1 Raw velocity
        x_prev: Tensor = F.pad(x_prev[:, :, :-1], (1, 0)) # (N, C, T)
        v_raw: Tensor = torch.where(i_update, (x_clean - x_prev) / delta_t, 0) # (N, C, T)

        # Step 5.2 Smoothed velocity
        b_d: Tensor = alpha_d * v_raw # (N, C, T)
        v_hat: Tensor = scan_fn(a_d, b_d) # (N, C, T)

        # Step 5.3 Effective signal filter coefficient
        f_c: Tensor = f_min + beta * torch.hypot(v_hat, eps) # (N, C, T)
        u_x: Tensor = f_c * two_pi_dt # (N, C, T)
        alpha_x_raw: Tensor = u_x / (1 + u_x) # (N, C, T)
        alpha_x_eff: Tensor = torch.where(i_first, 1, torch.where(i_update, alpha_x_raw, 0)) # (N, C, T)

        # Step 5.4 Smoothed signal
        a_x: Tensor = 1 - alpha_x_eff # (N, C, T)
        b_x: Tensor = alpha_x_eff * x_clean # (N, C, T)
        return scan_fn(a_x, b_x) # (N, C, T)

    if skip_grad and n_loops > 1:
        with torch.no_grad():
            for _ in range(n_loops - 1):
                x_d = _fixed_point_step(x_d)
        x_d = _fixed_point_step(x_d)
    else:
        for _ in range(n_loops):
            x_d = _fixed_point_step(x_d)

    return x_d