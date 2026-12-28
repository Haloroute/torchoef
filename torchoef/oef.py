import torch

import torch.nn as nn
import torch.nn.functional as F

from collections.abc import Callable
from functools import partial
from torch import Tensor
from typing import Literal

from .utils import _load_loop_fn, _load_scan_fn


def _one_euro_filter_exact_fn(
    signal: Tensor, # (N, C, T)
    mask: Tensor, # (N, T) or (N, C, T)
    timeline: Tensor, # (N, T)
    f_min: Tensor, # (C,)
    beta: Tensor, # (C,)
    f_d: Tensor, # (C,)
    *,
    eps: float = 1e-6,
    loop_fn: Callable[..., Tensor],
) -> Tensor:
    """Calculate the exact One-Euro filter value sequentially across time.

    Args:
        signal (Tensor):
            Tensor contains input signal to be filtered. Shape (N, C, T).
        mask (Tensor):
            Tensor that masks the frame that don't need to be filtered (like padding values). 1 means valid, 0 means masking. Shape (N, T) or (N, C, T).
        timeline (Tensor):
            Tensor contains the timepoint of each frame. Must be in ascending order. Shape (N, T).
        f_min (Tensor):
            Tensor contains the f_min parameter (per-channel). Must be greater than 0. Shape (C,).
        beta (Tensor):
            Tensor contains the beta parameter (per-channel). Must be greater than or equal to 0. Shape (C,).
        f_d (Tensor):
            Tensor contains the f_d parameter (per-channel). Must be greater than 0. Shape (C,).
        eps (float):
            Small constant to avoid division by zero. Defaults to 1e-6.
        loop_fn (Callable[..., Tensor]):
            Backend recurrence loop function.

    Returns:
        Tensor:
            Returned value. Shape (N, C, T).
    """
    # Step 1: Assert the arguments
    N, C, T = signal.shape
    assert eps > 0, 'The eps argument must be greater than 0.'
    assert callable(loop_fn), 'loop_fn must be callable.'
    assert mask.shape in ((N, T), (N, C, T)), (
        f'The mask shape must be (N, T) or (N, C, T), got {tuple(mask.shape)}.'
    )
    if T == 0:
        return signal.clone()

    # Step 2: Expand mask/timeline and classify frame states
    mask = mask.bool() # (N, T) or (N, C, T)
    if mask.ndim == 2:
        mask = mask.unsqueeze(1) # (N, 1, T)
    timeline = timeline.unsqueeze(1) # (N, 1, T)
    f_min = f_min.to(signal.dtype) # (C,)
    beta = beta.to(signal.dtype) # (C,)
    f_d = f_d.unsqueeze(0).unsqueeze(-1) # (1, C, 1)
    eps_t = torch.tensor(eps, device=signal.device, dtype=signal.dtype)

    c_cum: Tensor = torch.cumsum(mask, dim=-1) # (N, 1, T) or (N, C, T)
    i_first: Tensor = torch.logical_and(mask, c_cum == 1) # (N, 1, T) or (N, C, T)
    i_update: Tensor = torch.gt(mask, i_first) # (N, 1, T) or (N, C, T)

    # Step 3: Precompute cleaned signal, delta_t, and derivative filter coefficient
    x_clean: Tensor = torch.where(mask, signal, 0) # (N, C, T)
    idx: Tensor = torch.arange(T, device=signal.device).view(1, 1, T)
    last_valid_idx: Tensor = torch.cummax(torch.where(mask, idx, 0), dim=-1).values
    prev_valid_idx: Tensor = F.pad(last_valid_idx[:, :, :-1], (1, 0))
    t_prev: Tensor = timeline.expand_as(prev_valid_idx).gather(-1, prev_valid_idx)
    delta_t: Tensor = torch.where(i_update, (timeline - t_prev).clamp_min(eps_t), eps_t).to(signal.dtype) # (N, 1, T) or (N, C, T)

    two_pi_dt: Tensor = 2 * torch.pi * delta_t # (N, 1, T) or (N, C, T)
    u_d: Tensor = f_d * two_pi_dt # (N, C, T)
    alpha_d: Tensor = (u_d / (1 + u_d)).to(signal.dtype) # (N, C, T)

    # Step 4: Run exact sequential recurrence over time
    return loop_fn(x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps)


def _one_euro_filter_approx_fn(
    signal: Tensor, # (N, C, T)
    mask: Tensor, # (N, T) or (N, C, T)
    timeline: Tensor, # (N, T)
    f_min: Tensor, # (C,)
    beta: Tensor, # (C,)
    f_d: Tensor, # (C,)
    *,
    eps: float = 1e-6,
    n_loops: int = 4,
    skip_grad: bool = False,
    scan_fn: Callable[[Tensor, Tensor], Tensor],
) -> Tensor:
    """Calculate the approximate One-Euro filter value in parallel, using fixed-point algorithm and accelerated scan.

    Args:
        signal (Tensor):
            Tensor contains input signal to be filtered. Shape (N, C, T).
        mask (Tensor):
            Tensor that masks the frame that don't need to be filtered (like padding values). 1 means valid, 0 means masking. Shape (N, T) or (N, C, T).
        timeline (Tensor):
            Tensor contains the timepoint of each frame. Must be in ascending order. Shape (N, T).
        f_min (Tensor):
            Tensor contains the f_min parameter (per-channel). Must be greater than 0. Shape (C,).
        beta (Tensor):
            Tensor contains the beta parameter (per-channel). Must be greater than or equal to 0. Shape (C,).
        f_d (Tensor):
            Tensor contains the f_d parameter (per-channel). Must be greater than 0. Shape (C,).
        eps (float):
            Small constant to avoid division by zero. Defaults to 1e-6.
        n_loops (int):
            Number of loops to calculate the approximate value. Must be greater than 0. Defaults to 4.
        skip_grad (bool):
            Skip the gradient calculation for all loops, except the last one. Defaults to False.
        scan_fn (Callable[[Tensor, Tensor], Tensor]):
            First-order parallel associative scan function solving `x_t = a_t * x_{t-1} + b_t`.

    Returns:
        Tensor:
            Returned value. Shape (N, C, T).
    """
    # Step 1: Assert the arguments
    N, C, T = signal.shape
    assert n_loops > 0, 'The number of loops must be at least 1.'
    assert callable(scan_fn), 'scan_fn must be callable.'
    assert mask.shape in ((N, T), (N, C, T)), (
        f'The mask shape must be (N, T) or (N, C, T), got {tuple(mask.shape)}.'
    )

    # Step 2: Expand mask/timeline and classify frame states
    mask = mask.bool() # (N, T) or (N, C, T)
    if mask.ndim == 2:
        mask = mask.unsqueeze(1) # (N, 1, T)
    timeline = timeline.unsqueeze(1) # (N, 1, T)
    f_min = f_min.unsqueeze(0).unsqueeze(-1) # (1, C, 1)
    beta = beta.unsqueeze(0).unsqueeze(-1) # (1, C, 1)
    f_d = f_d.unsqueeze(0).unsqueeze(-1) # (1, C, 1)
    eps = torch.tensor(eps, device=signal.device, dtype=signal.dtype)

    c_cum: Tensor = torch.cumsum(mask, dim=-1) # (N, 1, T) or (N, C, T)
    i_first: Tensor = torch.logical_and(mask, c_cum == 1) # (N, 1, T) or (N, C, T)
    i_update: Tensor = torch.gt(mask, i_first) # (N, 1, T) or (N, C, T). Equivalent to torch.logical_and(mask, ~i_first)

    # Step 3: Forward-fill last valid timestamps/signals and compute delta_t
    r_mask: Tensor = ~mask # (N, 1, T) or (N, C, T)
    x_clean: Tensor = torch.where(mask, signal, 0) # (N, C, T)
    t_ff: Tensor = scan_fn(r_mask.to(timeline.dtype), torch.where(mask, timeline, 0)) # (N, 1, T) or (N, C, T)
    x_d: Tensor = scan_fn(r_mask.to(signal.dtype).expand(-1, C, -1), x_clean) # (N, C, T)

    t_ff_prev: Tensor = F.pad(t_ff[:, :, :-1], (1, 0)) # (N, 1, T) or (N, C, T)
    delta_t: Tensor = torch.where(i_update, (timeline - t_ff_prev).clamp_min(eps), eps) # (N, 1, T) or (N, C, T)

    # Step 4: Compute derivative filter coefficients
    two_pi_dt: Tensor = 2 * torch.pi * delta_t # (N, 1, T) or (N, C, T)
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


class OneEuroFilter(nn.Module):
    """nn.Module wrapper around the One-Euro filter with user-provided per-channel parameters (`f_min`, `beta`, `f_d`)."""
    def __init__(
        self,
        eps: float = 1e-6,
        n_loops: int = 4,
        skip_grad: bool = False,
        backend: Literal["torch", "cuda", "triton"] = "torch",
        mode: Literal["exact", "approx"] = "exact"
    ):
        """Initialize the OneEuroFilter.

        Args:
            eps (float):
                Small constant to avoid division by zero. Must be greater than 0. Defaults to 1e-6.
            n_loops (int):
                Number of loops to calculate the approximate value. Must be greater than 0. Defaults to 4.
            skip_grad (bool):
                Skip the gradient calculation for all loops, except the last one. Defaults to False.
            backend (str):
                Backend to use ('torch', 'cuda', or 'triton'). Defaults to 'torch'.
            mode (str):
                Algorithm mode to use ('exact' or 'approx'). Defaults to 'exact'.
        """
        super().__init__()

        # Assert the arguments
        assert eps > 0, 'The eps argument must be greater than 0.'
        assert n_loops > 0, 'The number of loops must be at least 1.'
        assert backend in ["torch", "cuda", "triton"], 'The backend argument must be in ["torch", "cuda", "triton"].'
        assert mode in ["exact", "approx"], 'The mode argument must be in ["exact", "approx"].'

        # Import the arguments
        self.eps = eps
        self.n_loops = n_loops
        self.skip_grad = skip_grad
        self.backend = backend
        self.mode = mode
        if mode == "exact":
            self._kernel_fn = _load_loop_fn(backend)
            self.oef_fn = partial(
                _one_euro_filter_exact_fn,
                eps=eps,
                loop_fn=self._kernel_fn,
            )
        else:
            self._kernel_fn = _load_scan_fn(backend)
            self.oef_fn = partial(
                _one_euro_filter_approx_fn,
                eps=eps,
                n_loops=n_loops,
                skip_grad=skip_grad,
                scan_fn=self._kernel_fn,
            )

    def forward(
        self,
        signal: Tensor, # (N, C, T)
        mask: Tensor, # (N, T) or (N, C, T)
        timeline: Tensor, # (N, T)
        f_min: Tensor, # (C,)
        beta: Tensor, # (C,)
        f_d: Tensor # (C,)
    ) -> Tensor:
        """Apply the One-Euro filter to the input signal.

        Args:
            signal (Tensor):
                Tensor contains input signal to be filtered. Shape (N, C, T).
            mask (Tensor):
                Tensor that masks the frame that don't need to be filtered (like padding values). 1 means valid, 0 means masking. Shape (N, T) or (N, C, T).
            timeline (Tensor):
                Tensor contains the timepoint of each frame. Must be in ascending order. Shape (N, T).
            f_min (Tensor):
                Tensor contains the f_min parameter (per-channel). Must be greater than 0. Shape (C,).
            beta (Tensor):
                Tensor contains the beta parameter (per-channel). Must be greater than or equal to 0. Shape (C,).
            f_d (Tensor):
                Tensor contains the f_d parameter (per-channel). Must be greater than 0. Shape (C,).

        Returns:
            Tensor:
                Filtered signal tensor. Shape (N, C, T).
        """
        return self.oef_fn(signal, mask, timeline, f_min, beta, f_d)


class OneEuroFilterModule(nn.Module):
    """Learnable nn.Module that calculates the One-Euro filter using either the exact sequential algorithm or the parallel fixed-point approximation.

    Maintains unconstrained per-channel learnable parameters (`f_min`, `beta`, `f_d`) transformed via softplus during the forward pass to satisfy the One-Euro filter domain constraints.
    """
    def __init__(
        self,
        n_channels: int,
        eps: float = 1e-6,
        n_loops: int = 4,
        skip_grad: bool = False,
        backend: Literal["torch", "cuda", "triton"] = "torch",
        mode: Literal["exact", "approx"] = "exact"
    ):
        """Initialize the OneEuroFilterModule.

        Args:
            n_channels (int):
                Number of channels in the input signal. Must be greater than 0.
            eps (float):
                Small constant to avoid division by zero and keep `f_min` and `f_d` strictly positive. Must be greater than 0. Defaults to 1e-6.
            n_loops (int):
                Number of loops to calculate the approximate value. Must be greater than 0. Defaults to 4.
            skip_grad (bool):
                Skip the gradient calculation for all loops, except the last one. Defaults to False.
            backend (str):
                Backend to use ('torch', 'cuda', or 'triton'). Defaults to 'torch'.
            mode (str):
                Algorithm mode to use ('exact' or 'approx'). Defaults to 'exact'.
        """
        super().__init__()

        # Assert the arguments
        assert eps > 0, 'The eps argument must be greater than 0.'
        assert n_channels > 0, 'The number of channels must be at least 1.'
        assert n_loops > 0, 'The number of loops must be at least 1.'
        assert backend in ["torch", "cuda", "triton"], 'The backend argument must be in ["torch", "cuda", "triton"].'
        assert mode in ["exact", "approx"], 'The mode argument must be in ["exact", "approx"].'

        # Import the arguments
        self.eps = eps
        self.n_channels = n_channels
        self.n_loops = n_loops
        self.backend = backend
        self.skip_grad = skip_grad
        self.mode = mode
        if mode == "exact":
            self._kernel_fn = _load_loop_fn(backend)
            self.oef_fn = partial(
                _one_euro_filter_exact_fn,
                eps=eps,
                loop_fn=self._kernel_fn,
            )
        else:
            self._kernel_fn = _load_scan_fn(backend)
            self.oef_fn = partial(
                _one_euro_filter_approx_fn,
                eps=eps,
                n_loops=n_loops,
                skip_grad=skip_grad,
                scan_fn=self._kernel_fn,
            )

        # Initialize the One-Euro filter parameters
        self.f_min = nn.Parameter(torch.zeros(n_channels))
        self.beta = nn.Parameter(torch.zeros(n_channels))
        self.f_d = nn.Parameter(torch.zeros(n_channels))

    def forward(
        self,
        signal: Tensor,
        mask: Tensor,
        timeline: Tensor
    ) -> Tensor:
        """Apply the One-Euro filter to the input signal.

        Args:
            signal (Tensor):
                Tensor contains input signal to be filtered. Shape (N, C, T).
            mask (Tensor):
                Tensor that masks the frame that don't need to be filtered (like padding values). 1 means valid, 0 means masking. Shape (N, T) or (N, C, T).
            timeline (Tensor):
                Tensor contains the timepoint of each frame. Must be in ascending order. Shape (N, T).

        Returns:
            Tensor:
                Filtered signal tensor. Shape (N, C, T).
        """
        # Step 1: Apply the softplus function to the One-Euro filter parameters
        f_min = F.softplus(self.f_min) + self.eps
        beta = F.softplus(self.beta)
        f_d = F.softplus(self.f_d) + self.eps

        # Step 2: Compute the One-Euro filter output using the softplus-transformed parameters
        return self.oef_fn(signal, mask, timeline, f_min, beta, f_d)
