import torch

from torch import Tensor


def exact_loop(
    x_clean: Tensor,   # (N, C, T)
    i_first: Tensor,   # (N, 1, T) or (N, C, T)
    i_update: Tensor,  # (N, 1, T) or (N, C, T)
    delta_t: Tensor,   # (N, 1, T) or (N, C, T)
    alpha_d: Tensor,   # (N, C, T)
    f_min: Tensor,     # (C,)
    beta: Tensor,      # (C,)
    eps: float,
) -> Tensor:
    """Solve the exact sequential One-Euro filter recurrence in pure PyTorch.

    Args:
        x_clean (Tensor): Masked-to-zero input signal. Shape ``(N, C, T)``.
        i_first (Tensor): Boolean mask of first valid frame per sequence/channel.
            Shape ``(N, 1, T)`` or ``(N, C, T)``.
        i_update (Tensor): Boolean mask of subsequent valid frames.
            Shape ``(N, 1, T)`` or ``(N, C, T)``.
        delta_t (Tensor): Clamped time step between consecutive valid frames.
            Shape ``(N, 1, T)`` or ``(N, C, T)``, same float dtype as ``x_clean``.
        alpha_d (Tensor): Precomputed derivative smoothing factor.
            Shape ``(N, C, T)``, same float dtype as ``x_clean``.
        f_min (Tensor): Minimum cutoff frequency per channel. Shape ``(C,)``.
        beta (Tensor): Speed coefficient per channel. Shape ``(C,)``.
        eps (float): Positive epsilon used in ``torch.hypot(v_hat, eps)``.

    Returns:
        Tensor: Filtered signal tensor of shape ``(N, C, T)``, same dtype as ``x_clean``.
    """
    N, C, T = x_clean.shape
    if T == 0:
        return x_clean.clone()

    dt_safe: Tensor = torch.where(i_update, delta_t, 1)
    two_pi_dt: Tensor = 2 * torch.pi * delta_t
    f_min_2d: Tensor = f_min.unsqueeze(0)
    beta_2d: Tensor = beta.unsqueeze(0)
    eps_t: Tensor = torch.tensor(eps, device=x_clean.device, dtype=x_clean.dtype)

    x_hat: Tensor = torch.zeros((N, C), device=x_clean.device, dtype=x_clean.dtype)
    v_hat: Tensor = torch.zeros((N, C), device=x_clean.device, dtype=x_clean.dtype)
    outputs: list[Tensor] = []

    for x_t, first_t, update_t, dt_t, two_pi_dt_t, alpha_d_t in zip(
        x_clean.unbind(dim=-1),
        i_first.unbind(dim=-1),
        i_update.unbind(dim=-1),
        dt_safe.unbind(dim=-1),
        two_pi_dt.unbind(dim=-1),
        alpha_d.unbind(dim=-1),
    ):
        v_raw: Tensor = (x_t - x_hat) / dt_t
        v_hat_upd: Tensor = alpha_d_t * v_raw + (1 - alpha_d_t) * v_hat
        v_hat = torch.where(update_t, v_hat_upd, v_hat)

        f_c: Tensor = f_min_2d + beta_2d * torch.hypot(v_hat, eps_t)
        u_x: Tensor = f_c * two_pi_dt_t
        alpha_x: Tensor = u_x / (1 + u_x)
        x_hat_upd: Tensor = alpha_x * x_t + (1 - alpha_x) * x_hat
        x_hat = torch.where(first_t, x_t, torch.where(update_t, x_hat_upd, x_hat))
        outputs.append(x_hat)

    return torch.stack(outputs, dim=-1)
