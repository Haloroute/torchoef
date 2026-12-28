import torch

from ... import _C  # noqa: F401
from torch import Tensor
from torch.library import register_autograd, register_fake


exact_loop_cuda_forward = torch.ops.torchoef.exact_loop_cuda_forward
exact_loop_cuda_forward_infer = torch.ops.torchoef.exact_loop_cuda_forward_infer
exact_loop_cuda_backward = torch.ops.torchoef.exact_loop_cuda_backward

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _check_common_fake(
    x_clean: Tensor,
    i_first: Tensor,
    i_update: Tensor,
    delta_t: Tensor,
    alpha_d: Tensor,
    f_min: Tensor,
    beta: Tensor,
    eps: float,
) -> tuple[int, int, int, torch.dtype]:
    torch._check(eps > 0)
    torch._check(x_clean.ndim == 3)
    torch._check(i_first.ndim == 3)
    torch._check(i_update.ndim == 3)
    torch._check(delta_t.ndim == 3)
    torch._check(alpha_d.ndim == 3)
    torch._check(f_min.ndim == 1)
    torch._check(beta.ndim == 1)

    N, C, T = x_clean.shape
    torch._check(alpha_d.shape == (N, C, T))
    torch._check(i_first.shape[0] == N and i_first.shape[1] in (1, C) and i_first.shape[2] == T)
    torch._check(i_update.shape[0] == N and i_update.shape[1] in (1, C) and i_update.shape[2] == T)
    torch._check(delta_t.shape[0] == N and delta_t.shape[1] in (1, C) and delta_t.shape[2] == T)
    torch._check(f_min.shape == (C,))
    torch._check(beta.shape == (C,))

    torch._check(x_clean.is_cuda)
    torch._check(i_first.device == x_clean.device)
    torch._check(i_update.device == x_clean.device)
    torch._check(delta_t.device == x_clean.device)
    torch._check(alpha_d.device == x_clean.device)
    torch._check(f_min.device == x_clean.device)
    torch._check(beta.device == x_clean.device)

    torch._check(x_clean.dtype in _SUPPORTED_DTYPES)
    torch._check(i_first.dtype == torch.bool)
    torch._check(i_update.dtype == torch.bool)
    torch._check(delta_t.dtype == x_clean.dtype)
    torch._check(alpha_d.dtype == x_clean.dtype)
    torch._check(f_min.dtype == x_clean.dtype)
    torch._check(beta.dtype == x_clean.dtype)

    acc_dtype = torch.float64 if x_clean.dtype == torch.float64 else torch.float32
    return N, C, T, acc_dtype


@register_fake("torchoef::exact_loop_cuda_forward")
def _(
    x_clean: Tensor,
    i_first: Tensor,
    i_update: Tensor,
    delta_t: Tensor,
    alpha_d: Tensor,
    f_min: Tensor,
    beta: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor]:
    N, C, T, acc_dtype = _check_common_fake(
        x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps
    )
    return (
        torch.empty_like(x_clean, memory_format=torch.contiguous_format),
        torch.empty((N, C, T), device=x_clean.device, dtype=acc_dtype),
    )


@register_fake("torchoef::exact_loop_cuda_forward_infer")
def _(
    x_clean: Tensor,
    i_first: Tensor,
    i_update: Tensor,
    delta_t: Tensor,
    alpha_d: Tensor,
    f_min: Tensor,
    beta: Tensor,
    eps: float,
) -> Tensor:
    _check_common_fake(
        x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps
    )
    return torch.empty_like(x_clean, memory_format=torch.contiguous_format)


@register_fake("torchoef::exact_loop_cuda_backward")
def _(
    x_clean: Tensor,
    i_first: Tensor,
    i_update: Tensor,
    delta_t: Tensor,
    alpha_d: Tensor,
    f_min: Tensor,
    beta: Tensor,
    x_hat_out: Tensor,
    v_hat_out: Tensor,
    grad_output: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    N, C, T, acc_dtype = _check_common_fake(
        x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps
    )
    torch._check(x_hat_out.shape == (N, C, T) and x_hat_out.dtype == x_clean.dtype and x_hat_out.device == x_clean.device)
    torch._check(v_hat_out.shape == (N, C, T) and v_hat_out.dtype == acc_dtype and v_hat_out.device == x_clean.device)
    torch._check(grad_output.shape == (N, C, T) and grad_output.dtype == x_clean.dtype and grad_output.device == x_clean.device)

    return (
        torch.empty_like(x_clean, memory_format=torch.contiguous_format),
        torch.empty_like(alpha_d, memory_format=torch.contiguous_format),
        torch.empty((N, C), device=x_clean.device, dtype=acc_dtype),
        torch.empty((N, C), device=x_clean.device, dtype=acc_dtype),
    )


def _setup_context(ctx, inputs, output):
    x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, eps = inputs
    x_hat_out, v_hat_out = output
    ctx.save_for_backward(
        x_clean, i_first, i_update, delta_t, alpha_d, f_min, beta, x_hat_out, v_hat_out
    )
    ctx.eps = eps


def _backward(ctx, grad_x_hat: Tensor | None, _grad_v_hat: Tensor | None):
    if grad_x_hat is None:
        return None, None, None, None, None, None, None, None

    (
        x_clean,
        i_first,
        i_update,
        delta_t,
        alpha_d,
        f_min,
        beta,
        x_hat_out,
        v_hat_out,
    ) = ctx.saved_tensors

    d_x_clean, d_alpha_d, d_f_min_nc, d_beta_nc = exact_loop_cuda_backward(
        x_clean,
        i_first,
        i_update,
        delta_t,
        alpha_d,
        f_min,
        beta,
        x_hat_out,
        v_hat_out,
        grad_x_hat,
        ctx.eps,
    )
    d_f_min = d_f_min_nc.sum(dim=0).to(dtype=f_min.dtype)
    d_beta = d_beta_nc.sum(dim=0).to(dtype=beta.dtype)
    return d_x_clean, None, None, None, d_alpha_d, d_f_min, d_beta, None


register_autograd(
    "torchoef::exact_loop_cuda_forward",
    _backward,
    setup_context=_setup_context,
)


def exact_loop(
    x_clean: Tensor,   # (N, C, T), CUDA, float16 | bfloat16 | float32 | float64
    i_first: Tensor,   # (N, 1, T) or (N, C, T), CUDA, bool
    i_update: Tensor,  # (N, 1, T) or (N, C, T), CUDA, bool
    delta_t: Tensor,   # (N, 1, T) or (N, C, T), CUDA, same dtype as x_clean
    alpha_d: Tensor,   # (N, C, T), CUDA, same dtype as x_clean
    f_min: Tensor,     # (C,), CUDA, same dtype as x_clean
    beta: Tensor,      # (C,), CUDA, same dtype as x_clean
    eps: float,
) -> Tensor:           # (N, C, T), CUDA, same dtype as x_clean
    """Solve the exact sequential One-Euro filter recurrence with fused CUDA C++ kernels.

    Args:
        x_clean (Tensor): Masked-to-zero input signal on CUDA. Shape ``(N, C, T)``.
        i_first (Tensor): Boolean mask of first valid frame per sequence/channel on CUDA.
            Shape ``(N, 1, T)`` or ``(N, C, T)``.
        i_update (Tensor): Boolean mask of subsequent valid frames on CUDA.
            Shape ``(N, 1, T)`` or ``(N, C, T)``.
        delta_t (Tensor): Clamped time step between consecutive valid frames on CUDA.
            Shape ``(N, 1, T)`` or ``(N, C, T)``, same float dtype as ``x_clean``.
        alpha_d (Tensor): Precomputed derivative smoothing factor on CUDA.
            Shape ``(N, C, T)``, same float dtype as ``x_clean``.
        f_min (Tensor): Minimum cutoff frequency per channel on CUDA. Shape ``(C,)``.
        beta (Tensor): Speed coefficient per channel on CUDA. Shape ``(C,)``.
        eps (float): Positive epsilon used in ``hypot(v_hat, eps)``.

    Returns:
        Tensor: Filtered signal tensor of shape ``(N, C, T)``, same dtype as ``x_clean``.
    """
    needs_grad = torch.is_grad_enabled() and (
        x_clean.requires_grad
        or alpha_d.requires_grad
        or f_min.requires_grad
        or beta.requires_grad
    )
    if not needs_grad:
        return exact_loop_cuda_forward_infer(
            x_clean,
            i_first,
            i_update,
            delta_t,
            alpha_d,
            f_min,
            beta,
            float(eps),
        )
    x_hat_out, _v_hat_out = exact_loop_cuda_forward(
        x_clean,
        i_first,
        i_update,
        delta_t,
        alpha_d,
        f_min,
        beta,
        float(eps),
    )
    return x_hat_out
