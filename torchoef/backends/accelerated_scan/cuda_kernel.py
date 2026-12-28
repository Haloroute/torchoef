import torch

from ... import _C  # noqa: F401
from torch import Tensor
from torch.library import register_autograd, register_fake


warp_forward = torch.ops.accelerated_scan.warp_forward
warp_backward = torch.ops.accelerated_scan.warp_backward

@register_fake("accelerated_scan::warp_forward")
def _(gates: Tensor, tokens: Tensor) -> Tensor:
    torch._check(gates.ndim == 3); torch._check(tokens.ndim == 3)
    torch._check(gates.shape == tokens.shape)
    torch._check(gates.device == tokens.device)
    torch._check(gates.is_cuda); torch._check(tokens.is_cuda)
    torch._check(gates.dtype == tokens.dtype)
    torch._check(gates.dtype in (torch.float16, torch.bfloat16, torch.float32))

    return torch.empty_like(tokens, memory_format=torch.contiguous_format)

@register_fake("accelerated_scan::warp_backward")
def _(states: Tensor, gates: Tensor, grad_output: Tensor) -> tuple[Tensor, Tensor]:
    torch._check(states.ndim == 3); torch._check(gates.ndim == 3); torch._check(grad_output.ndim == 3)
    torch._check(states.shape == gates.shape); torch._check(states.shape == grad_output.shape)
    torch._check(states.device == gates.device); torch._check(states.device == grad_output.device)
    torch._check(states.is_cuda); torch._check(gates.is_cuda); torch._check(grad_output.is_cuda)
    torch._check(states.dtype == gates.dtype); torch._check(states.dtype == grad_output.dtype)
    torch._check(states.dtype in (torch.float16, torch.bfloat16, torch.float32))

    return (
        torch.empty_like(gates, memory_format=torch.contiguous_format),
        torch.empty_like(states, memory_format=torch.contiguous_format),
    )

def _setup_context(ctx, inputs, output):
    gates, _tokens = inputs
    ctx.save_for_backward(output, gates)

def _backward(ctx, grad_output):
    states, gates = ctx.saved_tensors
    return warp_backward(states, gates, grad_output)

register_autograd("accelerated_scan::warp_forward", _backward, setup_context=_setup_context)


def scan(gates: Tensor, tokens: Tensor) -> Tensor:
    """Solve a first-order recurrence relation:

    .. math::
        x_t = a_t x_{t-1} + b_t

    where :math:`a_t` ("gates") and :math:`b_t` ("tokens") are sequences of vectors.

    Arguments:
        gates (torch.Tensor): shape (B, C, T), must be contiguous. T can be any length.
        tokens (torch.Tensor): shape (B, C, T), must be contiguous. T can be any length.

    Returns:
        (torch.Tensor): shape (B, C, T)
    """
    return warp_forward(gates, tokens)
