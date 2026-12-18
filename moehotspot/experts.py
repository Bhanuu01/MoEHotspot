"""Plugs the kernels into Transformers as the experts implementation ``"moehotspot"``.

Transformers looks up the forward of every expert layer in a registry, next to its own
``grouped_mm`` and ``batched_mm``. ``patch(model)`` registers ours there and selects it.

Calls the kernels do not cover go to stock ``grouped_mm``, so the result is always the
stock arithmetic: more than ``MAX_ROWS`` rows (prefill, where stock is faster), more than
256 routes, non-BF16 or non-contiguous tensors, or a call that needs gradients.
"""
import os

import torch
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS, _default_apply_gate

from . import kernels

NAME = "moehotspot"
MAX_ROWS = 128  # above this stock is as fast or faster on H200 (log sections 96-97)


def unsupported_reason(experts):
    """Why this expert module cannot use the kernels, or None if it can."""
    if not getattr(experts, "has_gate", False) or not hasattr(experts, "gate_up_proj"):
        return "experts without a gate projection"
    if experts.has_bias:
        return "expert biases"
    if experts.has_post_expert_norm:
        return "a norm after each expert"
    if experts.is_transposed or not experts.is_concatenated:
        return "a different weight layout"
    if experts._is_expert_parallel:
        return "expert parallelism"
    if type(experts)._apply_gate is not _default_apply_gate:
        return "a custom gate function"
    if getattr(experts.config, "hidden_act", None) != "silu":
        return f"activation {getattr(experts.config, 'hidden_act', None)!r} (only silu)"
    if experts.gate_up_proj.dtype != torch.bfloat16 or experts.down_proj.dtype != torch.bfloat16:
        return f"weights in {experts.gate_up_proj.dtype} (only bfloat16)"
    if max(experts.gate_up_proj.numel(), experts.down_proj.numel()) > 2**31 - 1:
        return "weights too large for 32-bit offsets"
    return None


def _needs_grad(experts, hidden_states, top_k_weights):
    return torch.is_grad_enabled() and (
        hidden_states.requires_grad or top_k_weights.requires_grad
        or experts.gate_up_proj.requires_grad or experts.down_proj.requires_grad)


def experts_forward(self, hidden_states, top_k_index, top_k_weights):
    rows, top_k = top_k_index.shape
    on_gpu = hidden_states.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"
    # The kernels index plain contiguous tensors; anything else gets stock's arithmetic.
    if (rows == 0 or rows > MAX_ROWS or rows * top_k > kernels.MAX_FUSED_ROUTES or not on_gpu
            or hidden_states.dtype != torch.bfloat16
            or not (hidden_states.is_contiguous() and self.gate_up_proj.is_contiguous()
                    and self.down_proj.is_contiguous())
            or _needs_grad(self, hidden_states, top_k_weights)):
        return ALL_EXPERTS_FUNCTIONS["grouped_mm"](self, hidden_states, top_k_index, top_k_weights)
    small = rows <= kernels.SMALL_TC_MAX_ROWS and kernels.atomic_combine_is_exact(top_k, top_k_weights)
    run = kernels.small_tc_fused_moe if small else kernels.fused_small_moe
    out, _ = run(hidden_states, top_k_index, top_k_weights, self.gate_up_proj, self.down_proj, top_k)
    return out.to(hidden_states.dtype)


def register():
    """Make ``experts_implementation="moehotspot"`` a valid choice in Transformers."""
    ALL_EXPERTS_FUNCTIONS.register(NAME, experts_forward)


def expert_modules(model):
    return [module for module in model.modules()
            if hasattr(module, "down_proj") and hasattr(module, "_is_expert_parallel")]


def patch(model):
    """Switch every expert layer of ``model`` to the kernels. Undo with ``unpatch``."""
    modules = expert_modules(model)
    if not modules:
        raise ValueError(f"{type(model).__name__} has no Transformers expert layers to replace")
    for module in modules:
        reason = unsupported_reason(module)
        if reason:
            raise ValueError(f"{type(module).__name__} is not supported: {reason}")
    register()
    previous = model.get_experts_implementation()
    if NAME not in previous.values():
        model._moehotspot_previous = previous
    model.set_experts_implementation(NAME)
    return model


def unpatch(model):
    """Restore the experts implementation that was active before ``patch``."""
    previous = model.__dict__.pop("_moehotspot_previous", None)
    if previous is not None:
        model.set_experts_implementation(previous)
    return model
