"""Plugs the kernels into Transformers as the experts implementation ``"moehotspot"``.

Transformers looks up the forward of every expert layer in a registry, next to its own
``grouped_mm`` and ``batched_mm``. ``patch(model)`` registers ours there and selects it.

Calls the kernels do not cover go to stock ``grouped_mm``, so the result is always the
stock arithmetic: more than ``max_rows`` rows (prefill, where stock is faster), more than
256 routes, non-BF16 or non-contiguous tensors, or a call that needs gradients.

That holds on Hopper and Blackwell GPUs. On others, such as A100 and L40S, stock has no single set of bits
to match (see ``stock_depends_on_rows``), so ours can differ from it in the last bits. Two things are different there:
calls of more than 256 routes run in pieces up to ``max_rows``, which is faster than stock's ``grouped_mm``, a call per expert; and
``patch_invariant`` makes the kernels take every size, so that a token's result does not depend on what is computed with it.
"""
import copy
import os

import torch
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS, _default_apply_gate

from . import kernels

NAME = "moehotspot"
MAX_ROWS = 128  # H200: above about this stock is as fast or faster (log sections 96-97). A100: ours is still 1.7x faster here,
# more rows were not timed (section 150)
MAX_ROWS_OF = {(8, 9): 64}  # by GPU capability where it is another number: L40S (log sections 148, 150)
EVERY_SIZE = "_moehotspot_every_size"  # set on the expert layers by patch_invariant where stock depends on the rows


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


def stock_depends_on_rows(device):
    """Whether stock's ``grouped_mm`` gives a token other bits when more tokens share its expert.

    PyTorch's kernel with fixed tiles exists for GPUs of capability 9.0 and 10.x only. Elsewhere grouped_mm calls
    cuBLAS once per expert, which picks its algorithm from the shape (aten/src/ATen/native/cuda/GroupedBlas.cpp).
    """
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] not in (9, 10)


def max_rows(device):
    """Calls of more rows than this go to stock."""
    return MAX_ROWS_OF.get(torch.cuda.get_device_capability(device), MAX_ROWS) if device.type == "cuda" else MAX_ROWS


def decode_can_be_recorded(model, batch):
    """Whether a CUDA graph can hold a decode step of ``batch`` sequences: where stock calls cuBLAS once per expert,
    its ``grouped_mm`` reads the expert counts on the CPU, which a graph cannot record."""
    modules = expert_modules(model)
    if not modules or not stock_depends_on_rows(modules[0].down_proj.device):
        return True
    chosen = model.get_experts_implementation().values()
    if NAME in chosen:
        return getattr(modules[0], EVERY_SIZE, False) or batch <= max_rows(modules[0].down_proj.device)
    return "grouped_mm" not in chosen


def _needs_grad(experts, hidden_states, top_k_weights):
    return torch.is_grad_enabled() and (
        hidden_states.requires_grad or top_k_weights.requires_grad
        or experts.gate_up_proj.requires_grad or experts.down_proj.requires_grad)


def _kernels(x, ids, gates, gate_up, down):
    rows, top_k = ids.shape
    small = rows <= kernels.SMALL_TC_MAX_ROWS and kernels.atomic_combine_is_exact(top_k, gates)
    run = kernels.small_tc_fused_moe if small else kernels.fused_small_moe
    out, _ = run(x, ids, gates, gate_up, down, top_k)
    return out.to(x.dtype)


def _in_pieces(self, hidden_states, top_k_index, top_k_weights):
    """The kernels for any number of rows, in pieces they can take. Gradients are those of stock's formula."""
    from .invariant import _run
    piece = min(MAX_ROWS, kernels.MAX_FUSED_ROUTES // top_k_index.shape[1])

    def exact(x, gates, gate_up, down):
        return torch.cat([_kernels(x[i:i + piece], top_k_index[i:i + piece], gates[i:i + piece], gate_up, down)
                          for i in range(0, len(x), piece)])

    def stock(x, gates, gate_up, down):
        module = copy.copy(self)
        module._parameters = {**self._parameters, "gate_up_proj": gate_up, "down_proj": down}
        return ALL_EXPERTS_FUNCTIONS["grouped_mm"](module, x, top_k_index, gates)

    return _run(exact, stock, hidden_states, top_k_weights, self.gate_up_proj, self.down_proj)


def experts_forward(self, hidden_states, top_k_index, top_k_weights):
    rows, top_k = top_k_index.shape
    on_gpu = hidden_states.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"
    # The kernels index plain contiguous tensors; anything else gets stock's arithmetic.
    possible = (rows > 0 and on_gpu and hidden_states.dtype == torch.bfloat16 and top_k <= kernels.MAX_FUSED_ROUTES
                and hidden_states.is_contiguous() and self.gate_up_proj.is_contiguous() and self.down_proj.is_contiguous())
    if possible and getattr(self, EVERY_SIZE, False):
        return _in_pieces(self, hidden_states, top_k_index, top_k_weights)
    if possible and rows <= max_rows(hidden_states.device) and not _needs_grad(self, hidden_states, top_k_weights):
        if rows * top_k <= kernels.MAX_FUSED_ROUTES:
            return _kernels(hidden_states, top_k_index, top_k_weights, self.gate_up_proj, self.down_proj)
        if stock_depends_on_rows(hidden_states.device):
            return _in_pieces(self, hidden_states, top_k_index, top_k_weights)
    return ALL_EXPERTS_FUNCTIONS["grouped_mm"](self, hidden_states, top_k_index, top_k_weights)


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
    elif "_moehotspot_experts" in model.__dict__:  # patch_invariant chose the kernels; now they stay after it as well
        model._moehotspot_previous = model.__dict__.pop("_moehotspot_experts")
    model.set_experts_implementation(NAME)
    return model


def unpatch(model):
    """Restore the experts implementation that was active before ``patch``; where ``patch_invariant`` needs the kernels
    (``EVERY_SIZE``), they stay until ``unpatch_invariant``."""
    previous = model.__dict__.pop("_moehotspot_previous", None)
    if previous is not None and any(getattr(module, EVERY_SIZE, False) for module in expert_modules(model)):
        model._moehotspot_experts = previous
    elif previous is not None:
        model.set_experts_implementation(previous)
    return model
