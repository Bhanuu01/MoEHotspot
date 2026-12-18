"""A forward whose result for a token does not depend on what is computed with it.

A sampler decodes token by token; a trainer scores the same tokens in one pass. Stock kernels
round differently in the two cases because cuBLAS and the attention backends pick their algorithm
from the tensor shape, so log-probabilities and expert choices differ (log section 127).

``patch_invariant(model)`` replaces the shape-dependent operations:

* attention: each query row reads its keys in blocks of fixed size counted from the sequence's
  first real token, so the reductions are the same in decoding, in one pass, with left padding
  and with a static cache. Grouped key/value heads are indexed, never copied.
* dense projections, lm_head and the router's projection: a matmul with fixed tiles.
* experts: ``experts_implementation`` is left as it is. Stock ``grouped_mm`` and the kernels of
  ``moehotspot.patch`` use fixed tiles already.

Norms, rotary embeddings, activations and sums work on each token alone. Every row of a kernel
here goes through the same instructions whatever the other rows are, which is why equality is
expected; ``moe_invariant_check.py`` tests it on the real model.

With gradients enabled the forward values are the same and the backward pass is stock's.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.overrides import TorchFunctionMode
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

NAME = "moehotspot-invariant"
DENSE_LEAVES = ("q_proj", "k_proj", "v_proj", "o_proj", "lm_head")


# ---------------------------------------------------------------- kernels
@triton.jit
def linear_kernel(X, W, Out, M, N: tl.constexpr, K: tl.constexpr,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Out[M, N] = X[M, K] @ W[N, K].T, accumulated in FP32 over blocks of K, stored in Out's type."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for block in range(tl.cdiv(K, BLOCK_K)):
        k = block * BLOCK_K + ks
        a = tl.load(X + rows[:, None] * K + k[None, :], mask=(rows[:, None] < M) & (k[None, :] < K), other=0)
        b = tl.load(W + cols[None, :] * K + k[:, None], mask=(cols[None, :] < N) & (k[:, None] < K), other=0)
        acc += tl.dot(a, b)
    tl.store(Out + rows[:, None] * N + cols[None, :], acc.to(Out.dtype.element_ty),
             mask=(rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def attention_kernel(Q, Key, Value, Out, First, End, SCALE,
                     stride_qb, stride_qh, stride_ql, stride_kb, stride_kh, stride_kl,
                     LQ, HEADS: tl.constexpr, GROUPS: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
                     BLOCK_Q: tl.constexpr, BLOCK_KV: tl.constexpr):
    """Attention of query rows over keys [First[batch], End[batch, row]). Out is [B, LQ, HEADS, D].

    Keys come in blocks of BLOCK_KV counted from First, so the blocks of a row depend only on its
    own key range. A block past a row's end adds zeros and multiplies by exp(0) = 1, so sharing a
    tile with a longer row changes nothing.
    """
    batch = tl.program_id(1) // HEADS
    head = tl.program_id(1) % HEADS
    rows = tl.program_id(0) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    ds = tl.arange(0, BLOCK_D)
    in_rows = rows < LQ
    first = tl.load(First + batch)
    end = tl.load(End + batch * LQ + rows, mask=in_rows, other=0)
    last = tl.max(end, axis=0)
    q = tl.load(Q + batch * stride_qb + head * stride_qh + rows[:, None] * stride_ql + ds[None, :],
                mask=in_rows[:, None] & (ds[None, :] < D), other=0)
    kv_base = batch * stride_kb + (head // GROUPS) * stride_kh
    peak = tl.full((BLOCK_Q,), float("-inf"), tl.float32)
    total = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_Q, BLOCK_D), dtype=tl.float32)
    for start in range(first, last, BLOCK_KV):
        kv = start + tl.arange(0, BLOCK_KV)
        key = tl.load(Key + kv_base + kv[None, :] * stride_kl + ds[:, None],
                      mask=(kv[None, :] < last) & (ds[:, None] < D), other=0)
        seen = kv[None, :] < end[:, None]
        score = tl.where(seen, tl.dot(q, key) * SCALE, float("-inf"))
        new_peak = tl.maximum(peak, tl.max(score, axis=1))
        weight = tl.where(seen, tl.exp(score - new_peak[:, None]), 0.0)
        decay = tl.where(peak == float("-inf"), 0.0, tl.exp(peak - new_peak))
        value = tl.load(Value + kv_base + kv[:, None] * stride_kl + ds[None, :],
                        mask=(kv[:, None] < last) & (ds[None, :] < D), other=0)
        total = total * decay + tl.sum(weight, axis=1)
        acc = acc * decay[:, None] + tl.dot(weight.to(value.dtype), value)
        peak = new_peak
    out = tl.where(total[:, None] > 0, acc / total[:, None], 0.0)
    tl.store(Out + ((batch * LQ + rows[:, None]) * HEADS + head) * D + ds[None, :], out.to(Out.dtype.element_ty),
             mask=in_rows[:, None] & (ds[None, :] < D))


def _power_of_two(n, low):
    return max(low, 1 << (n - 1).bit_length())


def _check_offsets(*tensors):
    if max(t.numel() for t in tensors) > 2**31 - 1:
        raise ValueError("tensor too large for 32-bit offsets")


def linear(x, weight, block=(64, 128, 64)):
    """F.linear(x, weight) with fixed tiles."""
    rows = x.reshape(-1, x.shape[-1]).contiguous()
    out = torch.empty((rows.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    _check_offsets(rows, weight, out)
    if rows.shape[0]:
        grid = (triton.cdiv(rows.shape[0], block[0]), triton.cdiv(weight.shape[0], block[1]))
        linear_kernel[grid](rows, weight, out, rows.shape[0], weight.shape[0], rows.shape[1], *block)
    return out.view(*x.shape[:-1], weight.shape[0])


def attention(query, key, value, first, end, scale, block_q=64, block_kv=64):
    """query [B, H, LQ, D], key/value [B, H/groups, LK, D]. Returns [B, LQ, H, D]."""
    batch, heads, length, dim = query.shape
    if not (query.stride(3) == key.stride(3) == value.stride(3) == 1 and key.stride() == value.stride()):
        raise ValueError("query, key and value need contiguous heads, and key and value the same layout")
    _check_offsets(query, key)
    out = torch.empty((batch, length, heads, dim), dtype=query.dtype, device=query.device)
    attention_kernel[(triton.cdiv(length, block_q), batch * heads)](
        query, key, value, out, first, end, scale, *query.stride()[:3], *key.stride()[:3],
        length, heads, heads // key.shape[1], dim, _power_of_two(dim, 16), block_q, block_kv)
    return out


# ---------------------------------------------------------------- Transformers plug-in
class _StockBackward(torch.autograd.Function):
    """Runs ``exact`` forward and differentiates ``stock`` (the same function up to rounding)."""

    @staticmethod
    def forward(ctx, exact, stock, *inputs):
        ctx.stock = stock
        ctx.save_for_backward(*inputs)
        return exact(*inputs)

    @staticmethod
    def backward(ctx, grad):
        with torch.enable_grad():
            inputs = [x.detach().requires_grad_() for x in ctx.saved_tensors]
            return None, None, *torch.autograd.grad(ctx.stock(*inputs), inputs, grad)


def _run(exact, stock, *inputs):
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        return _StockBackward.apply(exact, stock, *inputs)
    return exact(*inputs)


def key_ranges(mask, length, key_length, batch, device):
    """Each query row's keys as [first, end): first [B] and end [B, LQ], from stock's mask.

    Without a mask the rules are stock SDPA's: one query sees every key, several are causal.
    """
    if mask is None:
        end = torch.arange(1, length + 1, device=device) if length > 1 else torch.tensor([key_length], device=device)
        return (torch.zeros(batch, dtype=torch.int32, device=device),
                end.to(torch.int32).expand(batch, length).contiguous())
    saved = getattr(mask, "_moehotspot_ranges", None)  # every layer gets the same mask
    if saved is None:
        seen = mask[:, 0].expand(batch, -1, -1)
        end = (seen * torch.arange(1, key_length + 1, device=device)).amax(-1).to(torch.int32)
        first = seen[:, -1].int().argmax(-1).to(torch.int32)
        saved = first, end.contiguous()
        mask._moehotspot_ranges = saved
    return saved


def invariant_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    if dropout or kwargs.get("position_bias") is not None or kwargs.get("cache") is not None:
        raise ValueError("invariant attention supports neither dropout, position bias nor paged caches")
    batch, _, length, dim = query.shape
    first, end = key_ranges(attention_mask, length, key.shape[2], batch, query.device)
    scale = dim ** -0.5 if scaling is None else scaling
    return _run(lambda q, k, v: attention(q, k, v, first, end, scale),
                lambda q, k, v: sdpa_attention_forward(module, q, k, v, attention_mask, scaling=scaling, **kwargs)[0],
                query, key, value), None


def invariant_linear(x, weight):
    return _run(linear, F.linear, x, weight)


class _RouterProjection(TorchFunctionMode):
    """Runs a router's own forward with its projection replaced."""

    def __torch_function__(self, function, types, args=(), kwargs=None):
        if function is F.linear and len(args) == 2 and not kwargs:
            return invariant_linear(*args)
        return function(*args, **(kwargs or {}))


def _router_forward(forward):
    def run(*args, **kwargs):
        with _RouterProjection():
            return forward(*args, **kwargs)
    return run


def _modules(model):
    for name, module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in DENSE_LEAVES and isinstance(module, torch.nn.Linear):
            yield "dense", module
        elif leaf == "gate" and hasattr(module, "top_k"):
            yield "router", module


def patch_invariant(model):
    """Make every token's forward independent of the batch and of how many tokens run together."""
    text = model.config
    if getattr(text, "sliding_window", None) and getattr(text, "use_sliding_window", True):
        raise ValueError("sliding-window attention is not supported")
    modules = list(_modules(model))
    if {kind for kind, _ in modules} != {"dense", "router"}:
        raise ValueError(f"{type(model).__name__} has no supported projections and routers")
    for _, module in modules:
        if module.weight.dtype != torch.bfloat16 or not module.weight.is_contiguous():
            raise ValueError(f"need contiguous bfloat16 weights, not {module.weight.dtype}")
        if getattr(module, "bias", None) is not None:
            raise ValueError("projection biases are not supported")
    ALL_ATTENTION_FUNCTIONS.register(NAME, invariant_attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, sdpa_mask)
    if model.config._attn_implementation != NAME:
        model._moehotspot_attention = model.config._attn_implementation
        model.set_attn_implementation(NAME)
        for kind, module in modules:
            if kind == "dense":
                module.forward = lambda x, module=module: invariant_linear(x, module.weight)
            else:
                module.forward = _router_forward(module.forward)
    return model


def unpatch_invariant(model):
    previous = model.__dict__.pop("_moehotspot_attention", None)
    if previous is not None:
        model.set_attn_implementation(previous)
        for _, module in _modules(model):
            module.__dict__.pop("forward", None)
    return model
