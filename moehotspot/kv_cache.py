"""Static-cache decode without Transformers' 4x copy of the KV cache. Two versions.

Why. Mixtral has 32 query heads but 8 key/value heads. With a static cache, every decode
step of Transformers 5.22.2 passes an attention mask to SDPA. On CUDA a mask rules out
SDPA's grouped-query path (``use_gqa_in_sdpa``), so ``repeat_kv`` copies the whole cache
4x, for K and V, in every layer, for every token, and attention then reads the copy.

Folded (``enable_folded_kv(model)``): no copy, the cache is read once, no extra memory.
In decode there is one query position, and the 4 query heads that share a key/value head
all attend to the same keys. So they are handed to SDPA as 4 query positions of one head:
query (B, 32, 1, d) becomes (B, 8, 4, d) and the 8-head cache is used as it is. The result
is mathematically the same, but the attention kernel sees other shapes, so equal bits are
not guaranteed: check with ``moe_kv_exact_check.py`` before claiming them.

Expanded (``make_expanded_static_cache``): no copy, but 4x the reads and 4x the memory
(Mixtral, BF16, 32 layers: 512 KiB instead of 128 KiB per token of cache length and
sequence). The cache keeps the 4x tensor itself and each step writes only the new token's
column, so SDPA gets the same shape, strides and values as from ``repeat_kv``.

Prefill (no mask) is stock's in both. The installed attention function is stock's for
every model and cache that uses neither.
"""
import torch
import transformers.integrations.sdpa_attention as sdpa_integration
from transformers import StaticCache
from transformers.cache_utils import StaticLayer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


class ExpandedStaticLayer(StaticLayer):
    """StaticLayer whose buffers hold each key/value head ``groups`` times, adjacent."""

    def __init__(self, max_cache_len, groups):
        super().__init__(max_cache_len=max_cache_len)
        self.groups = groups

    def _expand(self, states):
        # Same head order as repeat_kv: head 0 x groups, head 1 x groups, ...
        batch, heads, length, dim = states.shape
        return states[:, :, None].expand(batch, heads, self.groups, length, dim).reshape(
            batch, heads * self.groups, length, dim)

    def update(self, key_states, value_states, *args, **kwargs):
        return super().update(self._expand(key_states), self._expand(value_states), *args, **kwargs)


class _NoRepeat:
    """What stock's SDPA function reads from the attention module, with no KV groups left."""

    num_key_value_groups = 1

    def __init__(self, module):
        self.is_causal = getattr(module, "is_causal", True)


def _can_fold(module, query, key, attention_mask, groups, kwargs):
    return (getattr(module, "_moehotspot_fold_kv", False) and groups > 1
            and query.shape[2] == 1 and query.shape[1] == key.shape[1] * groups
            and attention_mask is not None and attention_mask.dim() == 4
            and attention_mask.shape[1] == 1 and attention_mask.shape[2] == 1
            and kwargs.get("position_bias") is None and kwargs.get("cache") is None)


def _attention(module, query, key, value, attention_mask, **kwargs):
    stock = sdpa_integration.sdpa_attention_forward
    groups = getattr(module, "num_key_value_groups", 1)
    if _can_fold(module, query, key, attention_mask, groups, kwargs):
        batch, heads, _, dim = query.shape
        out, weights = stock(_NoRepeat(module), query.reshape(batch, heads // groups, groups, dim),
                             key, value, attention_mask, **kwargs)
        # stock returns (batch, query position, head, dim): put the heads back in order
        return out.transpose(1, 2).reshape(batch, 1, heads, dim), weights
    if groups == 1 or key.shape[1] != query.shape[1]:
        return stock(module, query, key, value, attention_mask, **kwargs)  # ordinary cache
    if sdpa_integration.use_gqa_in_sdpa(attention_mask, key, value):
        # Stock would use the grouped-query path here (prefill): give it the original heads.
        return stock(module, query, key[:, ::groups], value[:, ::groups], attention_mask, **kwargs)
    return stock(_NoRepeat(module), query, key, value, attention_mask, **kwargs)


def install_expanded_kv_attention():
    ALL_ATTENTION_FUNCTIONS["sdpa"] = _attention


def _attention_modules(model):
    return [module for module in model.modules() if hasattr(module, "num_key_value_groups")]


def enable_folded_kv(model):
    """Fold query heads in this model's masked single-token decode steps."""
    if model.config._attn_implementation != "sdpa":
        raise ValueError(f"folded KV needs sdpa attention, not {model.config._attn_implementation!r}")
    install_expanded_kv_attention()
    for module in _attention_modules(model):
        module._moehotspot_fold_kv = True


def disable_folded_kv(model):
    for module in _attention_modules(model):
        module.__dict__.pop("_moehotspot_fold_kv", None)


def make_expanded_static_cache(model, max_cache_len):
    config = model.config
    if config._attn_implementation != "sdpa":
        raise ValueError(f"expanded KV cache needs sdpa attention, not {config._attn_implementation!r}")
    groups = config.num_attention_heads // config.num_key_value_heads
    cache = StaticCache(config=config, max_cache_len=max_cache_len)
    if any(type(layer) is not StaticLayer for layer in cache.layers):
        raise ValueError("expanded KV cache supports plain static layers only (no sliding window)")
    cache.layers = [ExpandedStaticLayer(max_cache_len, groups) for _ in cache.layers]
    return cache
