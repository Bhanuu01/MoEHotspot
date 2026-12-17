"""patch(), generate() and the KV caches on small whole models."""
import pytest
import torch
from helpers import mixtral_config, qwen_config
from transformers import AutoModelForCausalLM, StaticCache

import moehotspot
from moehotspot import experts, kv_cache


def tiny(config, device, dtype=torch.bfloat16):
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config).to(device, dtype).eval()


def prompts(device, batch=3, length=7):
    return torch.randint(3, 90, (batch, length), generator=torch.Generator().manual_seed(1)).to(device)


@pytest.mark.parametrize("config", [mixtral_config, qwen_config])
def test_patch_runs_our_kernels_and_unpatch_restores(config, device, monkeypatch):
    model, ids = tiny(config(), device), prompts(device)
    before = model.get_experts_implementation()
    with torch.no_grad():
        expected = model(ids).logits
    calls = []
    for name in ("fused_small_moe", "small_tc_fused_moe"):
        original = getattr(experts.kernels, name)
        monkeypatch.setattr(experts.kernels, name,
                            lambda *args, original=original: calls.append(args[0].shape[0]) or original(*args))
    moehotspot.patch(model)
    with torch.no_grad():
        got = model(ids).logits
    assert calls == [21, 21]  # 3 prompts x 7 tokens, once per layer
    assert torch.allclose(got.float(), expected.float(), atol=0.05)
    model.generate(ids[:1], max_new_tokens=3, do_sample=False)
    assert 1 in calls
    moehotspot.unpatch(model)
    assert model.get_experts_implementation() == before


def test_patch_refuses_models_it_cannot_run_exactly(device):
    with pytest.raises(ValueError, match="bfloat16"):
        moehotspot.patch(tiny(mixtral_config(), device, torch.float32))
    with pytest.raises(ValueError, match="silu"):
        moehotspot.patch(tiny(mixtral_config(hidden_act="gelu"), device))
    with pytest.raises(ValueError, match="no Transformers expert layers"):
        moehotspot.patch(torch.nn.Linear(2, 2))


def test_training_uses_stock_and_gets_gradients(device):
    model = moehotspot.patch(tiny(mixtral_config(), device))
    model(prompts(device)).logits.float().sum().backward()
    assert model.model.layers[0].mlp.experts.down_proj.grad.abs().sum() > 0


def decode_logits(model, ids, steps, cache):
    out = [model(ids, past_key_values=cache, use_cache=True).logits[:, -1]]
    for _ in range(steps):
        out.append(model(out[-1].argmax(-1, keepdim=True), past_key_values=cache, use_cache=True).logits[:, -1])
    return torch.stack(out)


@pytest.mark.parametrize("kind", ["folded", "expanded"])
def test_kv_caches_match_the_stock_static_cache(kind, device, monkeypatch):
    model, ids = tiny(mixtral_config(), device, torch.float32), prompts(device)
    with torch.no_grad():
        expected = decode_logits(model, ids, 6, StaticCache(config=model.config, max_cache_len=20))
    stock_attention = kv_cache.sdpa_integration.sdpa_attention_forward
    shapes = []
    monkeypatch.setattr(kv_cache.sdpa_integration, "sdpa_attention_forward", lambda module, q, k, v, *a, **kw:
                        shapes.append((q.shape[1:3], k.shape[1])) or stock_attention(module, q, k, v, *a, **kw))
    if kind == "folded":
        kv_cache.enable_folded_kv(model)
        cache = StaticCache(config=model.config, max_cache_len=20)
    else:
        kv_cache.install_expanded_kv_attention()
        cache = kv_cache.make_expanded_static_cache(model, 20)
    with torch.no_grad():
        got = decode_logits(model, ids, 6, cache)
    kv_cache.disable_folded_kv(model)
    # 8 query heads, 2 KV heads. Folded reads the 2-head cache; expanded reads all 8.
    assert shapes[-1] == (((2, 4), 2) if kind == "folded" else ((8, 1), 8))
    assert torch.allclose(got, expected, atol=1e-4)


@pytest.mark.parametrize("kind", ["static", "folded", "expanded"])
def test_generate_gives_the_tokens_of_transformers(kind, device):
    model, ids = tiny(mixtral_config(), device, torch.float32), prompts(device)
    expected = model.generate(ids, max_new_tokens=12, do_sample=False, eos_token_id=None)[:, ids.shape[1]:]
    # Eager: FP32 stock experts copy from the CPU, which CUDA graphs cannot capture.
    assert torch.equal(moehotspot.generate(model, ids, 12, kv_cache=kind, use_graph=False), expected)


def test_generate_stops_at_eos(device):
    model, ids = tiny(mixtral_config(), device, torch.float32), prompts(device)
    free = moehotspot.generate(model, ids, 12, use_graph=False)
    eos = int(free[0, 4])
    got = moehotspot.generate(model, ids, 12, eos_token_id=eos, pad_token_id=0, use_graph=False)
    for row, reference in zip(got.tolist(), free.tolist()):
        end = reference.index(eos) + 1 if eos in reference else len(reference)
        assert row[:end] == reference[:end] and not any(row[end:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
@pytest.mark.parametrize("kind", ["static", "folded", "expanded"])
def test_graph_replay_gives_the_tokens_of_eager_decode(kind, device):
    model, ids = moehotspot.patch(tiny(mixtral_config(), device)), prompts(device)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
        eager = moehotspot.generate(model, ids, 12, kv_cache=kind, use_graph=False)
        assert torch.equal(moehotspot.generate(model, ids, 12, kv_cache=kind, use_graph=True), eager)
