"""patch(), generate() and the KV caches on small whole models."""
import contextlib
import gc

import pytest
import torch
from helpers import mixtral_config, olmoe_config, qwen_config
from transformers import AutoModelForCausalLM, StaticCache

import moehotspot
from moehotspot import experts, generation, kv_cache


def qwen_group8():
    """Qwen3-30B-A3B's attention layout scaled down: 8 query heads per KV head (Mixtral: 4)."""
    return qwen_config(num_attention_heads=16, num_key_value_heads=2)


MODELS = pytest.mark.parametrize("config", [mixtral_config, qwen_group8, olmoe_config], ids=["mixtral", "qwen", "olmoe"])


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


@MODELS
@pytest.mark.parametrize("kind", ["folded", "expanded"])
def test_kv_caches_match_the_stock_static_cache(kind, config, device, monkeypatch):
    model, ids = tiny(config(), device, torch.float32), prompts(device)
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
    # Folded reads the KV-head cache with each head's query group as positions; expanded reads
    # one cache head per query head.
    heads, kv = model.config.num_attention_heads, model.config.num_key_value_heads
    assert shapes[-1] == (((kv, heads // kv), kv) if kind == "folded" else ((heads, 1), heads))
    assert torch.allclose(got, expected, atol=1e-4)


@MODELS
@pytest.mark.parametrize("kind", ["static", "folded", "expanded"])
def test_generate_gives_the_tokens_of_transformers(kind, config, device):
    model, ids = tiny(config(), device, torch.float32), prompts(device)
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


def test_generate_with_several_eos_ids_ends_each_row_at_its_first(device):
    """Qwen3 has two EOS ids. Rows end at the first of either; the rest is the first EOS id."""
    model, ids = tiny(mixtral_config(), device, torch.float32), prompts(device)
    free = moehotspot.generate(model, ids, 12, use_graph=False)
    eos = [int(free[0, 4]), int(free[1, 2])]
    got = moehotspot.generate(model, ids, 12, eos_token_id=eos, use_graph=False)
    for row, reference in zip(got.tolist(), free.tolist()):
        end = next((i + 1 for i, t in enumerate(reference) if t in eos), len(reference))
        assert row[:end] == reference[:end] and all(t == eos[0] for t in row[end:])


def test_generate_stops_decoding_once_every_row_has_ended(device, monkeypatch):
    model, ids = tiny(mixtral_config(), device, torch.float32), prompts(device)
    free = moehotspot.generate(model, ids, 40, use_graph=False)
    eos = sorted({int(t) for t in free[:, 2]})  # every row ends by its third token
    steps = []
    original = moehotspot.generation.GreedyStaticRunner.decode_step
    monkeypatch.setattr(moehotspot.generation.GreedyStaticRunner, "decode_step",
                        lambda self: steps.append(1) or original(self))
    got = moehotspot.generate(model, ids, 40, eos_token_id=eos, pad_token_id=0, use_graph=False)
    assert len(steps) == 15  # checked every 16 tokens: stopped at the first check, not after 39
    assert got.shape[1] <= 3
    for row, reference in zip(got.tolist(), free.tolist()):
        end = next(i + 1 for i, t in enumerate(reference) if t in eos)
        assert row[:end] == reference[:end] and not any(row[end:])


def test_suppress_eos_matches_min_new_tokens(device):
    model, ids = tiny(mixtral_config(), device, torch.float32), prompts(device)
    free = moehotspot.generate(model, ids, 10, use_graph=False)
    eos = [int(free[0, 1]), int(free[2, 3])]  # ids greedy decoding would choose
    expected = model.generate(ids, max_new_tokens=10, min_new_tokens=10, do_sample=False,
                              eos_token_id=eos, pad_token_id=0)[:, ids.shape[1]:]
    got = moehotspot.generate(model, ids, 10, eos_token_id=eos, suppress_eos=True, use_graph=False)
    assert torch.equal(got, expected) and not torch.isin(got, torch.tensor(eos, device=device)).any()
    with pytest.raises(ValueError, match="suppress_eos needs"):
        moehotspot.generate(model, ids, 10, suppress_eos=True, use_graph=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the claim is about GPU arithmetic")
@MODELS
@pytest.mark.parametrize("stock", ["grouped_mm", "batched_mm"])
def test_patched_model_is_bitwise_stock(config, stock, device):
    """The package's claim, on whole models: every logit and token equal to stock's.
    Prefill of 3 x 7 = 21 rows and every decode call are within the kernels' range."""
    model, ids = tiny(config(), device), prompts(device)
    model.set_experts_implementation(stock)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
        with torch.no_grad():
            want_logits = model(ids).logits
        want_tokens = moehotspot.generate(model, ids, 12, use_graph=False)
        moehotspot.patch(model)
        with torch.no_grad():
            got_logits = model(ids).logits
        got_tokens = moehotspot.generate(model, ids, 12, use_graph=True)
    assert torch.equal(got_logits, want_logits)
    assert torch.equal(got_tokens, want_tokens)


def test_a_decode_step_that_goes_to_stock_is_not_recorded_where_stock_cannot_be(device, monkeypatch):
    """Stock's grouped_mm on an A100 or L40S copies from the CPU while a graph is recorded, which is an error."""
    model = tiny(mixtral_config(), device)
    can = lambda batch: experts.decode_can_be_recorded(model, batch)
    monkeypatch.setattr(experts, "stock_depends_on_rows", lambda device: False)
    assert can(1) and can(1000) and moehotspot.patch(model) and can(1000)  # an H200
    moehotspot.unpatch(model)
    monkeypatch.setattr(experts, "stock_depends_on_rows", lambda device: True)
    monkeypatch.setattr(experts, "max_rows", lambda device: 64)
    model.set_experts_implementation("grouped_mm")
    assert not can(1)
    moehotspot.patch(model)
    assert can(64) and not can(65)
    moehotspot.patch_invariant(model)
    assert can(65)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_batches_above_the_row_limit_run_on_every_gpu(device):
    """200 sequences: the decode step is stock's, with a graph where it can be recorded and without one elsewhere."""
    model, ids = moehotspot.patch(tiny(mixtral_config(), device)), prompts(device, batch=200)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
        assert torch.equal(moehotspot.generate(model, ids, 12), moehotspot.generate(model, ids, 12, use_graph=False))
    assert moehotspot.sample(model, ids.tolist(), 6)["tokens"].shape == (200, 6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
@pytest.mark.parametrize("kind", ["static", "folded", "expanded"])
def test_graph_replay_gives_the_tokens_of_eager_decode(kind, device):
    model, ids = moehotspot.patch(tiny(mixtral_config(), device)), prompts(device)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
        eager = moehotspot.generate(model, ids, 12, kv_cache=kind, use_graph=False)
        assert torch.equal(moehotspot.generate(model, ids, 12, kv_cache=kind, use_graph=True), eager)


def test_nothing_is_collected_while_a_graph_is_recorded(monkeypatch):
    """Triton unloads a kernel when Python frees it, and CUDA then rejects the graph that is being recorded."""
    freed = []

    class Kernel:
        def __init__(self):
            self.me = self  # only the garbage collector frees it

        def __del__(self):
            freed.append(True)
    monkeypatch.setattr(torch.cuda, "graph", contextlib.nullcontext)
    before = gc.get_threshold()
    gc.collect()
    try:
        gc.set_threshold(1, 1, 1)
        with pytest.raises(KeyError), generation.recording(None):
            Kernel()
            kept = [[] for _ in range(5000)]
            assert not freed and not gc.isenabled()
            raise KeyError
        assert gc.isenabled()
        kept = [[] for _ in range(5000)]  # noqa: F841
        assert freed
    finally:
        gc.set_threshold(*before)
