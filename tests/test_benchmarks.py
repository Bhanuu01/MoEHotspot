"""The benchmark code that decides what is being compared."""
import json

import pytest
import torch
import transformers
from helpers import mixtral_config
from test_models import prompts, tiny

import mixtral_generate_benchmark as bench
from mixtral_batch_baseline import real_text_prompts
from mixtral_cuda_graph_decode_benchmark import cache_kind, parse_implementations


class WordTokenizer:
    def __init__(self, bos_token_id=1):
        self.bos_token_id = bos_token_id

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [2 + sum(map(ord, word)) for word in text.split()]}


@pytest.mark.parametrize("bos", [1, None], ids=["with BOS (Mixtral)", "no BOS (Qwen3)"])
def test_real_text_prompts_are_disjoint_and_have_the_right_length(tmp_path, bos):
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(json.dumps({"question": f"q{i} " * 5, "answer": f"a{i} b{i}"}) for i in range(40)))
    tokenizer = WordTokenizer(bos)
    ids = real_text_prompts(tokenizer, path, 4, 50)
    assert [len(row) for row in ids] == [50] * 4
    assert all(isinstance(t, int) for row in ids for t in row)  # job 26990179: None in the ids
    head = 0 if bos is None else 1
    assert all(row[:head] == [bos] * head for row in ids)
    text = "\n\n".join(f"Question: {'q%d ' % i * 5}\nAnswer: a{i} b{i}" for i in range(40))
    assert sum((row[head:] for row in ids), []) == tokenizer(text, False)["input_ids"][:4 * (50 - head)]
    with pytest.raises(ValueError, match="need more"):
        real_text_prompts(tokenizer, path, 400, 50)


@pytest.mark.parametrize("pad, eos, want", [(7, 2, 7), (None, 2, 2), (None, [5, 6], 5)])
def test_generate_benchmark_pads_with_the_model_own_ids(pad, eos, want):
    class Model:
        generation_config = transformers.GenerationConfig(pad_token_id=pad, eos_token_id=eos)
    assert bench.pad_token(Model()) == want


@pytest.mark.parametrize("name", [n for n in bench.IMPLEMENTATIONS if "sonicmoe" not in n])
def test_generate_benchmark_restores_the_model(name, device):
    model = tiny(mixtral_config(), device)
    before = model.get_experts_implementation()
    result = bench.measure(model, prompts(device), 4, 1, name)
    assert result["tokens"].shape == (3, 4)
    assert model.get_experts_implementation() == before
    assert "_optimize_model_for_decode" not in model.__dict__


def test_time_per_token_excludes_the_first_token(device, monkeypatch):
    seconds = {1: 0.5, 11: 0.8}
    monkeypatch.setattr(bench, "run", lambda model, ids, new_tokens, name: (seconds[new_tokens], None))
    result = bench.measure(tiny(mixtral_config(), device), prompts(device), 11, 3, "generate")
    assert result["tpot_ms"] == pytest.approx(30.0) and result["first_token_ms"] == pytest.approx(500.0)


def test_a_row_limit_holds_for_one_implementation_only(device, monkeypatch):
    from moehotspot import experts
    assert bench.split_rows("moehotspot+fkv+rows512") == ("moehotspot+fkv", 512) and bench.split_rows("generate") == ("generate", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    before, model = dict(experts.MAX_ROWS_OF), tiny(mixtral_config(), device)
    with bench.experts_for(model, "generate+moehotspot+rows512"):
        assert experts.MAX_ROWS_OF[8, 0] == 512 and experts.NAME in model.get_experts_implementation().values()
    with pytest.raises(RuntimeError), bench.experts_for(model, "generate+moehotspot+rows7"):
        raise RuntimeError
    with bench.experts_for(model, "generate+moehotspot"):
        assert experts.MAX_ROWS_OF == before
    assert experts.MAX_ROWS_OF == before


def test_implementation_labels():
    assert [cache_kind(x) for x in ("a", "a+graph", "a+graph+xkv", "a+fkv", "a+dyn")] == [
        "static", "static", "expanded", "folded", "dynamic"]
    for bad in ("stock-default+xkv+fkv", "stock-default+graph+dyn", "stock-default+foo", "stock-switched"):
        with pytest.raises(ValueError):
            parse_implementations(bad)


def test_moehotspot_is_a_graph_benchmark_implementation():
    (name, graph, label, override), = parse_implementations("moehotspot+fkv+graph")
    assert (name, graph, cache_kind(label), override) == ("moehotspot", True, "folded", (None, None))
    with pytest.raises(ValueError, match="only applies"):
        parse_implementations("moehotspot@grouped+graph")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_stock_as_generate_runs_it_can_be_recorded_on_every_gpu(device, monkeypatch):
    """The prompt (3 x 7 rows) by grouped_mm, decoding (3 rows) by batched_mm, and a graph of that."""
    import types

    import mixtral_cuda_graph_decode_benchmark as loop
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
    seen = set()
    for kind in ("grouped_mm", "batched_mm"):
        run = ALL_EXPERTS_FUNCTIONS[kind]
        monkeypatch.setitem(ALL_EXPERTS_FUNCTIONS._global_mapping, kind,
                            lambda module, x, *rest, kind=kind, run=run: seen.add((kind, len(x))) or run(module, x, *rest))
    model, ids = tiny(mixtral_config(), device), prompts(device)
    args = types.SimpleNamespace(execution=None, adaptive_threshold=None, default_experts="grouped_mm", new_tokens=8, repeats=2, energy=False)
    before = model.get_experts_implementation()
    with torch.inference_mode(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
        got = loop.benchmark_one(model, None, ids, args, "stock-switched", True)
    assert got["tokens"].shape == (3, 8) and got["capture_ms"] > 0 and seen == {("grouped_mm", 21), ("batched_mm", 3)}
    model.set_experts_implementation(before)


@pytest.mark.parametrize("routing", ["random", "skewed", "one-set", "round-robin"])
@pytest.mark.parametrize("experts, top_k", [(8, 2), (128, 8)])
def test_stress_routes_are_valid(routing, experts, top_k):
    from moehotspot_stress import make_routes
    g = torch.Generator().manual_seed(0)
    ids, gates = make_routes(routing, 40, experts, top_k, g, torch.bfloat16, device="cpu")
    assert ids.shape == gates.shape == (40, top_k) and gates.dtype == torch.bfloat16
    assert int(ids.min()) >= 0 and int(ids.max()) < experts
    assert all(len(set(row)) == top_k for row in ids.tolist())  # distinct experts per token
    assert torch.allclose(gates.float().sum(1), torch.ones(40), atol=1e-2)


@pytest.mark.parametrize("kind", ["normal", "uniform", "heavy", "cancel", "subnormal", "zeros", "inf", "nan"])
def test_stress_inputs(kind):
    from moehotspot_stress import make_input
    x = make_input(kind, 5, 64, 0.5, torch.Generator().manual_seed(0), device="cpu")
    assert x.shape == (5, 64) and x.dtype == torch.bfloat16
    assert int(torch.isinf(x).sum()) == (5 if kind == "inf" else 0)
    assert int(torch.isnan(x).sum()) == (5 if kind == "nan" else 0)


def test_stress_counts_only_calls_the_kernels_take():
    from moehotspot_stress import kernels_take
    assert kernels_take(32, 8) and not kernels_take(33, 8)  # 256 routes at most
    assert kernels_take(128, 2) and not kernels_take(129, 2)  # 128 rows at most


def test_tuning_candidates_are_unique_launch_settings():
    from moehotspot_tune import candidates
    settings = list(candidates())
    assert len(settings) == len(set(settings)) == 108
    assert all(len(s.split(",")) == 4 for s in settings)
