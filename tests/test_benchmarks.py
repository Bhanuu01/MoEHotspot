"""The benchmark code that decides what is being compared."""
import json

import pytest
import torch
from helpers import mixtral_config
from test_models import prompts, tiny

import mixtral_generate_benchmark as bench
from mixtral_batch_baseline import real_text_prompts
from mixtral_cuda_graph_decode_benchmark import cache_kind, parse_implementations


class WordTokenizer:
    bos_token_id = 1

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [2 + sum(map(ord, word)) for word in text.split()]}


def test_real_text_prompts_are_disjoint_and_have_the_right_length(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(json.dumps({"question": f"q{i} " * 5, "answer": f"a{i} b{i}"}) for i in range(40)))
    ids = real_text_prompts(WordTokenizer(), path, 4, 50)
    assert [len(row) for row in ids] == [50] * 4 and all(row[0] == 1 for row in ids)
    text = "\n\n".join(f"Question: {'q%d ' % i * 5}\nAnswer: a{i} b{i}" for i in range(40))
    assert sum((row[1:] for row in ids), []) == WordTokenizer()(text, False)["input_ids"][:4 * 49]
    with pytest.raises(ValueError, match="need more"):
        real_text_prompts(WordTokenizer(), path, 400, 50)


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


def test_implementation_labels():
    assert [cache_kind(x) for x in ("a", "a+graph", "a+graph+xkv", "a+fkv", "a+dyn")] == [
        "static", "static", "expanded", "folded", "dynamic"]
    for bad in ("stock-default+xkv+fkv", "stock-default+graph+dyn", "stock-default+foo"):
        with pytest.raises(ValueError):
            parse_implementations(bad)
