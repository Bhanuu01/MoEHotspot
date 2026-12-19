"""moe_exact_scale.py: the hashes, continuous batching against one pass, and planted faults it has to find."""
import argparse
import json
import sys

import moe_exact_scale as scale
import pytest
import torch
from helpers import mixtral_config, olmoe_config, qwen_config
from transformers import AutoModelForCausalLM

MODELS = pytest.mark.parametrize("config", [olmoe_config, mixtral_config, qwen_config], ids=["olmoe", "mixtral", "qwen"])
SIZES = (9, 3, 14, 6, 11, 4, 8)


def tiny(device, config=olmoe_config):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config()).to(device, torch.bfloat16).eval()
    model.generation_config.eos_token_id = [5, 7, 11, 13, 17, 19]  # sequences end at different times
    return model


def prompts():
    return [torch.randint(20, 90, (n,), generator=torch.Generator().manual_seed(n)) for n in SIZES]


def options(**changes):
    return argparse.Namespace(**{**dict(control=False, budget=40), **changes})


def one(model, slots=3, new_tokens=12, **changes):
    return scale.one_round(model, scale.Hasher(model.device), prompts(), options(**changes), seed=1, slots=slots, new_tokens=new_tokens)


def test_hash_sees_any_single_bit_and_not_the_company():
    hasher, x = scale.Hasher("cpu"), torch.randn(6, 300).bfloat16()
    whole = hasher.rows(x)
    assert torch.equal(whole[2:4], hasher.rows(x[2:4])) and len(set(whole.tolist())) == 6
    for column, bit in ((0, 0), (299, 15), (150, 7)):
        raw = x.view(torch.int16).clone()
        raw[3, column] ^= -(1 << 15) if bit == 15 else 1 << bit
        assert (hasher.rows(raw.view(torch.bfloat16)) != whole).nonzero().flatten().tolist() == [3]
    swapped = x.clone()
    swapped[0, [1, 2]] = x[0, [2, 1]]
    assert hasher.rows(swapped)[0] != whole[0] and hasher.rows(x, salt=256)[0] != whole[0]


def test_trainer_batches_hold_every_sequence_once_within_the_budget():
    lengths = [5, 30, 7, 100, 8, 9, 2]
    made = list(scale.batches(lengths, 40, [6, 5, 4, 3, 2, 1, 0]))
    assert sorted(sum(made, [])) == list(range(7))
    assert all(len(b) == 1 or len(b) * max(lengths[i] for i in b) <= 40 for b in made)


@MODELS
def test_every_bit_is_equal_while_sequences_join_and_leave(config, device):
    r = one(tiny(device, config))
    assert r["sequences"] == r["joins"] == r["leaves"] == len(SIZES) and 1 < r["mean_company"] <= 3
    assert len(SIZES) <= r["tokens"] <= 12 * len(SIZES)
    assert r["positions"] == sum(SIZES) + r["tokens"] - len(SIZES)
    assert (r["logp_differ"], r["logits_differ"], r["router_differ"], r["gap_max"], r["outside"]) == (0, 0, 0, 0, 0)


def test_tokens_are_the_ones_the_model_gives_alone(device):
    """Greedy instead of sampled: noise that favours no token must give the tokens of plain decoding."""
    model, hasher = tiny(device), scale.Hasher(device)
    routers = scale.Routers(model, hasher)

    stock = torch.Tensor.uniform_
    torch.Tensor.uniform_ = lambda x, generator=None: x.fill_(0.5)
    try:
        with scale.arithmetic(model, False, True):
            found, _ = scale.sample(model, routers, hasher, prompts(), 3, 12, [5, 7], None, 40)
            for p, f in zip(prompts(), found):
                ids = p.tolist()
                for t in f["tokens"].tolist():
                    with torch.inference_mode():
                        assert int(model(torch.tensor([ids], device=device)).logits[0, -1].argmax()) == t
                    routers.take()
                    ids.append(t)
                assert len(f["tokens"]) == 12 or t in (5, 7)
    finally:
        torch.Tensor.uniform_ = stock
        routers.remove()


def test_a_wrong_cache_row_is_found(device, monkeypatch):
    stock = scale.join

    def wrong(config, old, keep, new, width):
        made = stock(config, old, keep, new, width)
        if old is not None:
            made.layers[0].keys[0, 0, -1, 0] += 1
        return made
    monkeypatch.setattr(scale, "join", wrong)
    r = one(tiny(device))
    assert r["logits_differ"] and r["logp_differ"] and r["router_differ"]


def test_another_trainer_weight_is_found(device, monkeypatch):
    model, stock = tiny(device), scale.score

    def changed(*args):
        with torch.no_grad():
            model.model.layers[1].self_attn.o_proj.weight[0, 0] += 0.5
        return stock(*args)
    monkeypatch.setattr(scale, "score", changed)
    r = one(model)
    assert r["logits_differ"] > 0.9 * r["tokens"] and r["router_differ"]  # a logit may round to the same BF16 number


@pytest.mark.skipif(not torch.cuda.is_available(), reason="stock on a CPU is not what the control is about")
def test_the_control_runs_stock(device):
    model = tiny(device)
    name = model.config._attn_implementation
    r = one(model, control=True)
    assert r["tokens"] and model.config._attn_implementation == name  # the differences are checked on the real models


class Words:
    """A tokenizer of single characters."""

    def __call__(self, text, add_special_tokens):
        return argparse.Namespace(input_ids=[20 + ord(c) % 70 for c in text])

    def decode(self, ids):
        return "x" * len(ids)

    def apply_chat_template(self, chat, tokenize, add_generation_prompt):
        return "<" + chat[0]["content"] + ">"


def test_texts(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('{"question": " how many "}\n{"prompt": "def f():"}\n')
    assert scale.load_texts(path, "gsm8k")[0].startswith("how many\nSolve")
    assert scale.load_texts(path, "humaneval")[1].endswith("def f():") and scale.load_texts(path, "other") == ["how many", "def f():"]
    assert [len(p) for p in scale.encode(Words(), ["a" * 10, "b" * 500], 100)] == [12, 70]
    texts = ["a" * 10, "b" * 25, "c" * 7]
    long = scale.long_texts(texts, Words(), 60, 4)
    assert all(60 <= len(t.replace("\n", "")) < 60 + 25 for t in long) and long[0] != long[1]


def test_main_resumes_after_the_last_finished_round(device, tmp_path, monkeypatch, capsys):
    import moe_invariant_check
    import transformers
    text, out = tmp_path / "t.jsonl", tmp_path / "out.jsonl"
    text.write_text("".join(json.dumps({"question": "q" * n}) + "\n" for n in (4, 9, 6)))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Words())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: tiny(device))
    monkeypatch.setattr(moe_invariant_check, "environment", lambda: {"gpu": "none"})
    monkeypatch.setattr(sys, "argv", ["x", "--model", "tiny", "--text", f"plain={text}", "--out", str(out), "--tokens", "20", "--round", "4",
                                      "--slots", "2", "--new-tokens", "4", "--prompt-limit", "60", "--long", "50", "--budget", "200"])
    one_round, calls = scale.one_round, []
    monkeypatch.setattr(scale, "one_round", lambda *a: calls.append(a[4:]) or one_round(a[0], a[1], a[2][:4], *a[3:6], min(a[6], 4)))
    with pytest.raises(SystemExit) as end:
        scale.main()
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert end.value.code == 0 and [r["text"] for r in lines][:2] == ["long", "plain"] and len(calls) == len(lines) >= 3
    assert sum(r["tokens"] for r in lines[1:]) >= 20 > sum(r["tokens"] for r in lines[1:-1])
    out.write_text("".join(json.dumps(r) + "\n" for r in lines[:-1]))
    calls.clear()
    with pytest.raises(SystemExit):
        scale.main()
    again = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(calls) == 1 and {k: v for k, v in again[-1].items() if not k.endswith("_s")} == {k: v for k, v in lines[-1].items() if not k.endswith("_s")}
    assert "every bit equal: True" in capsys.readouterr().out
