"""moe_answer_length.py: the rule on numbers worked out by hand, and both commands on a tiny model."""
import argparse
import json

import moe_answer_length as pilot
import moe_grpo as grpo
import pytest
from test_grpo import Toy, tiny


def rows(*cells):
    return [dict(zip(("length", "ended", "right"), c)) for c in cells]


def test_the_rule_by_hand():
    current = (115, 0.98, 0.50)
    assert pilot.choose(rows(current, (229, 1, 1), (500, 0.79, 0.5), (600, 0.9, 0.24))) is None  # too short, too few ends, too few right
    assert pilot.choose(rows(current, (230, 0.8, 0.25), (400, 0.9, 0.4), (390, 1, 0.9))) == 2
    assert pilot.choose(rows(current)) is None
    assert pilot.INSTRUCTIONS[0] == grpo.INSTRUCTION and all(i.endswith("#### <number>") for i in pilot.INSTRUCTIONS)


class Words:
    """A tokenizer for the tiny model: one token per character, below its vocabulary."""

    def apply_chat_template(self, chat, **how):
        return chat[0]["content"]

    def __call__(self, text, add_special_tokens):
        return argparse.Namespace(input_ids=[30 + ord(c) % 60 for c in text[-12:]])

    def decode(self, tokens, skip_special_tokens):
        return " ".join(map(str, tokens))


@pytest.fixture
def train_file(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps({"question": "q" * i, "answer": f"#### {i}"}) + "\n" for i in range(1, 21)))
    return str(path)


def test_lengths_writes_the_table_and_the_choice(device, tmp_path, train_file, monkeypatch):
    model = tiny(device)
    model.generation_config.eos_token_id = [5, 7, 11, 13, 17]
    monkeypatch.setattr(pilot, "choose", lambda rows: 1)
    pilot.lengths(argparse.Namespace(train=train_file, new_tokens=6, questions=8, out=str(tmp_path)), Words(), model)
    found = json.load(open(tmp_path / "lengths.json"))
    assert len(found["rows"]) == len(pilot.INSTRUCTIONS) and all(1 <= r["length"] <= 6 and 0 <= r["ended"] <= 1 for r in found["rows"])
    assert (tmp_path / "instruction.txt").read_text() == pilot.INSTRUCTIONS[1] and "| yes |" in (tmp_path / "lengths.md").read_text()
    monkeypatch.setattr(pilot, "choose", lambda rows: None)
    with pytest.raises(SystemExit):
        pilot.lengths(argparse.Namespace(train=train_file, new_tokens=6, questions=8, out=str(tmp_path)), Words(), model)


@pytest.mark.parametrize("arm", ["stock", "invariant"])
def test_memory_runs_whole_steps_and_leaves_the_weights_alone(arm, device, train_file, monkeypatch):
    """No answer ends, so every reward and gradient is zero: only the memory is of interest."""
    import torch
    assert len(Toy()) < 16  # the pilot brings its own questions
    model, seen = tiny(device), []
    before, real = [p.detach().clone() for p in model.parameters()], grpo.train_step
    monkeypatch.setattr(grpo, "train_step", lambda *a: seen.append(real(*a)[0]) or ({**seen[-1], "peak_gib": 1.0}, None))
    pilot.memory(argparse.Namespace(model="m", train=train_file, arm=arm, instruction="\nGo.", new_tokens=5, micro_batch=40), Words(), model)
    assert [line["tokens"] for line in seen] == [128 * 5] * 2 and [line["grad_norm"] for line in seen] == [0, 0]
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
