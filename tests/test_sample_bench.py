"""moe_sample_bench.py on a tiny model: the files it writes, and one pass over saved rollouts."""
import argparse
import csv

import moe_sample_bench as bench
import pytest
import torch
from helpers import olmoe_config
from transformers import AutoModelForCausalLM


@pytest.fixture
def files(device, tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(olmoe_config()).to(device, torch.bfloat16).eval()
    model.set_experts_implementation("grouped_mm")
    model.generation_config.eos_token_id = [5, 7, 11, 13, 17]
    monkeypatch.setattr(bench, "load", lambda args: model)
    torch.save({"prompt_ids": [torch.randint(20, 90, (n,)).tolist() for n in (6, 9, 4)]}, tmp_path / "prompts.pt")
    bench.cmd_time(argparse.Namespace(model="tiny", prompts=tmp_path / "prompts.pt", out=str(tmp_path / "ours"), batches=[1, 3], new_tokens=4,
                                      repeats=2, samples=2, slots=2, rollout_tokens=8, arithmetic=list(bench.ARITHMETIC), refill=True,
                                      more_samples=3))
    paths = [str(tmp_path / f"ours_rollouts_{a}.pt") for a in (*bench.ARITHMETIC, "invariant_refill")]
    bench.cmd_agree(argparse.Namespace(model="tiny", files=paths, micro_batch=4))
    return tmp_path, paths


def test_rows_rollouts_and_agreement(files):
    folder, paths = files
    rows = list(csv.DictReader(open(folder / "ours.csv")))
    assert [(r["sampler"], r["what"], r["batch"]) for r in rows] == [
        (f"ours-{a}{kind}", what, b) for a in bench.ARITHMETIC for kind, what, b in (
            ("", "fixed", "1"), ("", "fixed", "3"), ("", "rollouts", "2"), ("-refill", "rollouts", "2"), ("-refill", "more rollouts", "2"))]
    assert all(float(r["tokens_per_s"]) > 0 and len(r["samples_s"].split(";")) == (1 if r["what"] == "more rollouts" else 2) for r in rows)
    more = torch.load(paths[2], weights_only=False)
    assert len(more["prompts"]) == len(more["tokens"]) == 9
    assert all(torch.equal(a, b) for a, b in zip(more["logprobs"], more["one_pass_invariant"]))
    saved = torch.load(paths[1], weights_only=False)
    assert len(saved["prompts"]) == len(saved["tokens"]) == 6 and saved["prompts"][:3] == saved["prompts"][3:]
    for tokens, sampled, same, stock in zip(saved["tokens"], saved["logprobs"], saved["one_pass_invariant"], saved["one_pass_stock"]):
        assert 1 <= len(tokens) == len(sampled) == len(stock) <= 8
        assert torch.equal(sampled, same)
        torch.testing.assert_close(sampled, stock, atol=0.3, rtol=0)  # another arithmetic, but the same tokens and positions


def test_report_by_hand(tmp_path, monkeypatch, capsys):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import sample_report
    for name, sampler, rates in (("ours", "ours-invariant", (90, 100, 130)), ("vllm", "vllm", (200, 210, 190))):
        for r, rate in enumerate(rates, 1):
            (tmp_path / f"{name}_r{r}.csv").write_text(f"sampler,what,batch,tokens_per_s\n{sampler},fixed,16,{rate}\n")
    torch.save({"sampler": "vllm", "logprobs": [torch.tensor([-1.0, -2.0]), torch.tensor([-3.0, -1.0])],
                "one_pass_own": [torch.tensor([-1.0, -2.5]), torch.tensor([-3.0, -0.9])]}, tmp_path / "vllm_r1_rollouts.pt")
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path), "--out", str(tmp_path / "out")])
    sample_report.main()
    text = capsys.readouterr().out
    assert "| fixed | 16 |  | 100 (90-130) | 200 (190-210) |  | 0.50x |  |" in text
    assert "| vLLM (vllm_r1) | vLLM itself | 4 | 50.00% | 0.15 | 0.5 | 25.00% |" in text
    (tmp_path / "ours_r4.csv").write_text("sampler,what,batch,tokens_per_s\nours-invariant-refill,rollouts,128,120\nours-invariant,rollouts,128,60\n"
                                          "vllm,rollouts,128,240\n")
    sample_report.main()  # a column of its own, and the ratio is that of the refilled run
    assert "| rollouts | 128 |  | 60 (60-60) | 120 (120-120) | 240 (240-240) |  | 0.50x |  |" in capsys.readouterr().out
