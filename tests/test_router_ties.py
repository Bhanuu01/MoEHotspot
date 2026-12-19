"""The FP32 router and the report on it."""
import argparse
import json
import os
import sys

import pytest
import torch
from helpers import mixtral_config, olmoe_config, qwen_config
from transformers import AutoModelForCausalLM

import moe_mismatch_components as mismatch
import moe_router_ties as study

CONFIGS = pytest.mark.parametrize("config", [qwen_config, mixtral_config, olmoe_config], ids=["qwen", "mixtral", "olmoe"])


def tiny(config, device, dtype=torch.bfloat16):
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config()).to(device, dtype).eval()


def test_ties_by_hand():
    logits = torch.tensor([[3.0, 2.0, 2.0, 1.0], [2.0, 2.0, 1.0, 0.0], [0.0, 1.0, 2.0, 1.0]]).bfloat16()
    assert study.ties(logits, 2).tolist() == [True, False, True] and study.ties(logits, 1).tolist() == [False, True, False]


@CONFIGS
def test_fp32_router_chooses_by_the_unrounded_logits(config, device):
    """Inputs whose BF16 logits tie often: the choice must be FP64's, the weights FP64's in stock's type."""
    model = tiny(config, device)
    gate = model.model.layers[0].mlp.gate
    with torch.no_grad():  # nearly equal experts, so that many BF16 logits tie
        gate.weight.copy_(gate.weight[:1] + 2 ** -7 * torch.randn_like(gate.weight.float()) * gate.weight[:1].float().abs())
    x = torch.randn(400, model.config.hidden_size, generator=torch.Generator().manual_seed(1)).to(device, torch.bfloat16)
    _, stock_scores, stock_ids = gate(x)
    tied = study.ties(gate(x)[0], gate.top_k)
    mismatch.fp32_router(model)
    logits, scores, ids = gate(x)
    exact = x.double() @ gate.weight.double().T
    expected = exact.softmax(-1).topk(gate.top_k, dim=-1)
    clear = exact.sort(-1, descending=True).values
    clear = (clear[:, gate.top_k - 1] - clear[:, gate.top_k]) > 1e-5  # not decided by FP32's own rounding
    same = lambda a, b: (a.sort(-1).values == b.sort(-1).values).all(-1)
    assert tied.float().mean() > 0.2 and clear.float().mean() > 0.9 and scores.dtype == stock_scores.dtype and logits.dtype == torch.float32
    assert same(ids, expected.indices)[clear].all() and not same(stock_ids, expected.indices)[clear & tied].all()
    assert study.ties(logits, gate.top_k).float().mean() < 0.05
    want = expected.values
    if getattr(gate, "norm_topk_prob", True):
        want = want / want.sum(-1, keepdim=True)
    assert torch.allclose(scores.double(), want, atol=2 ** -8, rtol=2 ** -8)


@CONFIGS
def test_the_breakdown_still_closes_with_the_fp32_router(config, device):
    model = mismatch.fp32_router(tiny(config, device))
    ids = torch.randint(3, 90, (15,), generator=torch.Generator().manual_seed(1)).to(device)
    ctl = mismatch.Controller(model)
    import contextlib

    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]) if device == "cuda" else contextlib.nullcontext():
        reference = mismatch.decode(ctl, ids[:9], ids[9:])
        other = mismatch.one_pass(ctl, ids[:9], ids[9:], mismatch.COMPONENTS)
    ctl.close()
    result = mismatch.compare(reference, other, ids[9:])
    assert result["logits_equal"] and result["router_equal"] and reference.router.dtype == torch.float32


def test_both_breakdowns_and_the_report(device, tmp_path, monkeypatch, capsys):
    """The whole path on a tiny model, two processes for the FP32 router, which must patch its own copy."""
    import moe_rl_study as rl
    n, steps, g = 3, 6, torch.Generator().manual_seed(2)
    prompts = [torch.randint(3, 90, (9 + i,), generator=g).tolist() for i in range(n)]
    tokens = torch.randint(3, 90, (n, steps), generator=g)
    torch.save({"prompt_ids": prompts}, tmp_path / "prompts.pt")
    torch.save({"gen": {("stock", 1, "sample", 0, 128): {"tokens": tokens, "logp": torch.zeros(n, steps)}}}, tmp_path / "gen.pt")
    monkeypatch.setattr(rl.Setting, "load", lambda self, path: tiny(qwen_config, device))
    for router, workers in (("stock", 1), ("fp32", 2)):
        args = argparse.Namespace(model="tiny", setting="sdpa-efficient" if device == "cuda" else "default", prompts=tmp_path / "prompts.pt",
                                  gen=tmp_path / "gen.pt", n=n, steps=steps, only="none,dense+norm," + mismatch.EVERYTHING,
                                  arms="T1-replay", workers=workers, out=str(tmp_path / f"{router}.pt"), router=router)
        with pytest.raises(SystemExit) as stop:
            mismatch.cmd_components(args)
        assert stop.value.code == 0
        saved = torch.load(args.out, weights_only=False)
        assert saved["router"] == router and saved["router_logits"]["T2"].dtype == (torch.float32 if router == "fp32" else torch.bfloat16)
        # a tiny random model may decode and score alike; plant a difference so that the ratios exist
        saved["results"]["none"]["logp"] = saved["t2_logp"] + (0.01 if router == "stock" else 0.005)
        saved["results"]["none"]["flips"][:, 0, 0] = router == "stock"
        torch.save(saved, args.out)
    runs = {"stock": {"batch": 4, "right": [1, 0, 1], "answers": [[1], [2], [3]]},
            "fp32": {"batch": 4, "right": [1, 1, 0], "answers": [[1], [5], [6]]}}
    (tmp_path / "accuracy.json").write_text(json.dumps({"runs": runs}))
    monkeypatch.setattr(sys, "argv", ["x", "report", "--stock", str(tmp_path / "stock.pt"), "--fp32", str(tmp_path / "fp32.pt"),
                                      "--accuracy", str(tmp_path / "accuracy.json"), "--out", str(tmp_path / "ties.md")])
    study.main()
    data = json.load(open(tmp_path / "ties.json"))
    assert data["mismatch_ratio"] == pytest.approx([0.5] * 3, rel=1e-3)
    assert data["routers"]["stock"]["flips"][0] == pytest.approx(1 / (2 * (steps - 1))) and data["routers"]["fp32"]["flips"][0] == 0
    assert data["routers"]["fp32"]["everything_closed"] == n
    assert data["accuracy"]["fp32"] == {"batch": 4, "right": 2, "questions": 3, "other_tokens": 2, "won": 1, "lost": 1}
    assert "0.50 [0.50, 0.50]x" in capsys.readouterr().out and os.path.exists(tmp_path / "ties.md")
