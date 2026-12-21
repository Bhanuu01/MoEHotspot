"""tools/gpu_bits_report.py and the fingerprints it reads: equal files, and one planted difference of each kind."""
import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gpu_bits_report import report  # noqa: E402
from moe_invariant_check import fingerprint  # noqa: E402

STEPS, LAYERS, EXPERTS, VOCAB = 5, 2, 8, 50


def a_file(seed=0):
    rng = torch.Generator().manual_seed(seed)
    tokens = [torch.randint(VOCAB, (12 + i,), generator=rng) for i in range(4)]
    forwards = {mode: [fingerprint(t, torch.randn(STEPS, VOCAB, generator=rng), torch.randn(LAYERS, STEPS - 1, EXPERTS, generator=rng))
                       for t in tokens] for mode in ("stock", "kernels")}
    return {"model": "/somewhere/m", "env": {}, "top_k": 3, "tokens": tokens, "forwards": forwards}


def test_fingerprint_is_the_log_prob_of_the_next_token_and_sees_one_bit():
    tokens, logits = torch.arange(9), torch.randn(STEPS, VOCAB)
    one = fingerprint(tokens, logits, torch.zeros(LAYERS, STEPS - 1, EXPERTS))
    for row, token in enumerate([4, 5, 6, 7, 8]):
        assert one["logp"][row] == F.log_softmax(logits[row], -1)[token]
    changed = logits.clone()
    changed[2, 7] = torch.nextafter(changed[2, 7], torch.tensor(100.0))
    assert fingerprint(tokens, changed, one["router"])["logits_sha256"] != one["logits_sha256"]


def test_equal_files_are_equal():
    a = a_file()
    for r in report({"x": a, "y": copy.deepcopy(a)})["x / y"].values():
        assert (r["logits_equal"], r["router_equal"], r["logp_equal"], r["logp_gap_max"], r["experts_changed"]) == (4, 4, 1.0, 0.0, 0.0)


def test_each_planted_difference_is_found():
    a, b = a_file(), a_file()
    b["forwards"]["kernels"][1]["logits_sha256"] = "other"
    b["forwards"]["kernels"][2]["logp"][3] += 0.5
    router = b["forwards"]["kernels"][3]["router"]
    router[1, 2] = torch.arange(EXPERTS).float()
    a["forwards"]["kernels"][3]["router"][1, 2] = -torch.arange(EXPERTS).float()
    r = report({"x": a, "y": b})["x / y"]
    assert r["stock"]["logits_equal"] == r["stock"]["router_equal"] == 4
    assert (r["kernels"]["logits_equal"], r["kernels"]["router_equal"]) == (3, 3)
    assert r["kernels"]["logp_gap_max"] == pytest.approx(0.5, abs=1e-5)
    assert r["kernels"]["logp_equal"] == pytest.approx(1 - 1 / (4 * STEPS))
    assert r["kernels"]["experts_changed"] == pytest.approx(1 / (4 * LAYERS * (STEPS - 1)))


def test_same_bits_accepts_changed_stock_and_refuses_a_changed_invariant_forward(tmp_path, monkeypatch, capsys):
    import same_bits
    before, after, broken = a_file(), a_file(), a_file()
    after["forwards"]["stock"][0]["logits_sha256"] = broken["forwards"]["kernels"][0]["logits_sha256"] = "other"
    for name, f in (("before", before), ("after", after), ("broken", broken)):
        torch.save(f, tmp_path / name)
    run = lambda name: monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "before"), str(tmp_path / name), "--out", str(tmp_path / f"{name}.txt")])
    run("after")
    same_bits.main()
    assert "stock: 3 of 4" in capsys.readouterr().out and "invariant: 4 of 4" in (tmp_path / "after.txt").read_text()
    run("broken")
    with pytest.raises(SystemExit, match="bits changed"):
        same_bits.main()
    assert not (tmp_path / "broken.txt").exists()


def test_other_sequences_are_refused():
    with pytest.raises(SystemExit, match="other sequences"):
        report({"x": a_file(0), "y": a_file(1)})
