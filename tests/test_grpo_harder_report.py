"""tools/grpo_harder_report.py: the rules of step 15 on planted runs."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import grpo_harder_report as harder  # noqa: E402


def plant(folder, final, best=0.5, stopped=(), log="FloatingPointError: the gradient is not finite", gap=0.0):
    """final: {arm: three final accuracies}"""
    for arm, values in final.items():
        for seed, value in enumerate(values):
            path = folder / f"{arm}_s{seed}"
            path.mkdir(parents=True)
            steps = 30 if (arm, seed) in stopped else 200
            (path / "config.json").write_text(json.dumps({"arm": arm, "seed": seed, "out": str(path), "lr": 1}))
            lines = [{"step": s, "reward": 0.5, "gap_max": gap} for s in range(steps)]
            evals = [{"step": 0, "accuracy": best}, {"step": 20 if steps == 30 else 200, "accuracy": value}]
            (path / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines + evals))
            (path / "run.log").write_text(log if steps == 30 else "")


@pytest.mark.parametrize("stock, invariant, stopped, start", [
    ([.1, .4, .5], [.5, .5, .5], (), "signal for invariant: stock"),        # exactly 10 points is a collapse
    ([.1, .41, .5], [.5, .5, .5], (), "no signal"),                         # one collapse is not enough
    ([.5, .5, .1], [.5, .5, .5], [("stock", 0)], "signal for invariant: stock"),
    ([.5, .5, .5], [.1, .1, .5], (), "signal against invariant: invariant"),
    ([.1, .1, .1], [.1, .1, .5], (), "no evidence"),
    ([.1, .1, .1], [.1, .5, .5], (), "no signal"),
    ([.5, .5, .5], [.53, .52, .54], (), "signal for invariant: higher"),
    ([.5, .5, .5], [.6, .6, .49], (), "no signal"),                         # not in every seed
    ([.5, .5, .5], [.52, .52, .52], (), "no signal"),                       # too small
    ([.54, .54, .54], [.5, .5, .5], (), "signal against invariant: higher"),
])
def test_the_rules(tmp_path, stock, invariant, stopped, start):
    plant(tmp_path, {"stock": stock, "invariant": invariant}, stopped=stopped)
    assert harder.verdict(harder.load(tmp_path))["verdict"].startswith(start)


def test_a_run_that_ended_otherwise_or_lost_its_bits_is_refused(tmp_path):
    same = {"stock": [.5] * 3, "invariant": [.5] * 3}
    plant(tmp_path / "a", same, stopped=[("stock", 1)], log="out of memory")
    with pytest.raises(AssertionError, match="not finished"):
        harder.load(tmp_path / "a")
    plant(tmp_path / "b", same, gap=0.1)
    with pytest.raises(AssertionError, match="log-probs differ"):
        harder.load(tmp_path / "b")


def test_the_files_are_written(tmp_path, monkeypatch, capsys):
    plant(tmp_path / "new" / "lr1e-5", {"stock": [.1] * 3, "invariant": [.5] * 3})
    plant(tmp_path / "old", {"stock": [.5] * 3, "invariant": [.5] * 3})
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "new"), f"1e-6={tmp_path / 'old'}"])
    harder.main()
    text = capsys.readouterr().out
    assert "earlier runs" in text and "stock collapses" in text and (tmp_path / "new" / "harder.md").exists()
