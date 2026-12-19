"""The analysis of the training experiment on planted runs."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import grpo_report  # noqa: E402

QUESTIONS, STEPS = 400, 3


def write_run(folder, arm, seed, right, gap=0.01, lr=1e-6, steps=STEPS, clipped=None):
    path = folder / f"{arm}_s{seed}"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"arm": arm, "seed": seed, "out": str(path), "lr": lr, "model": "m",
                                                  "questions": 16, "group": 8,
                                                  **({"objective": "clipped", "parts": 2, "clip": 0.2} if clipped else {})}))
    gap = 0.0 if arm == "invariant" else gap
    numbers = dict.fromkeys(("reward", "equal", "flips", "grad_norm", "length", "useful_groups", "sample_s", "train_s",
                             "update_s"), 0.5)
    if clipped:  # share of clipped tokens at the first and the second update
        updates = [{"clipped": c, "same": float(i == 0), "signal": i == 0, "kl": c / 10} for i, c in enumerate(clipped)]
        numbers.update(outside=clipped[0], recompute_s=0.25, checked=100, updates=updates)
    lines = [{"step": 0, "accuracy": 0.0, "questions": QUESTIONS, "right": [0] * QUESTIONS}]
    lines += [{"step": i, "gap_mean": gap, "gap_max": gap, **numbers} for i in range(steps)]
    lines += [{"step": steps, "accuracy": float(np.mean(right)), "questions": QUESTIONS, "right": [int(r) for r in right]}]
    (path / "log.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))


def answers(rng, rate):
    return rng.random(QUESTIONS) < rate


def test_a_planted_gain_is_found_and_equal_arms_are_not(tmp_path):
    rng = np.random.default_rng(1)
    for seed in range(3):
        base = answers(rng, 0.3)
        write_run(tmp_path, "stock", seed, base)
        write_run(tmp_path, "replay", seed, base)
        write_run(tmp_path, "invariant", seed, base | answers(rng, 0.2))  # 14 points more
    runs, config = grpo_report.load(tmp_path)
    text, data = grpo_report.report(runs, config)
    mean, low, high = data["arms"]["invariant"]["against_stock"]["interval"]
    assert 0.10 < mean < 0.18 and 0 < low < mean < high
    assert mean == pytest.approx(np.mean(data["arms"]["invariant"]["against_stock"]["per_seed"]))
    assert data["arms"]["replay"]["against_stock"]["interval"] == (0.0, 0.0, 0.0)
    assert data["arms"]["replay"]["against_stock"]["level"] == pytest.approx(0.975)  # two arms compared
    assert "97.5%" in text and "against_stock" not in data["arms"]["stock"]


def test_the_clipped_objective_adds_its_table_and_the_secondary_comparison(tmp_path):
    rng = np.random.default_rng(6)
    for seed in range(3):
        base = answers(rng, 0.5)
        write_run(tmp_path, "stock", seed, base, clipped=(0.0, 0.02))
        write_run(tmp_path, "direct", seed, base & answers(rng, 0.8), clipped=(0.01, 0.03))  # 10 points fewer
        write_run(tmp_path, "invariant", seed, base, clipped=(0.0, 0.02))
    text, data = grpo_report.report(*grpo_report.load(tmp_path))
    arms = data["arms"]
    assert arms["direct"]["against_stock"]["interval"][2] < 0 < arms["invariant"]["against_direct"]["interval"][1]
    assert arms["invariant"]["against_stock"]["interval"] == (0.0, 0.0, 0.0)
    assert data["per_update"]["direct"] == {"outside": pytest.approx(0.01), "clipped": pytest.approx([0.01, 0.03]), "same_first": 1.0,
                                            "no_signal": 0.5, "recompute_s": 0.25, "checked": 900}
    assert "| direct | 1.000% | 1.000% / 3.000% | 100.00% | 50.0% | 0.25 | 1.75 | 900 |" in text and "Secondary" in text
    # rounding alone is the direct arm's first update, one real update the invariant arm's second
    assert "| no update: rounding only | 9 | 0.001 | 0.001 | 0.50 | 100.0% | 1.00% |" in text
    assert "| 1 update | 9 | 0.002 | 0.002 | 1.00 | 0.0% | 2.00% |" in text and data["noise"]["noise_at_least_one_update"] == 0.0


def test_the_interval_covers_the_truth_and_counts_the_spread_between_seeds():
    rng = np.random.default_rng(2)
    covered = 0
    for trial in range(100):  # many seeds, so that the percentile bootstrap should be close to its level
        effect = rng.normal(0.05, 0.03, size=(20, 1))
        mean, low, high = grpo_report.interval(effect + rng.normal(0, 0.4, (20, 200)), draws=1000, seed=trial)
        covered += low <= 0.05 <= high
    assert covered >= 88
    same, apart = np.full((3, 200), 0.05), np.repeat([[0.0], [0.05], [0.10]], 200, axis=1)
    assert np.allclose(grpo_report.interval(same), 0.05)
    assert grpo_report.interval(apart)[1] == pytest.approx(0.0) and grpo_report.interval(apart)[2] == pytest.approx(0.1)


@pytest.mark.parametrize("change, message", [({"lr": 2e-6}, "different settings"), ({"steps": 2}, "numbers of steps")])
def test_runs_that_cannot_be_compared_are_refused(tmp_path, change, message):
    right = answers(np.random.default_rng(3), 0.5)
    write_run(tmp_path, "stock", 0, right)
    write_run(tmp_path, "replay", 0, right, **change)
    with pytest.raises(AssertionError, match=message):
        grpo_report.load(tmp_path)


def test_unfinished_and_broken_runs_are_refused(tmp_path):
    right = answers(np.random.default_rng(4), 0.5)
    write_run(tmp_path, "invariant", 0, right)
    log = tmp_path / "invariant_s0" / "log.jsonl"
    whole = log.read_text()
    log.write_text("".join(whole.splitlines(keepends=True)[:-1]))
    with pytest.raises(AssertionError, match="final evaluation"):
        grpo_report.load(tmp_path)
    log.write_text(whole.replace('"gap_max": 0.0', '"gap_max": 0.001'))
    with pytest.raises(AssertionError, match="log-probs differ"):
        grpo_report.load(tmp_path)


def test_the_files_are_written(tmp_path, monkeypatch, capsys):
    pytest.importorskip("matplotlib")
    write_run(tmp_path, "stock", 0, answers(np.random.default_rng(5), 0.5))
    monkeypatch.setattr(sys, "argv", ["grpo_report.py", str(tmp_path)])
    grpo_report.main()
    assert {"grpo.md", "grpo.json", "grpo.png"} <= set(os.listdir(tmp_path)) and "stock" in capsys.readouterr().out
