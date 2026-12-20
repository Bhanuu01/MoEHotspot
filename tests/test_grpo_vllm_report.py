"""tools/grpo_vllm_report.py on runs made up so that every number can be worked out by hand."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import grpo_vllm_report as report  # noqa: E402


def write(folder, arm, seed, right, gap=0.0, sampler=None, peak=None, **settings):
    """One run of one step; ``right``: correct answers of 100 at the end, ``peak``: at the evaluation before."""
    path = folder / f"{arm}_s{seed}"
    path.mkdir(parents=True)
    config = {"arm": arm, "seed": seed, "out": str(path), "lr": 1e-6, **({"sampler": sampler, "instruction": "x"} if sampler else {}), **settings}
    (path / "config.json").write_text(json.dumps(config))
    marks = lambda n: {"accuracy": n / 100, "questions": 100, "right": [1] * n + [0] * (100 - n)}
    times = {"push_s": 1.0, "load_s": 2.0, "generate_s": 3.0} if sampler else {}
    step = {"step": 0, "reward": 0.5, "gap_mean": gap, "gap_max": gap, "train_s": 1.5, "sample_s": 6.0, **times}
    (path / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ({"step": 0, **marks(peak or right)}, step, {"step": 1, **marks(right)})))


def run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "new"), str(tmp_path / "old")])
    report.main()
    return capsys.readouterr().out, json.load(open(tmp_path / "new" / "grpo_vllm.json"))


def test_differences_verdicts_and_gaps(tmp_path, monkeypatch, capsys):
    for seed, (stock, corrected, old, invariant) in enumerate(((50, 54, 51, 53), (52, 55, 50, 56), (48, 52, 49, 51))):
        write(tmp_path / "new", "stock", seed, stock, gap=0.02, sampler="vllm")
        write(tmp_path / "new", "corrected", seed, corrected, gap=0.03, sampler="vllm")
        write(tmp_path / "old", "stock", seed, old, gap=0.01)
        write(tmp_path / "old", "invariant", seed, invariant)
    text, data = run(tmp_path, monkeypatch, capsys)
    plain, exact, corrected = data["comparisons"].values()
    assert plain["each_seed"] == pytest.approx([-0.01, 0.02, -0.01]) and plain["verdict"] == "no signal"
    assert exact["each_seed"] == pytest.approx([-0.03, -0.04, -0.03]) and exact["verdict"] == "signal: the second is better in every seed"
    assert corrected["interval"][0] == pytest.approx(11 / 300) and corrected["verdict"] == "signal: the first is better in every seed"
    assert corrected["interval"][1] < 11 / 300 < corrected["interval"][2]
    assert data["gaps"]["vLLM samples, corrected"]["gap_mean"] == pytest.approx(0.03) and "| 50.00 / 52.00 / 48.00 | 0.0200 | 0.0200 | push 1.00, load 2.00, generate 3.00, sample 6.00, train 1.50 |" in text


def test_a_collapse_on_one_side_is_a_signal_and_bad_runs_are_refused(tmp_path, monkeypatch, capsys):
    for seed in range(3):
        write(tmp_path / "new", "stock", seed, 40, sampler="vllm", peak=50 if seed else 45)  # collapsed for seeds 1 and 2
        write(tmp_path / "new", "corrected", seed, 40, sampler="vllm")
        write(tmp_path / "old", "stock", seed, 40)
        write(tmp_path / "old", "invariant", seed, 40)
    _, data = run(tmp_path, monkeypatch, capsys)
    assert [c["verdict"] for c in data["comparisons"].values()] == ["signal: only the first collapses"] * 2 + ["signal: only the second collapses"]
    assert data["comparisons"]["vLLM samples, stock - step 4, stock"]["collapsed"] == [2, 0]
    write(tmp_path / "old", "stock", 3, 40, gap=0.5)
    run(tmp_path, monkeypatch, capsys)  # a fourth seed of step 4 is not used
    for seed in range(3):
        for arm in ("stock", "corrected"):
            write(tmp_path / "gap", arm, seed, 40, sampler="vllm", gap=0.2)
            write(tmp_path / "rate", arm, seed, 40, sampler="vllm", lr=2e-6)
    for name, message in (("gap", "other weights"), ("rate", "settings differ")):
        monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / name), str(tmp_path / "old")])
        with pytest.raises(AssertionError, match=message):
            report.main()
