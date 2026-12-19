"""Verdict of step 15 of docs/results_checklist.md: stock against invariant at higher learning rates, by the rules fixed there.

Usage: python3 tools/grpo_harder_report.py <folder with lr<rate>/<arm>_s<seed>/> [1e-6=<folder of step 4>]  -> <folder>/harder.md, .json
"""
import json
import os
import re
import sys

import numpy as np

from grpo_report import PER_RUN, table

ARMS, SEEDS, STEPS = ("stock", "invariant"), (0, 1, 2), 200
DROP, GAIN = 0.10, 0.03
NOT_FINITE = "the gradient is not finite"


def load(folder):
    """{(arm, seed): {"accuracy": [...], "stopped": step or None}}; refuses missing, unfinished or unlike runs."""
    runs, configs = {}, []
    for arm in ARMS:
        for seed in SEEDS:
            path = os.path.join(folder, f"{arm}_s{seed}")
            config = json.load(open(os.path.join(path, "config.json")))
            assert (config["arm"], config["seed"]) == (arm, seed), f"{path} holds another run"
            configs.append({k: v for k, v in config.items() if k not in PER_RUN})
            lines = [json.loads(line) for line in open(os.path.join(path, "log.jsonl"))]
            steps, evals = [x for x in lines if "reward" in x], [x for x in lines if "accuracy" in x]
            assert [x["step"] for x in steps] == list(range(len(steps))), f"{path}: steps missing or repeated"
            stopped = None
            if evals[-1]["step"] != STEPS:
                log = os.path.join(path, "run.log")
                assert os.path.exists(log) and NOT_FINITE in open(log).read(), f"{path} is not finished"
                stopped = len(steps)
            assert arm != "invariant" or all(x["gap_max"] == 0 for x in steps), f"{path}: log-probs differ"
            runs[arm, seed] = {"accuracy": [x["accuracy"] for x in evals], "stopped": stopped}
    assert all(c == configs[0] for c in configs), f"{folder}: the runs have different settings"
    return runs


def collapsed(run):
    return run["stopped"] is not None or max(run["accuracy"]) - run["accuracy"][-1] >= DROP - 1e-9


def verdict(runs):
    broken = {arm: sum(collapsed(runs[arm, s]) for s in SEEDS) for arm in ARMS}
    each = [runs["invariant", s]["accuracy"][-1] - runs["stock", s]["accuracy"][-1] for s in SEEDS]
    mean = float(np.mean(each))
    if broken["invariant"] == 0 and broken["stock"] >= 2:
        text = "signal for invariant: stock collapses, invariant does not"
    elif broken["stock"] == 0 and broken["invariant"] >= 2:
        text = "signal against invariant: invariant collapses, stock does not"
    elif broken["invariant"] >= 2:
        text = "no evidence: the rate is too high for both"
    elif not any(broken.values()) and abs(mean) >= GAIN - 1e-9 and all(d * mean > 0 for d in each):
        text = f"signal {'for' if mean > 0 else 'against'} invariant: higher accuracy in every seed for {'invariant' if mean > 0 else 'stock'}"
    else:
        text = "no signal"
    return {"collapsed": broken, "each_seed": each, "mean": mean, "verdict": text}


def main():
    folder, others = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    found = {m[1]: os.path.join(folder, n) for n in os.listdir(folder) if (m := re.fullmatch(r"lr([\de.-]+)", n))}
    rows, data = [], {}
    for rate, path in sorted({**others, **found}.items(), key=lambda x: float(x[0])):
        runs = load(path)
        data[rate] = v = verdict(runs)
        for arm in ARMS:
            mine = [runs[arm, s] for s in SEEDS]
            rows.append([rate, arm, *(" / ".join(f"{100 * pick(r['accuracy']):.2f}" for r in mine) for pick in (max, lambda a: a[-1])),
                         " / ".join("-" if r["stopped"] is None else str(r["stopped"]) for r in mine), f"{v['collapsed'][arm]} of {len(SEEDS)}",
                         *((f"{100 * v['mean']:+.2f} ({' / '.join(f'{100 * d:+.2f}' for d in v['each_seed'])})",
                            v["verdict"] if rate in found else "earlier runs, for comparison") if arm == "invariant" else ("", ""))])
    text = "\n".join(table(["learning rate", "arm", "best accuracy, each seed", "final", "stopped at step", "collapsed", "minus stock, points", "by the rule"], rows))
    open(os.path.join(folder, "harder.md"), "w").write(text)
    json.dump(data, open(os.path.join(folder, "harder.json"), "w"), indent=1)
    print(text)


if __name__ == "__main__":
    main()
