"""Step 18 of docs/results_checklist.md: training with vLLM's samples against step 4's runs, where Transformers drew them.

Three comparisons of the greedy test accuracy after the last step, paired by seed and question: vLLM's samples without
correction minus Transformers' samples (`stock`), the same minus the run without any mismatch (`invariant`), and with
importance weights minus without. The interval resamples seeds and questions; the verdict is the rule fixed before the runs.

Usage: python3 tools/grpo_vllm_report.py <folder with stock_s*, corrected_s*> <folder of step 4> [--out <folder>]   -> grpo_vllm.md, .json
"""
import argparse
import json
import os

import numpy as np

from grpo_harder_report import DROP, GAIN
from grpo_report import interval, load, table

SEEDS = (0, 1, 2)
FREE = ("sampler", "instruction")  # settings step 4 did not have yet
WRONG_WEIGHTS = 0.1  # mean |log-prob gap| of a step; vLLM with the trainer's weights stays near 0.025


def final(runs, arm, seed):
    return np.array(runs[arm, seed]["evals"][-1]["right"], float)


def collapsed(runs, arm, seed):
    accuracy = [e["accuracy"] for e in runs[arm, seed]["evals"]]
    return max(accuracy) - accuracy[-1] >= DROP - 1e-9


def compare(a, b):
    """``a`` and ``b``: (runs, arm). Final accuracy of a minus b, and the verdict."""
    d = np.stack([final(*a, s) - final(*b, s) for s in SEEDS])
    each, broken = d.mean(1).tolist(), [sum(collapsed(*x, s) for s in SEEDS) for x in (a, b)]
    mean = float(np.mean(each))
    if max(broken) >= 2 and min(broken) == 0:
        verdict = f"signal: only {'the first' if broken[0] else 'the second'} collapses"
    elif abs(mean) >= GAIN - 1e-9 and all(x * mean > 0 for x in each):
        verdict = f"signal: {'the first' if mean > 0 else 'the second'} is better in every seed"
    else:
        verdict = "no signal"
    return {"each_seed": each, "interval": interval(d, 1 - 0.05 / 3), "collapsed": broken, "verdict": verdict}


def gaps(runs, arm):
    steps = [s for seed in SEEDS for s in runs[arm, seed]["steps"]]
    return {"gap_mean": float(np.mean([s["gap_mean"] for s in steps])), "largest_step_mean": max(s["gap_mean"] for s in steps),
            "outside": float(np.mean([s["outside"] for s in steps])) if "outside" in steps[0] else None,
            "seconds": {k: float(np.mean([s[k] for s in steps])) for k in ("push_s", "load_s", "generate_s", "rest_s", "sample_s", "train_s", "update_s") if k in steps[0]}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("step4")
    ap.add_argument("--out")
    args = ap.parse_args()
    (new, settings), (old, before) = load(args.folder), load(args.step4)
    assert settings["sampler"] == "vllm", "these runs did not sample with vLLM"
    # objective, parts and the like came after step 4's first runs; what both have must be equal
    other = {k for k in settings.keys() & before.keys() if settings[k] != before[k]} - set(FREE)
    assert not other, f"settings differ from step 4's: {sorted(other)}"
    missing = [(arm, s) for arm in ("stock", "corrected") for s in SEEDS if (arm, s) not in new]
    assert not missing, f"runs are missing: {missing}"
    found = {arm: gaps(new, arm) for arm in ("stock", "corrected")}
    assert max(g["largest_step_mean"] for g in found.values()) < WRONG_WEIGHTS, "a step's gap is too large: vLLM had other weights"
    found = {"vLLM samples, stock": found["stock"], "vLLM samples, corrected": found["corrected"], "step 4, stock": gaps(old, "stock"), "step 4, invariant": gaps(old, "invariant")}
    results = {"vLLM samples, stock - step 4, stock": compare((new, "stock"), (old, "stock")),
               "vLLM samples, stock - step 4, invariant": compare((new, "stock"), (old, "invariant")),
               "vLLM samples, corrected - vLLM samples, stock": compare((new, "corrected"), (new, "stock"))}
    points = lambda x: f"{100 * x:+.2f}"
    lines = ["### vLLM as the sampler", "", f"Final greedy accuracy on {len(final(new, 'stock', 0)):,} test questions, points; brackets: "
             f"{100 * (1 - 0.05 / 3):.1f}% interval, seeds and questions resampled.", ""]
    lines += table(["comparison", "difference", "each seed", "collapsed, first / second", "by the rule"],
                   [[name, "{} [{}, {}]".format(*map(points, r["interval"])), " / ".join(map(points, r["each_seed"])),
                     " / ".join(f"{n} of {len(SEEDS)}" for n in r["collapsed"]), r["verdict"]] for name, r in results.items()])
    lines += table(["runs", "final accuracy, each seed", "log-prob gap, mean", "largest mean of a step", "seconds per step"],
                   [[name, " / ".join(f"{100 * final(runs, arm, s).mean():.2f}" for s in SEEDS), f"{g['gap_mean']:.4f}", f"{g['largest_step_mean']:.4f}",
                     ", ".join(f"{k[:-2]} {v:.2f}" for k, v in g["seconds"].items())]
                    for (name, g), (runs, arm) in zip(found.items(), ((new, "stock"), (new, "corrected"), (old, "stock"), (old, "invariant")))])
    out = args.out or args.folder
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "grpo_vllm.md"), "w").write("\n".join(lines))
    json.dump({"comparisons": results, "gaps": found}, open(os.path.join(out, "grpo_vllm.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
