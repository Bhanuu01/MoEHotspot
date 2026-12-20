"""Tables and figure of the training experiments (moe_grpo.py, steps 4 and 6 of docs/results_checklist.md).

Primary result: greedy test accuracy after the last step, each arm minus `stock`, paired by seed and by question.
The interval resamples seeds and questions together; with k arms compared, each interval is at 1 - 0.05/k.
A handful of seeds is few for a bootstrap, so every seed's difference is printed as well. Secondary, with the
clipped objective: `invariant` minus `direct`, which differ only in whether the sampler's log-probs are exact.

Usage: python3 tools/grpo_report.py <folder with <arm>_s<seed>/>   -> <folder>/grpo.md, grpo.json, grpo.png
"""
import json
import os
import re
import sys

import numpy as np

COLOURS = {"stock": "#555555", "corrected": "#c77700", "direct": "#b0413e", "invariant": "#1f6fb4", "replay": "#3a8f5c"}
ARMS = tuple(COLOURS)
PER_RUN = {"arm", "seed", "out"}


def table(head, rows):
    return ["| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows)] + [""]


def load(folder):
    """{(arm, seed): {"steps": [...], "evals": [...]}}; refuses runs that cannot be compared."""
    runs, configs = {}, {}
    for name in sorted(os.listdir(folder)):
        found = re.fullmatch(r"([a-z]+)_s(\d+)", name)
        if not found or found[1] not in ARMS:
            continue
        key = found[1], int(found[2])
        config = json.load(open(os.path.join(folder, name, "config.json")))
        assert (config["arm"], config["seed"]) == key, f"{name} holds another run"
        configs[key] = {k: v for k, v in config.items() if k not in PER_RUN}
        lines = [json.loads(line) for line in open(os.path.join(folder, name, "log.jsonl"))]
        steps = [line for line in lines if "reward" in line]
        assert [line["step"] for line in steps] == list(range(len(steps))), f"{name}: steps missing or repeated"
        runs[key] = {"steps": steps, "evals": [line for line in lines if "accuracy" in line]}
    assert runs, f"no runs in {folder}"
    first = next(iter(configs.values()))
    assert all(c == first for c in configs.values()), "the runs have different settings"
    assert len({len(r["steps"]) for r in runs.values()}) == 1, "the runs have different numbers of steps"
    assert all(r["evals"][-1]["step"] == len(r["steps"]) for r in runs.values()), "a run has no final evaluation"
    for (arm, seed), r in runs.items():
        assert arm != "invariant" or all(s["gap_max"] == 0 for s in r["steps"]), f"invariant_s{seed}: log-probs differ"
    return runs, first


def interval(difference, level=0.95, draws=20_000, seed=0):
    """Mean and percentile interval of a (seeds, questions) array, both resampled."""
    rng = np.random.default_rng(seed)
    seeds, questions = difference.shape
    # How often each question is drawn is all a resampled mean needs.
    weight = rng.multinomial(questions, np.full(questions, 1 / questions), size=draws) / questions
    per_seed = weight @ difference.T
    picked = np.take_along_axis(per_seed, rng.integers(seeds, size=(draws, seeds)), axis=1).mean(1)
    low, high = np.quantile(picked, [(1 - level) / 2, (1 + level) / 2])
    return float(difference.mean()), float(low), float(high)


def compare(runs):
    """Each arm against stock on the seeds both have, and each arm against its own start."""
    last = {k: np.array(r["evals"][-1]["right"], float) for k, r in runs.items()}
    start = {k: np.array(r["evals"][0]["right"], float) for k, r in runs.items()}
    arms = [a for a in ARMS if any(k[0] == a for k in runs)]
    others, result = [a for a in arms if a != "stock"], {}
    for arm in arms:
        seeds = [s for a, s in runs if a == arm]
        gain = np.stack([last[arm, s] - start[arm, s] for s in seeds])
        result[arm] = {"seeds": seeds, "start": float(np.mean([start[arm, s].mean() for s in seeds])),
                       "final": [float(last[arm, s].mean()) for s in seeds], "gain": interval(gain)}
        shared = [s for s in seeds if ("stock", s) in runs]
        if arm != "stock" and shared:
            d = np.stack([last[arm, s] - last["stock", s] for s in shared])
            result[arm]["against_stock"] = {"per_seed": d.mean(1).tolist(), "level": 1 - 0.05 / len(others),
                                            "interval": interval(d, 1 - 0.05 / len(others))}
    both = [s for a, s in runs if a == "direct" and ("invariant", s) in runs]
    if both:
        d = np.stack([last["invariant", s] - last["direct", s] for s in both])
        result["invariant"]["against_direct"] = {"per_seed": d.mean(1).tolist(), "level": 0.95, "interval": interval(d)}
    return result


def per_step(runs, arm):
    """Means over all steps and seeds of one arm; the largest for gap_max."""
    steps = [s for (a, _), r in runs.items() if a == arm for s in r["steps"]]
    mean = lambda k: None if steps[0][k] is None else float(np.mean([s[k] for s in steps]))  # vLLM does not tell its expert choices
    return {"gap_max": max(s["gap_max"] for s in steps), "peak_gib": max(s.get("peak_gib", 0) for s in steps),
            **{k: mean(k) for k in ("reward", "gap_mean", "equal", "flips", "grad_norm", "length", "useful_groups",
                                    "sample_s", "train_s", "update_s")}}


def per_update(runs, arm):
    """What only the clipped objective has: how far the ratios are from 1."""
    steps = [s for (a, _), r in runs.items() if a == arm for s in r["steps"]]
    updates = [[s["updates"][i] for s in steps] for i in range(len(steps[0]["updates"]))]
    return {"outside": float(np.mean([s["outside"] for s in steps])), "recompute_s": float(np.mean([s["recompute_s"] for s in steps])),
            "checked": sum(s["checked"] for s in steps),
            "clipped": [float(np.mean([u["clipped"] for u in one])) for one in updates],
            "same_first": float(np.mean([u["same"] for u in updates[0]])),
            "no_signal": float(np.mean([not u["signal"] for one in updates for u in one]))}


def noise(runs):
    """The mismatch before any update (`direct`) next to the change real updates make (`invariant`, which has no mismatch)."""
    seeds = sorted(s for a, s in runs if a == "direct" and ("invariant", s) in runs)
    pick = lambda arm, i: [step["updates"][i] for s in seeds for step in runs[arm, s]["steps"]]
    parts = len(runs["invariant", seeds[0]]["steps"][0]["updates"])
    sets = [("no update: rounding only", pick("direct", 0))] + [(f"{i} update{'s' * (i > 1)}", pick("invariant", i)) for i in range(1, parts)]
    rows = [{"change": name, "steps": len(found), **{k: float(np.mean([u[k] for u in found])) for k in ("kl", "same", "clipped")},
             "kl_median": float(np.median([u["kl"] for u in found]))} for name, found in sets]
    larger = float(np.mean([a["kl"] >= b["kl"] for a, b in zip(sets[0][1], sets[1][1])])) if parts > 1 else None
    return {"rows": rows, "noise_at_least_one_update": larger}


def report(runs, config):
    result, points = compare(runs), lambda x: f"{100 * x:+.2f}"
    count, steps = runs[next(iter(runs))]["evals"][-1]["questions"], len(next(iter(runs.values()))["steps"])
    clipped = config.get("objective") == "clipped"
    out = [f"### GRPO on {os.path.basename(config['model'])}, {steps} steps", "",
           f"{config['questions']} questions x {config['group']} samples per step, learning rate {config['lr']}, "
           f"{count} held-out test questions, greedy.", *([] if not clipped else [
               f"Clipped objective, ratio 1 +- {config['clip']}, {config['parts']} updates per batch on separate questions. "
               "Log-prob gap, equal tokens and expert choices: first part of each batch, before any update."]), "",
           "Accuracy after the last step, in points; brackets: seeds and questions resampled.", ""]
    rows = []
    for arm, r in result.items():
        d = r.get("against_stock")
        rows.append([arm, len(r["seeds"]), f"{100 * r['start']:.2f}", " / ".join(f"{100 * x:.2f}" for x in r["final"]),
                     "{} [{}, {}]".format(*map(points, r["gain"])),
                     "{} [{}, {}]".format(*map(points, d["interval"])) if d else "-",
                     " / ".join(map(points, d["per_seed"])) if d else "-"])
    level = next((100 * r["against_stock"]["level"] for r in result.values() if "against_stock" in r), 95)
    out += table(["arm", "seeds", "before training", "after, each seed", "gain [95%]", f"minus stock [{level:.1f}%]",
                  "minus stock, each seed"], rows)
    if "against_direct" in result.get("invariant", {}):
        d = result["invariant"]["against_direct"]
        out += ["Secondary: `invariant` minus `direct` {} [{}, {}] (95%); each seed {}.".format(
            *map(points, d["interval"]), " / ".join(map(points, d["per_seed"]))), ""]
    out += ["Per training step, mean over steps and seeds.", ""]
    each = {arm: per_step(runs, arm) for arm in result}
    out += table(["arm", "reward", "log-prob gap, mean", "largest", "tokens with equal log-prob", "expert choices changed",
                  "gradient norm", "tokens per answer", "sampling, s", "training, s", "update, s", "peak GiB"],
                 [[arm, f"{e['reward']:.4f}", f"{e['gap_mean']:.4g}", f"{e['gap_max']:.3g}", f"{100 * e['equal']:.2f}%",
                   "-" if e["flips"] is None else f"{100 * e['flips']:.2f}%", f"{e['grad_norm']:.3g}", f"{e['length']:.0f}", f"{e['sample_s']:.1f}",
                   f"{e['train_s']:.1f}", f"{e['update_s']:.2f}", f"{e['peak_gib']:.0f}"] for arm, e in each.items()])
    data = {"config": config, "steps": steps, "arms": result, "per_step": each}
    if clipped:
        data["per_update"] = {arm: per_update(runs, arm) for arm in result}
        out += ["Ratios. Outside: p_trainer / p_sampler out of the clip range before any update. Clipped: p_now / p_old out of it.", ""]
        out += table(["arm", "tokens outside", "tokens clipped, each update", "ratio exactly 1 at the first update",
                      "updates without a signal", "recompute, s", "all, s per step", "tokens checked for equal bits"],
                     [[arm, f"{100 * u['outside']:.3f}%", " / ".join(f"{100 * x:.3f}%" for x in u["clipped"]),
                       f"{100 * u['same_first']:.2f}%", f"{100 * u['no_signal']:.1f}%", f"{u['recompute_s']:.2f}",
                       f"{sum(each[arm][k] for k in ('sample_s', 'train_s', 'update_s')) + u['recompute_s']:.2f}",
                       f"{u['checked']:,}"] for arm, u in data["per_update"].items()])
        if "direct" in result and "invariant" in result and config["parts"] > 1:
            data["noise"] = n = noise(runs)
            first = n["rows"][1]["kl"]
            out += ["How large the mismatch is: p_now against the sampler's log-probs, rounding alone (`direct`, before its first update) "
                    "and real updates alone (`invariant`).", ""]
            out += table(["change since sampling", "steps", "KL, mean", "KL, median", "KL / one update", "ratio exactly 1", "tokens clipped"],
                         [[r["change"], r["steps"], f"{r['kl']:.3g}", f"{r['kl_median']:.3g}", f"{r['kl'] / first:.2f}", f"{100 * r['same']:.1f}%",
                           f"{100 * r['clipped']:.2f}%"] for r in n["rows"]])
            out += [f"In {100 * n['noise_at_least_one_update']:.1f}% of the steps rounding changed the probabilities at least as much (KL) as one update.", ""]
    return "\n".join(out), data


def figure(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for arm, colour in COLOURS.items():
        mine = [r for (a, _), r in sorted(runs.items()) if a == arm]
        if not mine:
            continue
        x = [e["step"] for e in mine[0]["evals"]]
        y = 100 * np.array([[e["accuracy"] for e in r["evals"]] for r in mine])
        for one in y:
            axes[0].plot(x, one, color=colour, lw=0.7, alpha=0.4)
        axes[0].plot(x, y.mean(0), color=colour, lw=2, label=arm)
        gap = np.array([[s["gap_mean"] for s in r["steps"]] for r in mine]).mean(0)
        axes[1].plot(gap, color=colour, lw=1.2, label=arm)
    axes[0].set(xlabel="training step", ylabel="greedy test accuracy (%)", title="Accuracy (thin: each seed)")
    axes[1].set(xlabel="training step", ylabel="mean |log-prob difference|", title="Sampler against trainer")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    folder = sys.argv[1]
    runs, config = load(folder)
    text, data = report(runs, config)
    open(os.path.join(folder, "grpo.md"), "w").write(text + "\n")
    json.dump(data, open(os.path.join(folder, "grpo.json"), "w"), indent=1)
    figure(runs, os.path.join(folder, "grpo.png"))
    print(text)


if __name__ == "__main__":
    main()
