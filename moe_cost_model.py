"""Analytical cost model for the decode MoE paths, fitted and validated on H200 timings.

For a path p and n decode tokens (top-2 of 8 experts), the predicted layer time is

    T_p(n) = a_p * bytes_p(n) + c0_p + c1_p * routes(n)

bytes_p(n) is the expected expert-weight traffic, from the routing structure only
(Monte Carlo over random distinct top-2 routes, 4000 draws):
    stock (grouped_mm)          W * active_experts(n)
    small-tc (per route)        W * routes(n)               (each route streams its expert)
    grouped-small / fused       W * sum_e ceil(count_e / BLOCK_M)   (BLOCK_M as in the code)
    grouped (large-M kernel)    W * sum_e ceil(count_e / 32)
where W = 3 * hidden * intermediate * 2 bytes is one expert's BF16 weights.
a_p is an effective inverse bandwidth, c0_p a fixed per-layer cost (launches, sort,
combine) and c1_p a per-route cost. The three coefficients per path are fitted by
non-negative least squares on --train token counts only; every other measured count
is held out. Reported: per-path fit, held-out error, predicted vs measured switch
points, and the per-layer time of three policies over the held-out counts: the
model's argmin, the oracle (measured fastest path) and the best single fixed path.

Usage:  python moe_cost_model.py PATHS_DECODE_CSV [--train 1,4,16,64] [--plot out.png]
"""

import argparse
import csv
import math
from collections import defaultdict

import numpy as np
from scipy.optimize import nnls

HIDDEN, INTER, EXPERTS, TOP_K = 4096, 14336, 8, 2
W = 3 * HIDDEN * INTER * 2
PATHS = ("stock", "small-tc", "grouped-small", "grouped-small-fused", "grouped")


def fused_block_m(routes):
    return 16 if routes <= 64 else 32 if routes <= 128 else 64


def expected_bytes(n, draws=4000, seed=0):
    rng = np.random.default_rng(seed + n)
    totals = defaultdict(float)
    routes = TOP_K * n
    for _ in range(draws):
        ids = np.argsort(rng.random((n, EXPERTS)), axis=1)[:, :TOP_K].reshape(-1)
        counts = np.bincount(ids, minlength=EXPERTS)
        active = int((counts > 0).sum())
        totals["stock"] += W * active
        totals["small-tc"] += W * routes
        totals["grouped-small"] += W * sum(math.ceil(c / 16) for c in counts)
        bm = fused_block_m(routes)
        totals["grouped-small-fused"] += W * sum(math.ceil(c / bm) for c in counts)
        totals["grouped"] += W * sum(math.ceil(c / 32) for c in counts)
    return {p: v / draws for p, v in totals.items()}


def features(path, n, cache):
    if n not in cache:
        cache[n] = expected_bytes(n)
    return np.array([cache[n][path] / 1e9, 1.0, TOP_K * n])  # GB, 1, routes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--train", default="1,4,16,64")
    parser.add_argument("--plot", default="")
    args = parser.parse_args()
    measured = defaultdict(dict)
    for row in csv.DictReader(open(args.csv)):
        if row["mode"] == "decode" and row.get("us"):
            measured[row["path"]][int(row["tokens"])] = float(row["us"])
    train = [int(v) for v in args.train.split(",")]
    cache = {}
    coef = {}
    print(f"Expert weights W = {W / 1e6:.1f} MB; training token counts {train}; "
          f"all other measured counts are held out.\n")
    print("| path | a (us/GB) -> eff. GB/s | c0 us | c1 us/route | train MAPE | held-out MAPE | held-out max err |")
    print("|---|---|---|---|---|---|---|")
    for path in PATHS:
        points = measured.get(path, {})
        tr = [n for n in train if n in points]
        if len(tr) < 3:
            continue
        x = np.array([features(path, n, cache) for n in tr])
        y = np.array([points[n] for n in tr])
        coef[path], _ = nnls(x, y)
        held = [n for n in sorted(points) if n not in train]
        def err(ns):
            e = [abs(features(path, n, cache) @ coef[path] - points[n]) / points[n] for n in ns]
            return (100 * np.mean(e), 100 * max(e)) if e else (float("nan"), float("nan"))
        a, c0, c1 = coef[path]
        bw = 1e6 / a if a > 0 else float("inf")
        print(f"| {path} | {a:.1f} -> {bw:.0f} | {c0:.1f} | {c1:.2f} | {err(tr)[0]:.1f}% | "
              f"{err(held)[0]:.1f}% | {err(held)[1]:.1f}% |")

    counts = sorted(set.intersection(*(set(measured[p]) for p in coef if p != "grouped-small-fused")))
    def predicted(path, n):
        return float(features(path, n, cache) @ coef[path])
    candidates = lambda n: [p for p in coef if p != "stock" and n in measured[p]]
    print("\n| tokens | held out | measured fastest | model picks | measured us of pick | oracle us | regret |")
    print("|---|---|---|---|---|---|---|")
    totals = defaultdict(float)
    held_counts = [n for n in counts if n not in train]
    for n in counts:
        cands = candidates(n)
        oracle = min(cands, key=lambda p: measured[p][n])
        pick = min(cands, key=lambda p: predicted(p, n))
        regret = measured[pick][n] / measured[oracle][n] - 1
        print(f"| {n} | {'yes' if n not in train else 'no'} | {oracle} | {pick} | "
              f"{measured[pick][n]:.1f} | {measured[oracle][n]:.1f} | {100 * regret:.1f}% |")
        if n in held_counts:
            totals["model policy"] += measured[pick][n]
            totals["oracle"] += measured[oracle][n]
    fixed = {p: sum(measured[p][n] for n in held_counts) for p in coef
             if p != "stock" and all(n in measured[p] for n in held_counts)}
    best_fixed = min(fixed, key=fixed.get)
    totals[f"best fixed ({best_fixed})"] = fixed[best_fixed]
    totals["stock"] = sum(measured["stock"][n] for n in held_counts)
    print(f"\nSummed per-layer time over held-out counts {held_counts}:")
    for name, total in totals.items():
        print(f"  {name}: {total:.1f} us ({total / totals['oracle']:.3f}x oracle)")

    print("\nSwitch points (smallest token count where the second path becomes faster):")
    grid = range(1, 129)
    for a_path, b_path in (("small-tc", "grouped-small-fused"), ("grouped-small-fused", "grouped"),
                           ("small-tc", "grouped-small"), ("grouped-small", "grouped")):
        if a_path not in coef or b_path not in coef:
            continue
        pred = next((n for n in grid if predicted(b_path, n) < predicted(a_path, n)), None)
        common = sorted(set(measured[a_path]) & set(measured[b_path]))
        meas = next((n for n in common if measured[b_path][n] < measured[a_path][n]), None)
        print(f"  {a_path} -> {b_path}: model {pred}, measured {meas} (measured grid {common})")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        colors = dict(zip(PATHS, ("#888888", "#1b9e77", "#7570b3", "#d95f02", "#e7298a")))
        dense = np.arange(1, 129)
        for path in coef:
            ax.plot(dense, [predicted(path, n) for n in dense], color=colors[path], lw=1.2,
                    label=f"{path} (model)")
            ns = sorted(measured[path])
            ax.scatter(ns, [measured[path][n] for n in ns], color=colors[path], s=18,
                       marker="o", edgecolors=["k" if n in train else "none" for n in ns])
        ax.set_xscale("log", base=2)
        ax.set_xlabel("decode tokens in the MoE call (batch size)")
        ax.set_ylabel("MoE layer time (us, CUDA graph)")
        ax.set_title("Cost model (lines) vs measured (dots; outlined = training points), H200")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"\nSaved {args.plot}")


if __name__ == "__main__":
    main()
