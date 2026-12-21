"""Stacked-bar figure and summary table from moe_step_profile.py output.

Graph-traced kernel times are inflated a few percent by profiler tracing inside CUDA
graphs (their sum exceeds the event-timed step), so each bar shows category shares of
the traced kernel sum, scaled to the measured (untraced) graph step time.
Usage: python plot_step_profile.py PROFILE.csv OUT.png
"""
import csv
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CATS = ("moe experts", "attention", "moe router/other", "norms", "lm_head", "other")
COLORS = ("#d95f02", "#4c72b0", "#8172b2", "#55a868", "#937860", "#bbbbbb")
data = defaultdict(dict)
step = {}
bw = {}
for row in csv.DictReader(open(sys.argv[1])):
    key = (int(row["batch"]), row["impl"])
    step[key] = float(row["step_us"])
    if row["category"] in CATS:
        data[key][row["category"]] = float(row["graph_us"])
    elif row["category"] == "moe bandwidth GB/s":
        bw[key] = (float(row["graph_us"]), float(row["eager_us"].split()[0]))
keys = sorted(data, key=lambda k: (k[0], k[1] != "stock+graph"))
print("| batch | impl | step ms | " + " | ".join(f"{c} %" for c in CATS) + " | MoE expert ms | MoE GB/s (% of 4.8 TB/s) |")
print("|---" * (5 + len(CATS)) + "|")
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, key in enumerate(keys):
    total = sum(data[key].values())
    bottom = 0.0
    shares = {c: data[key].get(c, 0.0) / total for c in CATS}
    for c, color in zip(CATS, COLORS):
        h = shares[c] * step[key] / 1000
        ax.bar(i, h, bottom=bottom, color=color, label=c if i == 0 else None, width=0.7)
        bottom += h
    moe_ms = shares["moe experts"] * step[key] / 1000
    gbs = bw[key][1] / (moe_ms / 1000)
    print(f"| {key[0]} | {key[1]} | {step[key] / 1000:.2f} | " + " | ".join(f"{100 * shares[c]:.1f}" for c in CATS)
          + f" | {moe_ms:.2f} | {gbs:.0f} ({100 * gbs / 4800:.0f}%) |")
ax.set_xticks(range(len(keys)))
ax.set_xticklabels([f"b{b}\n{'stock' if 'stock' in impl else 'ours'}" for b, impl in keys], fontsize=8)
ax.set_ylabel("decode step time (ms, CUDA graph)")
ax.set_title("Where one Mixtral decode step spends GPU time (H200, prompt 128)")
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=150)
print(f"Saved {sys.argv[2]}")
