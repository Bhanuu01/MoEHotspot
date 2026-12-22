"""The README's headline figure. The numbers are those of the README's decoding tables (H200, log sections 130, 133, 145).

Usage: python3 docs/figures/make_readme_figures.py      (writes docs/figures/speed_h200.png)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA, TEXT, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
                     "font.family": "sans-serif", "figure.facecolor": "white", "axes.facecolor": "white"})

# Fastest stock generate() / moehotspot.generate, ms per token after the first, median of 3 processes.
batch = [1, 4, 16, 64, 128]
speed = {"OLMoE-1B-7B": ([4.93, 3.84, 3.44, 2.15, 2.03], AQUA, 0.3, 0.28),
         "Qwen3-30B-A3B": ([4.58, 3.87, 2.95, 2.14, 1.94], ORANGE, 0.0, -0.38),
         "Mixtral-8x7B": ([2.63, 1.86, 1.66, 1.56, 1.54], BLUE, -0.22, 0.28)}

fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
ax.axhline(1, color="#9a9a9a", lw=1, ls="--")
ax.text(1.06, 1.1, "stock Transformers generate()", color=MUTED, fontsize=9)
for name, (vals, color, dy, dy0) in speed.items():
    ax.plot(batch, vals, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, zorder=3)
    ax.text(150, vals[-1] + dy, name, color=TEXT, fontsize=10, va="center")
    ax.text(1, vals[0] + dy0, f"{vals[0]:.2f}x", color=TEXT, fontsize=9, ha="center")
ax.set_xscale("log", base=2)
ax.set_xticks(batch, [str(b) for b in batch])
ax.minorticks_off()
ax.set_xlim(0.8, 128 * 6)
ax.set_ylim(0, 5.6)
ax.set_xlabel("batch size (sequences decoded together)")
ax.set_ylabel("speedup over fastest stock")
ax.set_title("Decoding speed on an NVIDIA H200, BF16 (higher is better)", loc="left", fontsize=11, color=TEXT)
ax.grid(axis="y", color=GRID, lw=0.8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "speed_h200.png"))
print("wrote", os.path.join(HERE, "speed_h200.png"))
