"""Figures of the course report. Numbers are copied from the README tables (log sections 130, 133, 145, 141, 158, 163)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "pdf.fonttype": 42, "mathtext.fontset": "stix"})
BLUE, ORANGE, AQUA, TEXT, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#dddddd"

# Figure 1: decoding speed on an H200, fastest stock generate() / moehotspot.generate, per token after the first.
batch = [1, 4, 16, 64, 128]
speed = {"OLMoE-1B-7B": ([4.93, 3.84, 3.44, 2.15, 2.03], AQUA),
         "Qwen3-30B-A3B": ([4.58, 3.87, 2.95, 2.14, 1.94], ORANGE),
         "Mixtral-8x7B": ([2.63, 1.86, 1.66, 1.56, 1.54], BLUE)}
fig, ax = plt.subplots(figsize=(3.6, 2.2))
ax.axhline(1, color="#999999", lw=0.8, ls="--")
ax.text(1.05, 1.08, "stock", color="#666666", fontsize=7)
for name, (vals, c) in speed.items():
    ax.plot(batch, vals, color=c, lw=2, marker="o", ms=4, mec="white", mew=0.8)
    dy = {"OLMoE-1B-7B": 0.22, "Qwen3-30B-A3B": -0.2, "Mixtral-8x7B": -0.1}[name]
    ax.text(150, vals[-1] + dy, name, color=TEXT, fontsize=7, va="center")
ax.set_xscale("log", base=2)
ax.set_xticks(batch, [str(b) for b in batch])
ax.set_xlim(0.85, 128 * 7)
ax.set_ylim(0, 5.4)
ax.set_xlabel("batch size")
ax.set_ylabel("speedup over fastest stock")
ax.grid(axis="y", color=GRID, lw=0.5)
fig.tight_layout()
fig.savefig("figures/speed_h200.pdf")

# Figure 2: final test accuracy minus stock, points, with 98.3% intervals (5 seeds; vLLM rows 3 seeds).
rows = [("Clipped, 4 updates: sampler's log-probs", 0.9, -1.0, 2.8),
        ("Clipped, 4 updates: replayed experts (R3)", 1.3, -1.0, 3.8),
        ("Clipped, 4 updates: exact (ours)", 0.1, -1.9, 2.2),
        ("1 update: importance-corrected", -1.5, -7.4, 2.4),
        ("1 update: replayed experts", 0.1, -1.7, 1.8),
        ("1 update: exact (ours)", 0.1, -1.6, 1.9),
        ("vLLM sampler vs stock samples", 0.3, -1.9, 2.5),
        ("vLLM sampler vs exact samples", 0.4, -1.9, 2.8),
        ("vLLM sampler, importance-corrected", -1.7, -4.1, 0.7)]
fig, ax = plt.subplots(figsize=(5.4, 1.95))
ax.axvline(0, color="#999999", lw=0.8, ls="--")
for i, (name, m, lo, hi) in enumerate(rows):
    y = len(rows) - 1 - i
    c = AQUA if "ours" in name else BLUE
    ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
    ax.plot(m, y, "o", color=c, ms=5, mec="white", mew=0.8)
    ax.text(hi + 0.25, y, f"{m:+.1f}".replace("-", "\u2212"), va="center", fontsize=7, color=TEXT)
ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=7)
ax.set_xlabel("final test accuracy minus stock (points)")
ax.set_xlim(-8, 5)
ax.grid(axis="x", color=GRID, lw=0.5)
fig.tight_layout()
fig.savefig("figures/training_effect.pdf")
