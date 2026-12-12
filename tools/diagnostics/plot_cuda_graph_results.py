"""Plot TPOT and end-to-end speedup versus batch from CUDA-graph benchmark CSVs.

Usage:
    python plot_cuda_graph_results.py results/archive/final_*/final_p*.csv --out results/archive/plots

One figure pair per prompt length: decode TPOT (ms per output token) and
end-to-end speedup over the first implementation (the stock reference), each
versus batch size, one line per implementation.
"""

import argparse
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed, colorblind-safe colors in a stable order per implementation.
PALETTE = ["#6b7280", "#2563eb", "#d97706", "#059669", "#db2777", "#7c3aed"]


def label_of(name):
    return (name.replace("stock-default", "stock")
                .replace("stock-grouped_mm+graph", "stock grouped_mm + graph")
                .replace("hybrid@", "hybrid ").replace("+graph", " + graph"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csvs", nargs="+")
    parser.add_argument("--out", default="results/archive/plots")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = defaultdict(lambda: defaultdict(dict))  # prompt -> impl -> batch -> row
    order = []
    for path in args.csvs:
        for row in csv.DictReader(open(path)):
            if row.get("status") != "ok":
                continue
            impl = row["implementation"]
            if impl not in order:
                order.append(impl)
            data[int(row["prompt_length"])][impl][int(row["batch"])] = row
    colors = {impl: PALETTE[i % len(PALETTE)] for i, impl in enumerate(order)}

    for prompt in sorted(data):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for impl in order:
            rows = data[prompt].get(impl)
            if not rows:
                continue
            batches = sorted(rows)
            tpot = [float(rows[b]["tpot_ms"]) for b in batches]
            speed = [float(rows[b]["speedup_vs_reference"]) for b in batches]
            style = dict(color=colors[impl], marker="o", linewidth=2, markersize=5,
                         label=label_of(impl))
            axes[0].plot(batches, tpot, **style)
            axes[1].plot(batches, speed, **style)
        for ax, title, ylabel in (
            (axes[0], "Decode time per output token", "TPOT (ms, lower is better)"),
            (axes[1], "End-to-end speedup vs stock", "speedup (x, higher is better)"),
        ):
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8, 16])
            ax.set_xticklabels(["1", "2", "4", "8", "16"])
            ax.set_xlabel("batch size")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{title} (prompt {prompt})", fontsize=11)
            ax.grid(True, alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        axes[1].axhline(1.0, color="#9ca3af", linewidth=1, linestyle="--")
        axes[1].set_ylim(bottom=0)
        axes[0].set_ylim(bottom=0)
        axes[0].legend(frameon=False, fontsize=9)
        fig.suptitle("Mixtral-8x7B on one H200, BF16, 64 output tokens", fontsize=12)
        fig.tight_layout()
        path = os.path.join(args.out, f"cuda_graph_p{prompt}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
