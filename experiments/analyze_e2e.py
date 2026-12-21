"""Summarize repeated end-to-end benchmark CSVs (one CSV per process repeat).

Every number printed is computed from the CSVs; nothing is typed by hand.

  errorbars  median and min-max across processes of TPOT, TTFT and total time per
             (prompt length, batch, implementation), plus speedups vs stock-default
             and vs stock+graph (ratio of medians, and the min-max of per-process ratios)
  ablation   waterfall over the ablation stages (run_ablation.sbatch), TPOT and total
  energy     decode joules per generated token and mean watts (run_energy.sbatch)
  compare    old vs new variant of one change: TPOT, TTFT and total time per (prompt,
             batch), new/old as ratio of medians and min-max of per-process ratios.
             A variant is an implementation (--old/--new) and optionally a file-name
             tag captured by --tag-regex (--old-tag/--new-tag), e.g. hybrid limit L64/L128.

Usage:
  python analyze_e2e.py errorbars "results/report_e2e_*/report_e2e_p*_r*_*.csv" [--plot out.png]
  python analyze_e2e.py ablation "results/ablation_*/ablation_*_p*_r*_*.csv" [--plot out.png]
  python analyze_e2e.py energy "results/energy_*/energy_p*_r*_*.csv" [--plot out.png]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse
import csv
import glob
import re
import statistics
from collections import defaultdict

STOCK = "stock-default"
GRAPH = "stock-grouped_mm+graph"
OURS = "hybrid@adaptive-mix-fused/16+graph"
LABELS = {STOCK: "stock", GRAPH: "stock+graph", OURS: "ours"}

ABLATION = [
    ("untuned", STOCK, "stock Transformers (eager)"),
    ("untuned", GRAPH, "+ CUDA-graph decode"),
    ("untuned", "triton@grouped+graph", "+ Triton grouped experts (prefill too)"),
    ("untuned", "hybrid@grouped+graph", "+ stock prefill (hybrid)"),
    ("untuned", "hybrid@adaptive-mix/16+graph", "+ small-batch kernels"),
    ("untuned", OURS, "+ fused SwiGLU/combine (untuned)"),
    ("tuned", OURS, "+ launch tuning (section 99 configuration)"),
    # stages added in section 107 (absent from the section 100 files, shown as missing)
    ("tuned", "hybrid@adaptive-mix-fused/128+graph", "+ fused kernel for 33-128 rows (A, s104)"),
    ("tuned", "hybrid@adaptive-all-fused/128+graph", "+ fused 1-2 row path (B, s105) = final"),
]


def load(pattern):
    """rows[(tag, prompt, batch, impl)] -> list of per-process dicts."""
    rows = defaultdict(list)
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"No files match {pattern}")
    for path in files:
        name = path.rsplit("/", 1)[-1]
        tag = name.split("_")[1] if name.startswith("ablation_") else ""
        repeat = re.search(r"_r(\d+)(?=[_.])", name)
        for row in csv.DictReader(open(path)):
            if row.get("status") != "ok":
                print(f"  not ok: {name} b{row.get('batch')} {row.get('implementation')}: {row.get('status')}")
                continue
            row["_repeat"] = int(repeat.group(1)) if repeat else 0
            job = re.search(r"_(\d+)\.csv$", name)
            row["_job"] = job.group(1) if job else ""
            rows[(tag, int(row["prompt_length"]), int(row["batch"]), row["implementation"])].append(row)
    print(f"{len(files)} files")
    return rows


def stats(values):
    return statistics.median(values), min(values), max(values)


def fmt(triple, digits=2):
    m, lo, hi = triple
    return f"{m:.{digits}f} ({lo:.{digits}f}-{hi:.{digits}f})"


def paired_ratio(rows, key_num, key_den, field):
    """Per-process ratio num/den (matched by process repeat): median, min, max."""
    num = {r["_repeat"]: float(r[field]) for r in rows.get(key_num, [])}
    den = {r["_repeat"]: float(r[field]) for r in rows.get(key_den, [])}
    common = sorted(set(num) & set(den))
    if not common:
        return None
    return stats([num[k] / den[k] for k in common]), len(common)


def errorbars(args):
    rows = load(args.files)
    points = sorted({(p, b) for (_, p, b, _) in rows})
    print("\n| prompt | batch | impl | n | TPOT ms median (min-max) | TTFT ms | total s | "
          "TPOT speedup vs stock (per-process min-max) | vs stock+graph | tokens match stock |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    plot = defaultdict(dict)
    for prompt, batch in points:
        for impl in (STOCK, GRAPH, OURS):
            key = ("", prompt, batch, impl)
            if key not in rows:
                continue
            rs = rows[key]
            tpot = stats([float(r["tpot_ms"]) for r in rs])
            ttft = stats([float(r["ttft_ms"]) for r in rs])
            total = stats([float(r["total_s"]) for r in rs])
            vs_stock = paired_ratio(rows, ("", prompt, batch, STOCK), key, "tpot_ms")
            vs_graph = paired_ratio(rows, ("", prompt, batch, GRAPH), key, "tpot_ms")
            match = sum(r.get("tokens_match_reference") == "True" for r in rs)
            vs = lambda v: fmt(v[0]) + "x" if v and impl != STOCK else "-"
            print(f"| {prompt} | {batch} | {LABELS[impl]} | {len(rs)} | {fmt(tpot, 3)} | {fmt(ttft, 1)} | "
                  f"{fmt(total, 3)} | {vs(vs_stock)} | {vs(vs_graph) if impl == OURS else '-'} | "
                  f"{match}/{len(rs)} |")
            plot[(prompt, impl)][batch] = tpot
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        prompts = sorted({p for p, _ in plot})
        fig, axes = plt.subplots(1, len(prompts), figsize=(4 * len(prompts), 3.6), sharey=True)
        axes = axes if len(prompts) > 1 else [axes]
        colors = {STOCK: "#888888", GRAPH: "#4c72b0", OURS: "#d95f02"}
        for ax, prompt in zip(axes, prompts):
            for impl in (STOCK, GRAPH, OURS):
                data = plot.get((prompt, impl), {})
                bs = sorted(data)
                med = [data[b][0] for b in bs]
                err = [[data[b][0] - data[b][1] for b in bs], [data[b][2] - data[b][0] for b in bs]]
                ax.errorbar(bs, med, yerr=err, marker="o", ms=4, capsize=3, color=colors[impl],
                            label=LABELS[impl])
            ax.set_xscale("log", base=2)
            ax.set_title(f"prompt {prompt} tokens")
            ax.set_xlabel("batch size")
        axes[0].set_ylabel("TPOT (ms), median and min-max over processes")
        axes[0].legend(fontsize=8)
        fig.suptitle("Mixtral-8x7B decode time per output token, H200")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"Saved {args.plot}")


def ablation(args):
    rows = load(args.files)
    points = sorted({(p, b) for (_, p, b, _) in rows})
    results = {}
    for prompt, batch in points:
        print(f"\n### prompt {prompt}, batch {batch}")
        print("| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | "
              "TPOT speedup vs stock | tokens match stock |")
        print("|---|---|---|---|---|---|---|")
        prev = None
        base = None
        results[(prompt, batch)] = []
        for tag, impl, label in ABLATION:
            rs = rows.get((tag, prompt, batch, impl))
            if not rs:
                print(f"| {label} | 0 | missing | | | | |")
                continue
            tpot = stats([float(r["tpot_ms"]) for r in rs])
            total = stats([float(r["total_s"]) for r in rs])
            base = base or tpot[0]
            step = f"{100 * (tpot[0] / prev - 1):+.1f}%" if prev else "-"
            match = sum(r.get("tokens_match_reference") == "True" for r in rs)
            # The tuned stage runs in its own process without stock-default, so its
            # reference is itself; no comparison with stock is available there.
            match = f"{match}/{len(rs)}" if tag != "tuned" else "n/a (separate process)"
            print(f"| {label} | {len(rs)} | {fmt(tpot, 3)} | {step} | {fmt(total, 3)} | "
                  f"{base / tpot[0]:.2f}x | {match} |")
            results[(prompt, batch)].append((label, tpot))
            prev = tpot[0]
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        keys = list(results)
        fig, axes = plt.subplots(1, len(keys), figsize=(3.6 * len(keys), 4.2), sharey=False)
        axes = axes if len(keys) > 1 else [axes]
        for ax, key in zip(axes, keys):
            labels = [label for label, _ in results[key]]
            med = [t[0] for _, t in results[key]]
            err = [[t[0] - t[1] for _, t in results[key]], [t[2] - t[0] for _, t in results[key]]]
            colors = ["#888888"] + ["#4c72b0"] * (len(med) - 2) + ["#d95f02"]
            ax.bar(range(len(med)), med, yerr=err, capsize=2, color=colors)
            ax.set_xticks(range(len(med)))
            ax.set_xticklabels([str(i + 1) for i in range(len(med))])
            ax.set_title(f"prompt {key[0]}, batch {key[1]}")
            ax.set_xlabel("stage")
        axes[0].set_ylabel("TPOT (ms)")
        legend = "\n".join(f"{i + 1}: {label}" for i, label in enumerate(labels))
        fig.text(0.01, 0.01, legend, fontsize=7, va="bottom")
        fig.suptitle("Ablation: decode time per token as each idea is added (H200)")
        fig.tight_layout(rect=(0, 0.22, 1, 1))
        fig.savefig(args.plot, dpi=150)
        print(f"Saved {args.plot}")


def energy(args):
    rows = load(args.files)
    if args.replace:
        # Re-measured points (section 121): their rows replace every earlier row at the same prompt x batch.
        new = load(args.replace)
        for p, b in {(p, b) for (_, p, b, _) in new}:
            for k in [k for k in rows if k[1:3] == (p, b)]:
                del rows[k]
        rows.update(new)
    points = sorted({(p, b) for (_, p, b, _) in rows})
    idle = None
    if args.idle_log:
        # Idle power per allocation (job id in the log name): different jobs can land on different GPUs.
        per_job = defaultdict(list)
        for path in sorted(p for g in args.idle_log.split(",") for p in glob.glob(g)):
            job = re.search(r"_(\d+)\.out$", path)
            per_job[job.group(1) if job else ""] += [
                float(m) for m in re.findall(r"Idle GPU power[^:]*: ([\d.]+) W", open(path).read())]
        idle = {j: statistics.median(v) for j, v in per_job.items()}
        for j, v in sorted(per_job.items()):
            print(f"Idle readings job {j} (W): {v}; median {idle[j]:.1f} W ({min(v):.1f}-{max(v):.1f}, n={len(v)})")
    print("\n| prompt | batch | impl | n | decode J/token median (min-max) | mean W | TPOT ms | "
          "J/token vs stock | vs stock+graph | tokens match stock |"
          + (" idle-subtracted J/token | idle-subtracted vs stock |" if idle else ""))
    print("|---|---|---|---|---|---|---|---|---|---|" + ("---|---|" if idle else ""))
    plot = defaultdict(dict)
    for prompt, batch in points:
        for impl in (STOCK, GRAPH, OURS):
            key = ("", prompt, batch, impl)
            rs = [r for r in rows.get(key, []) if r.get("decode_j_per_token")]
            if not rs:
                continue
            jpt = stats([float(r["decode_j_per_token"]) for r in rs])
            watts = stats([float(r["decode_watts"]) for r in rs])
            tpot = stats([float(r["tpot_ms"]) for r in rs])
            vs_s = paired_ratio(rows, key, ("", prompt, batch, STOCK), "decode_j_per_token")
            vs_g = paired_ratio(rows, key, ("", prompt, batch, GRAPH), "decode_j_per_token")
            match = sum(r.get("tokens_match_reference") == "True" for r in rs)
            vs = lambda v: fmt(v[0]) + "x" if v and impl != STOCK else "-"
            extra = ""
            if idle:
                def dyn(r):
                    w0 = idle[r["_job"]] if r["_job"] in idle else statistics.median(idle.values())
                    return float(r["decode_j_per_token"]) * (1 - w0 / float(r["decode_watts"]))
                d = stats([dyn(r) for r in rs])
                base = {r["_repeat"]: dyn(r) for r in rows.get(("", prompt, batch, STOCK), [])
                        if r.get("decode_j_per_token")}
                ratios = [dyn(r) / base[r["_repeat"]] for r in rs if r["_repeat"] in base]
                extra = (f" {fmt(d, 4)} | " + (fmt(stats(ratios)) + "x" if ratios and impl != STOCK else "-")
                         + " |")
            print(f"| {prompt} | {batch} | {LABELS[impl]} | {len(rs)} | {fmt(jpt, 4)} | {fmt(watts, 1)} | "
                  f"{fmt(tpot, 3)} | {vs(vs_s)} | {vs(vs_g) if impl == OURS else '-'} | {match}/{len(rs)} |"
                  + extra)
            plot[(prompt, batch)][impl] = jpt
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        keys = sorted(plot)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        width = 0.27
        colors = {STOCK: "#888888", GRAPH: "#4c72b0", OURS: "#d95f02"}
        for i, impl in enumerate((STOCK, GRAPH, OURS)):
            xs = [k + (i - 1) * width for k in range(len(keys))]
            med = [plot[key][impl][0] for key in keys]
            err = [[plot[key][impl][0] - plot[key][impl][1] for key in keys],
                   [plot[key][impl][2] - plot[key][impl][0] for key in keys]]
            ax.bar(xs, med, width, yerr=err, capsize=2, color=colors[impl], label=LABELS[impl])
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([f"p{p} b{b}" for p, b in keys])
        ax.set_ylabel("decode energy (J per generated token)")
        ax.set_title("GPU energy per generated token, Mixtral-8x7B, H200")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"Saved {args.plot}")


def compare(args):
    rows = defaultdict(list)
    files = sorted(glob.glob(args.files))
    if not files:
        raise SystemExit(f"No files match {args.files}")
    for path in files:
        name = path.rsplit("/", 1)[-1]
        tag = re.search(args.tag_regex, name).group(1) if args.tag_regex else ""
        repeat = int(re.search(r"_r(\d+)(?=[_.])", name).group(1))
        for row in csv.DictReader(open(path)):
            if row.get("status") != "ok":
                print(f"  not ok: {name} b{row.get('batch')} {row.get('implementation')}: {row.get('status')}")
                continue
            row["_repeat"] = repeat
            rows[(tag, int(row["prompt_length"]), int(row["batch"]), row["implementation"])].append(row)
    print(f"{len(files)} files")
    old = (args.old_tag, args.old)
    new = (args.new_tag, args.new or args.old)
    cells = sorted({(p, b) for (t, p, b, i) in rows if (t, i) in (old, new)})
    print(f"\nold = {old[1]} {old[0]}; new = {new[1]} {new[0]}; median (min-max) over processes; "
          f"new/old < 1 means new is faster\n")
    print("| prompt | batch | n | TPOT old ms | TPOT new ms | TPOT new/old | TTFT old ms | TTFT new ms | "
          "TTFT new/old | total new/old | vs stock TPOT old -> new | tokens match stock (new) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for prompt, batch in cells:
        ko, kn = (old[0], prompt, batch, old[1]), (new[0], prompt, batch, new[1])
        if not rows.get(ko) or not rows.get(kn):
            print(f"| {prompt} | {batch} | missing |")
            continue
        out = [str(prompt), str(batch), str(min(len(rows[ko]), len(rows[kn])))]
        for field in ("tpot_ms", "ttft_ms"):
            out.append(fmt(stats([float(r[field]) for r in rows[ko]])))
            out.append(fmt(stats([float(r[field]) for r in rows[kn]])))
            ratio = paired_ratio(rows, kn, ko, field)
            out.append(fmt(ratio[0], 3) if ratio else "n/a")
        ratio = paired_ratio(rows, kn, ko, "total_s")
        out.append(fmt(ratio[0], 3) if ratio else "n/a")
        speed = []
        for tag, key in ((old[0], ko), (new[0], kn)):
            ratio = paired_ratio(rows, (tag, prompt, batch, STOCK), key, "tpot_ms")
            speed.append(f"{ratio[0][0]:.2f}x" if ratio else "n/a")
        out.append(" -> ".join(speed))
        match = [r.get("tokens_match_reference", "") for r in rows[kn]]
        out.append(f"{match.count('True')}/{len(match)}")
        print("| " + " | ".join(out) + " |")


def set_ours(name):
    """Point the errorbars/energy modes at another implementation as 'ours'."""
    global OURS, LABELS
    OURS = name
    LABELS = {STOCK: "stock", GRAPH: "stock+graph", OURS: "ours"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("errorbars", "ablation", "energy", "compare"))
    parser.add_argument("files")
    parser.add_argument("--plot", default="")
    parser.add_argument("--replace", default="",
                        help="energy: glob of re-measured CSVs whose prompt x batch points replace the earlier rows")
    parser.add_argument("--ours", default="", help="errorbars/energy: implementation shown as ours")
    parser.add_argument("--idle-log", default="",
                        help="energy: glob of run logs with 'Idle GPU power ... W' lines; adds idle-"
                             "subtracted J/token = J/token x (1 - idle W / mean W), median idle")
    parser.add_argument("--old", default="", help="compare: old implementation name")
    parser.add_argument("--new", default="", help="compare: new implementation (default: --old)")
    parser.add_argument("--tag-regex", default="", help="compare: regex with one group, on file names")
    parser.add_argument("--old-tag", default="")
    parser.add_argument("--new-tag", default="")
    args = parser.parse_args()
    if args.ours:
        set_ours(args.ours)
    {"errorbars": errorbars, "ablation": ablation, "energy": energy,
     "compare": compare}[args.mode](args)


if __name__ == "__main__":
    main()
