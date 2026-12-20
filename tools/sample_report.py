"""Tables of the sampler comparison (moe_sample_bench.py, moe_sample_vllm.py): speed, and agreement with one pass.

Usage: python3 tools/sample_report.py <folder of jobs/run_sampler.sbatch> --out <folder>    -> sampler.md, sampler.json
"""
import argparse
import csv
import glob
import json
import os
import statistics

NAMES = ["ours-stock", "ours-invariant", "vllm", "vllm-batch-invariant"]
REFILL = ["ours-stock-refill", "ours-invariant-refill"]  # columns only where they were timed
LABELS = {"ours-stock": "our loop, stock arithmetic", "ours-invariant": "`moehotspot.sample`, invariant", "vllm": "vLLM",
          "vllm-batch-invariant": "vLLM, batch-invariant mode", "ours-stock-refill": "our loop with `slots`, stock arithmetic",
          "ours-invariant-refill": "`moehotspot.sample` with `slots`, invariant"}


def speeds(folder):
    """{(what, batch): {sampler: [tokens per second of each process]}}"""
    table = {}
    for path in sorted(glob.glob(os.path.join(folder, "*_r[0-9].csv"))):
        for row in csv.DictReader(open(path)):
            table.setdefault((row["what"], int(row["batch"])), {}).setdefault(row["sampler"], []).append(float(row["tokens_per_s"]))
    return table


def agreement(saved, against):
    """Sampler's log-probs against a one-pass set of the same file."""
    import torch
    a, b = torch.cat(saved["logprobs"]).double(), torch.cat(saved[against]).double()
    ratio = (b - a).exp()
    return {"tokens": len(a), "equal": float((a == b).double().mean()), "differ": int((a != b).sum()), "gap_mean": float((a - b).abs().mean()),
            "gap_max": float((a - b).abs().max()), "kl": float((a - b).mean()), "outside": float(((ratio - 1).abs() > 0.2).double().mean())}


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    table, lines = speeds(args.folder), []
    names = NAMES[:2] + [n for n in REFILL if any(n in found for found in table.values())] + NAMES[2:]
    lines += ["| run | batch | " + " | ".join(LABELS[n] for n in names) + " | ours / vLLM | ours / vLLM batch-invariant |", "|---|---|" + "---|" * (len(names) + 2)]
    for (what, batch), found in sorted(table.items()):
        middle = {n: statistics.median(found[n]) for n in names if n in found}
        cells = [f"{middle[n]:,.0f} ({min(found[n]):,.0f}-{max(found[n]):,.0f})" if n in middle else "" for n in names]
        ours = "ours-invariant-refill" if "ours-invariant-refill" in middle else "ours-invariant"  # the faster way to run rollouts
        ratios = [f"{middle[ours] / middle[n]:.2f}x" if n in middle and ours in middle else "" for n in NAMES[2:]]
        lines.append(f"| {what} | {batch} | " + " | ".join(cells + ratios) + " |")
    lines += ["", "| sampler | one pass by | tokens | equal | mean difference | largest | ratio outside 0.8-1.2 |", "|---|---|---|---|---|---|---|"]
    result = {"speed": [{"what": w, "batch": b, **v} for (w, b), v in sorted(table.items())], "agreement": []}
    for path in sorted(glob.glob(os.path.join(args.folder, "*_rollouts*.pt"))):
        saved = torch.load(path, weights_only=False)
        for against, label in (("one_pass_stock", "Transformers, stock"), ("one_pass_invariant", "Transformers, invariant"), ("one_pass_own", "vLLM itself")):
            if against in saved:
                r = agreement(saved, against)
                result["agreement"].append({"file": os.path.basename(path), "sampler": saved["sampler"], "one_pass": against, **r})
                lines.append(f"| {LABELS[saved['sampler']]} ({os.path.basename(path).split('_rollouts')[0]}) | {label} | {r['tokens']:,} | {r['equal']:.2%} | "
                             f"{r['gap_mean']:.3g} | {r['gap_max']:.3g} | {r['outside']:.2%} |")
    os.makedirs(args.out, exist_ok=True)
    open(os.path.join(args.out, "sampler.md"), "w").write("\n".join(lines) + "\n")
    json.dump(result, open(os.path.join(args.out, "sampler.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
