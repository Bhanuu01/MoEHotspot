"""Table of step 16's energy runs: joules per new token of whole generations, against the fastest stock `generate()`.

Fastest stock: the stock arm with the shortest run, by the median over the processes. Ratios are ours / stock, below 1 is
better; brackets give the lowest and highest process. "Without idle" subtracts the idle power before the model was loaded.

Usage: python3 tools/generate_energy_report.py olmoe=<folder> mixtral=<folder> qwen=<folder> --out <folder>   (reads energy_b*_r*.csv)
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics
from collections import defaultdict

STOCK = ("generate", "generate+grouped")


def read(folder):
    """{batch: {implementation: {process: row}}}, rows that failed left out."""
    table = defaultdict(lambda: defaultdict(dict))
    for path in sorted(glob.glob(os.path.join(folder, "energy_b*_r*.csv"))):
        process = int(re.search(r"_r(\d+)\.csv$", path)[1])
        for row in csv.DictReader(open(path)):
            if row["status"] == "ok":
                table[int(row["batch"])][row["implementation"]][process] = {k: float(row[k]) for k in (
                    "energy_j_per_token", "watts", "energy_run_s", "idle_watts")}
    return table


def net(row):
    return row["energy_j_per_token"] * (1 - row["idle_watts"] / row["watts"])


def compare(cell):
    """One record per arm of one batch size."""
    median = lambda arm, key: statistics.median(r[key] for r in cell[arm].values())
    base = min((a for a in STOCK if a in cell), key=lambda a: median(a, "energy_run_s"))
    records = []
    for arm, runs in cell.items():
        if runs.keys() != cell[base].keys():
            raise ValueError(f"{arm} and {base} have different processes")
        ratios = [r["energy_j_per_token"] / cell[base][p]["energy_j_per_token"] for p, r in runs.items()]
        records.append({"arm": arm, "fastest_stock": arm == base, "processes": len(runs),
                        "j_per_token": median(arm, "energy_j_per_token"), "watts": median(arm, "watts"),
                        "seconds": median(arm, "energy_run_s"), "ratio": statistics.median(ratios),
                        "ratio_range": [min(ratios), max(ratios)],
                        "ratio_without_idle": statistics.median(net(r) / net(cell[base][p]) for p, r in runs.items())})
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="name=folder")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lines, data = ["# Energy of whole generations", ""], {}
    for name, folder in (f.split("=", 1) for f in args.folders):
        data[name] = {batch: compare(cell) for batch, cell in sorted(read(folder).items())}
        lines += [f"## {name}", "", "| batch | arm | J per token | against the fastest stock | without idle | mean W | s per run | processes |",
                  "|---|---|---|---|---|---|---|---|"]
        for batch, records in data[name].items():
            for r in records:
                lines.append(f"| {batch} | {r['arm']}{' (fastest stock)' if r['fastest_stock'] else ''} | {r['j_per_token']:.4f} | "
                             f"{r['ratio']:.2f}x ({r['ratio_range'][0]:.2f}-{r['ratio_range'][1]:.2f}) | {r['ratio_without_idle']:.2f}x | "
                             f"{r['watts']:.0f} | {r['seconds']:.2f} | {r['processes']} |")
        lines.append("")
    os.makedirs(args.out, exist_ok=True)
    open(os.path.join(args.out, "energy.md"), "w").write("\n".join(lines))
    json.dump(data, open(os.path.join(args.out, "energy.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
