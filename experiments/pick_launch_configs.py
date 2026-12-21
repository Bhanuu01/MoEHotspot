"""Pick the fastest bit-exact launch configs from the decode-kernel sweeps on this GPU.

Reads the CSV of moe_small_m_tune.py (small-tc, grouped-small) and the CSV of
moe_fused_tune.py (fused gate_up, down) and prints shell export lines for the
matching MOE_*_CONFIG environment variables. Each kernel is scored over the token
counts where adaptive-mix(-fused) uses it: small-tc on 1-2 rows, grouped-small on
4-16 rows, fused stages on their swept token counts. Only configs that were exact
for every scored token count qualify.

Usage:  python pick_launch_configs.py SMALL_M_CSV FUSED_CSV
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import csv
import sys
from collections import defaultdict

SMALL_M_TOKENS = {"small-tc": {1, 2}, "grouped-small": {4, 8, 12, 16}}
SMALL_M_ENV = {"small-tc": "MOE_SMALL_TC_CONFIG", "grouped-small": "MOE_GROUPED_SMALL_CONFIG"}
FUSED_ENV = {"gate_up": "MOE_FUSED_GATE_UP_CONFIG", "down": "MOE_FUSED_DOWN_CONFIG"}


def best(scores):
    ok = {cfg: total for cfg, (total, exact, n, need) in scores.items() if exact and n == need}
    return min(ok, key=ok.get) if ok else None


def main(small_csv, fused_csv):
    small = defaultdict(lambda: [0.0, True, 0, 0])
    for row in csv.DictReader(open(small_csv)):
        kernel, tokens = row["kernel"], int(row["tokens"])
        if kernel not in SMALL_M_TOKENS or tokens not in SMALL_M_TOKENS[kernel]:
            continue
        entry = small[(kernel, row["config"])]
        entry[3] = len(SMALL_M_TOKENS[kernel])
        if row.get("status") != "ok":
            entry[1] = False
            continue
        entry[0] += float(row["us"])
        entry[1] &= row["exact"] == "True"
        entry[2] += 1
    for kernel, env in SMALL_M_ENV.items():
        scores = {cfg: tuple(v) for (k, cfg), v in small.items() if k == kernel}
        choice = best(scores)
        if choice:
            print(f"export {env}={choice.replace('x', ',')}  # {scores[choice][0]:.1f} us summed")
    fused = {}
    for row in csv.DictReader(open(fused_csv)):
        if row.get("status") == "ok" and row.get("exact") == "True":
            total = float(row["total_us"])
            if row["stage"] not in fused or total < fused[row["stage"]][1]:
                fused[row["stage"]] = (row["config"], total)
    for stage, env in FUSED_ENV.items():
        if stage in fused:
            print(f"export {env}={fused[stage][0].replace('x', ',')}  # {fused[stage][1]:.1f} us summed")


if __name__ == "__main__":
    main(*sys.argv[1:3])
