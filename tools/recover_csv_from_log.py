"""Rebuild benchmark CSV rows from the printed log of mixtral_cuda_graph_decode_benchmark.py.

Used for section 109: in job 26412093 the ablation script wrote batch 1/4/16 and batch 64/128
(tuned stages, prompt 128) to the same CSV name, so the second run overwrote the first. The log
still holds every per-process median. This parses each benchmark invocation (ending at
"Saved <csv>") and writes one CSV per invocation whose file was overwritten.

Usage: python tools/recover_csv_from_log.py LOG OUTDIR [--check]
  --check: also compare the parsed rows against the CSV files that still exist in the log's
           folder (validates the parser on the invocations that were not overwritten).
"""
import argparse
import csv
import os
import re

MEDIAN = re.compile(r"median: TTFT ([\d.]+) ms, TPOT ([\d.]+) ms, total ([\d.]+) s.*tokens: (.+)$")


def parse(log):
    blocks, cur, batch, prompt, impl = [], [], None, None, None
    for line in open(log, errors="replace"):
        line = line.rstrip("\n")
        m = re.match(r"=== batch=(\d+); prompt=(\d+);", line)
        if m:
            batch, prompt = int(m.group(1)), int(m.group(2))
            continue
        m = re.match(r"^(\S+):$", line)
        if m and batch is not None:
            impl = m.group(1)
            continue
        m = MEDIAN.search(line)
        if m and impl:
            tokens = m.group(4).strip()
            cur.append({"prompt_length": prompt, "batch": batch, "implementation": impl,
                        "status": "ok", "ttft_ms": m.group(1), "tpot_ms": m.group(2),
                        "total_s": m.group(3), "token_comparison": tokens,
                        "tokens_match_reference": str(tokens in ("reference", "exact match"))})
            continue
        m = re.match(r"Saved (\S+\.csv)", line)
        if m:
            blocks.append((m.group(1).rsplit("/", 1)[-1], cur))
            cur, batch, impl = [], None, None
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("outdir")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    folder = os.path.dirname(args.log)
    blocks = parse(args.log)
    last = {}
    for i, (name, _) in enumerate(blocks):
        last[name] = i
    for i, (name, rows) in enumerate(blocks):
        path = os.path.join(folder, name)
        if args.check and last[name] == i and os.path.exists(path):
            disk = {(int(r["batch"]), r["implementation"]): r for r in csv.DictReader(open(path))}
            worst = 0.0
            for r in rows:
                d = disk[(r["batch"], r["implementation"])]
                for f in ("tpot_ms", "ttft_ms"):
                    worst = max(worst, abs(float(d[f]) - float(r[f])) / float(d[f]))
                assert d["tokens_match_reference"] == r["tokens_match_reference"], (name, r)
            print(f"check {name}: {len(rows)} rows, max relative difference {worst:.2e}")
        if last[name] != i:  # overwritten by a later invocation with the same name
            out = os.path.join(args.outdir, re.sub(r"^ablation_(\w+?)_p(\d+)_", r"ablation_\1_p\2small_", name))
            with open(out, "w", newline="") as handle:
                w = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"recovered {out}: {len(rows)} rows, batches {sorted({r['batch'] for r in rows})}")


if __name__ == "__main__":
    main()
