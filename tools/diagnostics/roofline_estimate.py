"""Estimate decode-step HBM traffic and % of H200 bandwidth for CUDA-graph results.

ESTIMATE, not a measurement. Per decode step (one output token for every
request in the batch) it counts BF16 bytes that must be read at least once:

* attention projections (q, o: 4096x4096; k, v: 4096x1024) and the router for
  32 layers, plus lm_head (32000x4096);
* expert weights (gate, up, down: 3 x 4096 x 14336 per expert) for the expected
  number of distinct experts per layer, assuming each of B tokens picks 2 of 8
  experts uniformly: 8 * (1 - (6/8)^B);
* the KV cache read by attention: 32 layers x (K + V: 2 x 1024 BF16) per cached
  position per request, at the mean context length during decode.

It ignores activations, writes, and re-reads (caches), so the true traffic is
higher and these percentages are upper-bound-style "fraction of the memory
roofline" figures. H200 peak HBM bandwidth is taken as 4.8 TB/s.

Usage: python roofline_estimate.py results/archive/final_*/final_p*.csv
"""

import csv
import sys

BW = 4.8e12
LAYERS, HIDDEN, KV_DIM, INTER, EXPERTS, VOCAB = 32, 4096, 1024, 14336, 8, 32000
BYTES = 2
ATTN = (2 * HIDDEN * HIDDEN + 2 * HIDDEN * KV_DIM + HIDDEN * EXPERTS) * LAYERS
LM_HEAD = VOCAB * HIDDEN
EXPERT = 3 * HIDDEN * INTER


def step_bytes(batch, prompt, new_tokens):
    distinct = EXPERTS * (1 - (6 / 8) ** batch)
    weights = (ATTN + LM_HEAD + distinct * EXPERT * LAYERS) * BYTES
    context = prompt + new_tokens / 2
    kv = LAYERS * 2 * KV_DIM * BYTES * context * batch
    return weights + kv, distinct


def main(paths):
    print("| Prompt | Batch | distinct experts/layer | GB per step | floor ms | "
          + "implementation TPOT ms (% of roofline) ... |")
    for path in paths:
        rows = [r for r in csv.DictReader(open(path)) if r.get("status") == "ok"]
        by_batch = {}
        for r in rows:
            by_batch.setdefault(int(r["batch"]), []).append(r)
        for batch, group in sorted(by_batch.items()):
            prompt, new = int(group[0]["prompt_length"]), int(group[0]["new_tokens"])
            total, distinct = step_bytes(batch, prompt, new)
            floor_ms = total / BW * 1000
            cells = "; ".join(
                f"{r['implementation']} {float(r['tpot_ms']):.2f} ({floor_ms / float(r['tpot_ms']) * 100:.0f}%)"
                for r in group
            )
            print(f"| {prompt} | {batch} | {distinct:.2f} | {total / 1e9:.1f} | {floor_ms:.2f} | {cells} |")


if __name__ == "__main__":
    main(sys.argv[1:])
