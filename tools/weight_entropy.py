"""Section 124: how compressible are Mixtral's BF16 weights losslessly? CPU only.

Reads the safetensors checkpoint and, per tensor type (expert w1/w2/w3, attention q/k/v/o, router,
embeddings/lm_head, norms), counts exact histograms of the BF16 fields:
  sign (1 bit), exponent (8 bits), mantissa (7 bits).
Reports:
  - Shannon entropy of the exponent and of sign+mantissa (bits/weight);
  - exponent Huffman: the actual average code length of a Huffman code built per tensor type
    (exponent coded, sign+mantissa raw) -> bits/weight;
  - the fixed 12-bit layout: sign + mantissa raw (8 bits) + a 4-bit exponent offset below each row's
    largest exponent (16 binades); weights outside that window (and zeros/subnormals, exponent 0)
    are escapes that need a side path. Reports the escape fraction;
  - a zstd (level 3, the system zstd CLI) baseline on raw bytes of a sample of tensors.
Writes a JSON; tools/weight_entropy_report.py makes the table.

    python tools/weight_entropy.py --model /scratch/$USER/models/Mixtral-8x7B-Instruct-v0.1 --json out.json
"""
import argparse
import heapq
import json
import math
import os
import re
import subprocess
import time

import torch
from safetensors import safe_open


def kind(name):
    if ".experts." in name:
        return "expert " + re.search(r"\.(w[123])\.weight$", name).group(1)
    if "self_attn" in name:
        return "attention " + re.search(r"\.(\w_proj)\.weight$", name).group(1)
    if "block_sparse_moe.gate" in name:
        return "router"
    if "embed_tokens" in name or "lm_head" in name:
        return "embeddings + lm_head"
    return "norms"


def entropy(h):
    n = sum(h)
    return -sum(c / n * math.log2(c / n) for c in h if c)


def huffman_bits(h):
    """Average code length (bits/symbol) of an optimal Huffman code for histogram h."""
    items = [c for c in h if c]
    if len(items) == 1:
        return 1.0
    heap = list(items)
    heapq.heapify(heap)
    total = 0  # sum over merges of merged weight = sum over symbols of count * depth
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap)
        total += a + b
        heapq.heappush(heap, a + b)
    return total / sum(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--zstd-sample", default="0,15,31", help="layers whose expert 0 w1/w2/w3 and q_proj go to zstd")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 1)
    idx = json.load(open(os.path.join(args.model, "model.safetensors.index.json")))["weight_map"]
    files = sorted(set(idx.values()))
    agg = {}
    per_layer = {}
    zs = {}
    zlayers = {int(v) for v in args.zstd_sample.split(",")}
    t0 = time.time()
    for f in files:
        with safe_open(os.path.join(args.model, f), framework="pt") as sf:
            for name in sf.keys():
                t = sf.get_tensor(name)
                assert t.dtype == torch.bfloat16, (name, t.dtype)
                k = kind(name)
                u = t.view(torch.int16).to(torch.int32) & 0xFFFF
                exp = (u >> 7) & 0xFF
                sm = ((u >> 8) & 0x80) | (u & 0x7F)  # sign + mantissa, 8 bits
                a = agg.setdefault(k, {"n": 0, "exp": [0] * 256, "sm": [0] * 256, "escape": 0, "zero": 0})
                a["n"] += t.numel()
                he = torch.bincount(exp.flatten(), minlength=256).tolist()
                hs = torch.bincount(sm.flatten(), minlength=256).tolist()
                a["exp"] = [x + y for x, y in zip(a["exp"], he)]
                a["sm"] = [x + y for x, y in zip(a["sm"], hs)]
                if t.dim() == 2:
                    rowmax = exp.max(dim=1, keepdim=True).values
                    out = (exp < rowmax - 15) | (exp == 0)
                else:
                    out = exp == 0
                a["escape"] += int(out.sum())
                a["zero"] += int((u & 0x7FFF).eq(0).sum())
                m = re.search(r"layers\.(\d+)\.", name)
                if m and k.startswith("expert"):
                    L = per_layer.setdefault(k, {}).setdefault(m.group(1), {"n": 0, "exp": [0] * 256})
                    L["n"] += t.numel()
                    L["exp"] = [x + y for x, y in zip(L["exp"], he)]
                if m and int(m.group(1)) in zlayers and (".experts.0." in name or "q_proj" in name):
                    raw = t.contiguous().view(torch.int16).numpy().tobytes()
                    c = subprocess.run(["zstd", "-3", "-q", "-c", "-T0"], input=raw, capture_output=True, check=True).stdout
                    z = zs.setdefault(k, {"raw": 0, "zstd": 0})
                    z["raw"] += len(raw)
                    z["zstd"] += len(c)
        print(f"{f} done, {time.time() - t0:.0f} s", flush=True)
    res = {"types": {}, "per_layer_exp_entropy": {}, "zstd_sample": zs, "zstd_layers": sorted(zlayers)}
    for k, a in agg.items():
        he, hs = entropy(a["exp"]), entropy(a["sm"])
        res["types"][k] = {"weights": a["n"], "exp_entropy": he, "sm_entropy": hs,
                           "exp_huffman": huffman_bits(a["exp"]), "escape_frac_12bit": a["escape"] / a["n"],
                           "zero_frac": a["zero"] / a["n"], "distinct_exponents": sum(1 for c in a["exp"] if c)}
    for k, d in per_layer.items():
        res["per_layer_exp_entropy"][k] = {l: entropy(v["exp"]) for l, v in d.items()}
    json.dump(res, open(args.json, "w"), indent=1)
    print("Saved", args.json, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
