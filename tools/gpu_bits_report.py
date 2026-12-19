"""Do two GPU types compute the same bits? Compares the files of `moe_invariant_check.py bits`, pair by pair.

Same sequences, one forward pass each. For stock and for the invariant forward: sequences whose output logits and
router logits are all bit-equal on both GPUs, the log-prob difference of the sequences' own tokens, and the share of
(layer, position) whose chosen experts differ.

Usage: python3 tools/gpu_bits_report.py h200=<file> a100=<file> ... --out <folder>   -> gpu_bits.md, gpu_bits.json
"""
import argparse
import itertools
import json
import os

import torch


def chosen(router, k):
    return router.float().topk(k, -1).indices.sort(-1).values


def compare(a, b, k):
    """Two lists of fingerprints of the same sequences."""
    gaps = torch.cat([(x["logp"] - y["logp"]).abs() for x, y in zip(a, b, strict=True)])
    flips = torch.cat([(chosen(x["router"], k) != chosen(y["router"], k)).any(-1).flatten() for x, y in zip(a, b)])
    return {"sequences": len(a), "logits_equal": sum(x["logits_sha256"] == y["logits_sha256"] for x, y in zip(a, b)),
            "router_equal": sum(torch.equal(x["router"], y["router"]) for x, y in zip(a, b)),
            "logp_equal": float((gaps == 0).double().mean()), "logp_gap_mean": float(gaps.double().mean()),
            "logp_gap_max": float(gaps.max()), "experts_changed": float(flips.double().mean())}


def report(files):
    """files: {gpu: loaded file}. Returns {"a / b": {"stock": ..., "kernels": ...}}."""
    first = next(iter(files.values()))
    for name, f in files.items():
        same = len(f["tokens"]) == len(first["tokens"]) and all(map(torch.equal, f["tokens"], first["tokens"]))
        if not same or f["model"].rsplit("/", 1)[-1] != first["model"].rsplit("/", 1)[-1]:
            raise SystemExit(f"{name} holds other sequences or another model")
    return {f"{a} / {b}": {mode: compare(files[a]["forwards"][mode], files[b]["forwards"][mode], first["top_k"])
                           for mode in ("stock", "kernels")} for a, b in itertools.combinations(files, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="name=path")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = {name: torch.load(path, weights_only=False) for name, path in (f.split("=", 1) for f in args.files)}
    result = report(files)
    lines = ["| GPUs | forward | sequences with all bits equal | tokens with equal log-prob | mean difference | largest | expert choices changed |",
             "|---|---|---|---|---|---|---|"]
    for pair, modes in result.items():
        for mode, r in modes.items():
            both = min(r["logits_equal"], r["router_equal"])
            lines.append(f"| {pair} | {'stock' if mode == 'stock' else 'invariant'} | {both} of {r['sequences']} | {r['logp_equal']:.2%} | "
                         f"{r['logp_gap_mean']:.3g} | {r['logp_gap_max']:.3g} | {r['experts_changed']:.2%} |")
    os.makedirs(args.out, exist_ok=True)
    open(os.path.join(args.out, "gpu_bits.md"), "w").write("\n".join(lines) + "\n")
    json.dump({"env": {n: f["env"] for n, f in files.items()}, "pairs": result}, open(os.path.join(args.out, "gpu_bits.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
