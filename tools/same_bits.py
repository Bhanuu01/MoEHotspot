"""Does a changed version of the code still compute the same invariant bits on this GPU type? Exit code 1 if not.

Usage: python3 tools/same_bits.py <before.pt> <after.pt> --out <file>     (files of `moe_invariant_check.py bits`)
"""
import argparse
import sys

import torch

from gpu_bits_report import report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    (modes,) = report({name: torch.load(getattr(args, name), weights_only=False) for name in ("before", "after")}).values()
    lines = [f"{'stock' if mode == 'stock' else 'invariant'}: {min(r['logits_equal'], r['router_equal'])} of {r['sequences']} sequences with the same bits"
             for mode, r in modes.items()]
    print("\n".join(lines))
    invariant = modes["kernels"]
    if min(invariant["logits_equal"], invariant["router_equal"]) < invariant["sequences"]:
        sys.exit("the invariant forward's bits changed")
    open(args.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
