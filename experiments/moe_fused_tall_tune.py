"""Tune the fused decode MoE kernels for tall calls (33-128 tokens, 66-256 routes).

Settings searched (all only for calls with more than 64 routes, so 1-32 token calls
keep the section 94 behaviour):
  grid      "loop"  one program per (expert, N tile), looping over the expert's row tiles
            "tiles" one program per (row tile, N tile) across all experts
  block_m   rows per tile: 16, 32, 64
  gate_up / down launch configs (BLOCK_N, BLOCK_K, warps, stages)
Phase 1 times every (grid, block_m) with the current configs. Phase 2 sweeps the
gate_up configs, then the down configs, for the two best (grid, block_m) pairs. Every
candidate must be bitwise equal to the unfused grouped-small path at every token count;
the best exact candidate (lowest summed CUDA-graph time) is written as shell exports.
Also reports the grouped path (the current 33-128 token path) for comparison.

Since section 104 the tuned values are the code defaults; this script sets every tall
variable explicitly (empty = the behaviour before section 104).

Run on a CUDA GPU:  python moe_fused_tall_tune.py [--tokens 40,48,64,96,128] [--env-out FILE]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse
import csv
import itertools
import os

import torch

from moe_fixed_triton_baseline import fixed_grouped_moe
from moe_grouped_small_check import time_graph

KEYS = ("MOE_FUSED_TALL_GRID", "MOE_FUSED_TALL_BLOCK_M",
        "MOE_FUSED_TALL_GATE_UP_CONFIG", "MOE_FUSED_TALL_DOWN_CONFIG")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="40,48,64,96,128")
    parser.add_argument("--output-csv", default="fused_tall_tune.csv")
    parser.add_argument("--env-out", default="fused_tall_best.env")
    args = parser.parse_args()
    torch.manual_seed(0)
    device = "cuda"
    experts, hidden, inter, top_k = 8, 4096, 14336, 2
    w_gate_up = (torch.randn(experts, 2 * inter, hidden, device=device) * 0.02).bfloat16()
    w_down = (torch.randn(experts, hidden, inter, device=device) * 0.02).bfloat16()
    router = torch.randn(experts, hidden, device=device).bfloat16()
    cases = []
    for tokens in (int(t) for t in args.tokens.split(",")):
        x = torch.randn(tokens, hidden, device=device).bfloat16()
        ids = torch.stack([torch.randperm(experts, device=device)[:top_k] for _ in range(tokens)])
        gates = torch.randn(tokens, top_k, device=device).softmax(-1)  # FP32, as Mixtral's router gives them; BF16 gates take the per-route path, which these checks do not test
        cases.append((tokens, x, ids, gates))

    def run(case, execution):
        _, x, ids, gates = case
        out, _, _, _ = fixed_grouped_moe(
            x, router, w_gate_up[:, :inter], w_gate_up[:, inter:], w_down, top_k=top_k,
            forced_experts=ids, forced_gates=gates, w_gate_up=w_gate_up,
            execution=execution, combine_mode="fp32", activation_mode="bf16-silu",
            packing="padded-vectorized",
            **(dict(block_m=32, block_n=128, block_k=64) if execution == "grouped" else {}),
        )
        return out

    for key in KEYS:
        os.environ[key] = ""  # empty = pre-section-104 behaviour
    refs = [run(case, "grouped-small") for case in cases]
    grouped = [time_graph(lambda c=case: run(c, "grouped"), iters=100) for case in cases]
    current = [time_graph(lambda c=case: run(c, "grouped-small-fused"), iters=100) for case in cases]
    names = [f"t{c[0]}" for c in cases]
    print("baseline grouped path us: " + ", ".join(f"{n} {t:.1f}" for n, t in zip(names, grouped))
          + f" (sum {sum(grouped):.1f})", flush=True)
    print("current fused us:         " + ", ".join(f"{n} {t:.1f}" for n, t in zip(names, current))
          + f" (sum {sum(current):.1f})", flush=True)
    rows = []

    def evaluate(settings, phase):
        for key in KEYS:
            os.environ[key] = ""  # empty = pre-section-104 behaviour
        os.environ.update(settings)
        try:
            outs = [run(case, "grouped-small-fused") for case in cases]
            exact = all(torch.equal(o, r) for o, r in zip(outs, refs))
            times = [time_graph(lambda c=case: run(c, "grouped-small-fused"), iters=100)
                     for case in cases]
        except Exception as error:  # out of resources etc.
            rows.append({"phase": phase, **settings, "status": type(error).__name__})
            return None
        rows.append({"phase": phase, **settings, "status": "ok", "exact": exact,
                     **{f"us_{n}": f"{t:.1f}" for n, t in zip(names, times)},
                     "total_us": f"{sum(times):.1f}"})
        return (sum(times), times) if exact else None

    gu_default = os.environ.get("MOE_FUSED_GATE_UP_CONFIG", "")
    dn_default = os.environ.get("MOE_FUSED_DOWN_CONFIG", "")
    phase1 = []
    for grid, block_m in itertools.product(("loop", "tiles"), (16, 32, 64)):
        settings = {"MOE_FUSED_TALL_GRID": grid, "MOE_FUSED_TALL_BLOCK_M": str(block_m),
                    "MOE_FUSED_TALL_GATE_UP_CONFIG": gu_default,
                    "MOE_FUSED_TALL_DOWN_CONFIG": dn_default}
        result = evaluate(settings, "1")
        print(f"phase 1 grid={grid} block_m={block_m}: "
              + (f"sum {result[0]:.1f} us" if result else "not exact or failed"), flush=True)
        if result:
            phase1.append((result[0], settings))
    phase1.sort(key=lambda item: item[0])
    grid_cfgs = [",".join(map(str, c)) for c in
                 itertools.product((32, 64, 128, 256), (64, 128, 256), (4, 8), (0, 3))]
    best = (phase1[0][0], dict(phase1[0][1])) if phase1 else None
    for _, base in phase1[:2]:
        current_best = (None, dict(base))
        for stage in ("GATE_UP", "DOWN"):
            key = f"MOE_FUSED_TALL_{stage}_CONFIG"
            for cfg in grid_cfgs:
                settings = dict(current_best[1], **{key: cfg})
                result = evaluate(settings, f"2-{stage.lower()}")
                if result and (current_best[0] is None or result[0] < current_best[0]):
                    current_best = (result[0], settings)
            print(f"phase 2 {base['MOE_FUSED_TALL_GRID']}/bm{base['MOE_FUSED_TALL_BLOCK_M']} "
                  f"after {stage.lower()}: {current_best[0]:.1f} us {current_best[1][key]}", flush=True)
        if current_best[0] is not None and (best is None or current_best[0] < best[0]):
            best = current_best
    for key in KEYS:
        os.environ[key] = ""  # empty = pre-section-104 behaviour
    fields = sorted({k for r in rows for k in r})
    with open(args.output_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    exact_n = sum(1 for r in rows if r.get("exact") is True)
    print(f"{exact_n} exact of {sum(1 for r in rows if r.get('status') == 'ok')} candidates that ran; "
          f"{sum(1 for r in rows if r.get('exact') is False)} ran but were not exact", flush=True)
    print(f"BEST exact tall settings: {best[1]} sum {best[0]:.1f} us vs grouped {sum(grouped):.1f} "
          f"and current fused {sum(current):.1f}", flush=True)
    with open(args.env_out, "w") as handle:
        for key in KEYS:
            handle.write(f"export {key}={best[1][key]}\n")
    print(f"Saved {args.output_csv} and {args.env_out}", flush=True)


if __name__ == "__main__":
    main()
