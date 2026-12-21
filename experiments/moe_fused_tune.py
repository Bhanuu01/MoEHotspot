"""Sweep launch configs of the two fused decode kernels on H200 (Mixtral shapes).

For each candidate (BLOCK_N, BLOCK_K, warps, stages) of one fused stage, with
the other stage at its default, time the full fused layer (fixed_grouped_moe,
execution grouped-small-fused) in a CUDA graph for 4, 8, 16 tokens and check
that the output is bitwise equal to the unfused grouped-small path. Reports the
best exact config per stage (lowest summed time over the token counts).

Run on a CUDA GPU:  python moe_fused_tune.py [--output-csv FILE]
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="4,8,16")
    parser.add_argument("--output-csv", default="fused_tune.csv")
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
        )
        return out

    refs = [run(case, "grouped-small") for case in cases]
    grid = list(itertools.product((32, 64, 128), (64, 128, 256), (2, 4, 8), (0, 3, 4)))
    rows = []
    for stage in ("gate_up", "down"):
        env = f"MOE_FUSED_{stage.upper()}_CONFIG"
        best = None
        for cfg in grid:
            os.environ[env] = ",".join(str(v) for v in cfg)
            try:
                outs = [run(case, "grouped-small-fused") for case in cases]
                exact = all(torch.equal(o, r) for o, r in zip(outs, refs))
                times = [time_graph(lambda c=case: run(c, "grouped-small-fused"), iters=100)
                         for case in cases]
            except Exception as error:
                rows.append({"stage": stage, "config": cfg, "status": type(error).__name__})
                continue
            total = sum(times)
            rows.append({"stage": stage, "config": cfg, "status": "ok", "exact": exact,
                         **{f"us_t{c[0]}": f"{t:.1f}" for c, t in zip(cases, times)},
                         "total_us": f"{total:.1f}"})
            if exact and (best is None or total < best[1]):
                best = (cfg, total, times)
        os.environ.pop(env, None)
        print(f"{stage}: best exact {best[0]} total {best[1]:.1f} us "
              f"({', '.join(f'{t:.1f}' for t in best[2])} for tokens {args.tokens})", flush=True)
        default = next(r for r in rows if r["stage"] == stage and r.get("status") == "ok"
                       and r["config"] == ((64, 128, 2, 4) if stage == "gate_up" else (128, 128, 2, 4)))
        print(f"{stage}: default total {default['total_us']} us; exact configs "
              f"{sum(1 for r in rows if r['stage'] == stage and r.get('exact') is True)}/{len(grid)}",
              flush=True)
    fields = sorted({k for r in rows for k in r})
    with open(args.output_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(r, config="x".join(str(v) for v in r["config"])))
    print(f"Saved {args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
