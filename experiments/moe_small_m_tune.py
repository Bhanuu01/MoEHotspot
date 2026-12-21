"""Sweep launch configs of the decode (small-M) expert kernels on H200.

For small-tc and grouped-small, and each config (BLOCK_N, BLOCK_K, warps,
stages), time gate+up plus down projections for Mixtral shapes with CUDA-graph
replay, and check the outputs are bitwise equal to the validated default
(64, 64, 4 warps, default stages). Only exact configs are eligible: they share
the default's K accumulation order, so they inherit its route-locked exactness.

Run on a CUDA GPU:  python moe_small_m_tune.py [--output-csv FILE]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse
import csv
import itertools

import torch

from moe_fixed_triton_baseline import expert_route_order, grouped_small, small_m_tc
from moe_grouped_small_check import time_graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="1,2,4,8,12,16")
    parser.add_argument("--output-csv", default="small_m_tune.csv")
    args = parser.parse_args()
    torch.manual_seed(0)
    device = "cuda"
    experts, hidden, intermediate, top_k = 8, 4096, 14336, 2
    w_gate_up = (torch.randn(experts, 2 * intermediate, hidden, device=device) * 0.02).bfloat16()
    w_down = (torch.randn(experts, hidden, intermediate, device=device) * 0.02).bfloat16()
    configs = list(itertools.product((32, 64, 128), (32, 64, 128), (2, 4, 8), (0, 2, 3, 4)))
    rows = []
    for tokens in (int(t) for t in args.tokens.split(",")):
        x = torch.randn(tokens, hidden, device=device).bfloat16()
        h = torch.randn(tokens * top_k, intermediate, device=device).bfloat16()
        ids = torch.stack([torch.randperm(experts, device=device)[:top_k] for _ in range(tokens)])
        token_ids = torch.arange(tokens, device=device).repeat_interleave(top_k)
        expert_ids = ids.reshape(-1).to(torch.int32)
        row_ids = torch.arange(tokens * top_k, device=device, dtype=torch.int32)
        order = expert_route_order(expert_ids, experts)

        def runner(kernel, cfg):
            bn, bk, warps, stages = cfg
            kw = dict(block_n=bn, block_k=bk, num_warps=warps, num_stages=stages)
            if kernel == "small-tc":
                return lambda: (small_m_tc(x, w_gate_up, token_ids, expert_ids, **kw),
                                small_m_tc(h, w_down, row_ids, expert_ids, **kw))
            return lambda: (grouped_small(x, w_gate_up, token_ids, order, **kw),
                            grouped_small(h, w_down, row_ids, order, **kw))

        for kernel in ("small-tc", "grouped-small"):
            ref = runner(kernel, (64, 64, 4, 0))()
            best = None
            for cfg in configs:
                try:
                    fn = runner(kernel, cfg)
                    out = fn()
                    exact = all(torch.equal(a, b) for a, b in zip(out, ref))
                    us = time_graph(fn, iters=100)
                except Exception as error:  # resource limits for big tiles
                    rows.append({"tokens": tokens, "kernel": kernel, "config": cfg,
                                 "exact": "", "us": "", "status": f"failed: {type(error).__name__}"})
                    continue
                rows.append({"tokens": tokens, "kernel": kernel, "config": cfg,
                             "exact": exact, "us": f"{us:.1f}", "status": "ok"})
                if exact and (best is None or us < best[1]):
                    best = (cfg, us)
            default_us = next(float(r["us"]) for r in rows if r["tokens"] == tokens
                              and r["kernel"] == kernel and r["config"] == (64, 64, 4, 0))
            exact_count = sum(1 for r in rows if r["tokens"] == tokens and r["kernel"] == kernel
                              and r["exact"] is True)
            print(f"tokens={tokens:2d} {kernel:13s} default {default_us:7.1f} us; best exact "
                  f"{best[0]} {best[1]:7.1f} us ({default_us / best[1]:.2f}x); "
                  f"{exact_count}/{len(configs)} configs exact", flush=True)
    with open(args.output_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["tokens", "kernel", "config", "exact", "us", "status"])
        writer.writeheader()
        for row in rows:
            row = dict(row, config="x".join(str(v) for v in row["config"]))
            writer.writerow(row)
    print(f"Saved {args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
