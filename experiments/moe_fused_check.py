"""Bitwise check and timing: fused decode MoE versus the unfused grouped-small path.

Mixtral shapes, random BF16 weights and inputs, random distinct top-2 routes
with softmax gates, 1..16 tokens. Compares the full layer output of
fixed_grouped_moe(execution="grouped-small") and ("grouped-small-fused"), and
times both, plus adaptive-mix, inside CUDA graphs.

Run on a CUDA GPU:  python moe_fused_check.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse

import torch

from moe_fixed_triton_baseline import fixed_grouped_moe
from moe_grouped_small_check import time_graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="1,2,4,8,12,16")
    args = parser.parse_args()
    token_counts = [int(t) for t in args.tokens.split(",")]
    large = max(token_counts) > 16
    torch.manual_seed(0)
    device = "cuda"
    experts, hidden, inter, top_k = 8, 4096, 14336, 2
    w_gate_up = (torch.randn(experts, 2 * inter, hidden, device=device) * 0.02).bfloat16()
    w_down = (torch.randn(experts, hidden, inter, device=device) * 0.02).bfloat16()
    router = torch.randn(experts, hidden, device=device).bfloat16()
    all_exact = True
    baseline = "grouped" if large else "adaptive-mix"
    print(f"tokens  exact_vs_grouped_small  grouped-small us  {baseline} us  fused us  "
          f"fused speedup vs {baseline}")
    for tokens in token_counts:
        x = torch.randn(tokens, hidden, device=device).bfloat16()
        ids = torch.stack([torch.randperm(experts, device=device)[:top_k] for _ in range(tokens)])
        gates = torch.randn(tokens, top_k, device=device).softmax(-1)  # FP32, as Mixtral's router gives them; BF16 gates take the per-route path, which these checks do not test

        def run(execution):
            out, _, _, _ = fixed_grouped_moe(
                x, router, w_gate_up[:, :inter], w_gate_up[:, inter:], w_down, top_k=top_k,
                forced_experts=ids, forced_gates=gates, w_gate_up=w_gate_up,
                execution=execution, combine_mode="fp32", activation_mode="bf16-silu",
                adaptive_threshold=16, packing="padded-vectorized",
                **(dict(block_m=32, block_n=128, block_k=64) if execution == "grouped" else {}),
            )
            return out

        ref = run("grouped-small")
        fused = run("grouped-small-fused")
        exact = torch.equal(ref, fused)
        if not exact:
            diff = (ref - fused).abs()
            print(f"  MISMATCH tokens={tokens}: max abs {float(diff.max()):.3e}, "
                  f"elements differing {int((diff > 0).sum())}", flush=True)
        all_exact &= exact
        gs_us = time_graph(lambda: run("grouped-small"))
        mix_us = time_graph(lambda: run(baseline))
        fused_us = time_graph(lambda: run("grouped-small-fused"))
        print(f"{tokens:6d}  {str(exact):>22}  {gs_us:16.1f}  {mix_us:15.1f}  {fused_us:8.1f}  "
              f"{mix_us / fused_us:6.2f}x", flush=True)
    print(f"fused bitwise equal to grouped-small for all cases: {all_exact}", flush=True)


if __name__ == "__main__":
    main()
