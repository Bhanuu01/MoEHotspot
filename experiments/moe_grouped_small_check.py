"""Bitwise check: expert-grouped small-M kernel versus the per-row small-TC kernel.

Uses Mixtral-shaped random BF16 weights (8 experts, hidden 4096, intermediate
14336, top-2) and random routes for 1..16 tokens. Both projections use the same
16x64x64 dot tile and K order, so outputs should be bitwise identical. Also
times both projections (gate+up and down) with CUDA graphs to show the weight
re-read saving in isolation.

Run on a CUDA GPU:  python moe_grouped_small_check.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import torch

from moe_fixed_triton_baseline import expert_route_order, grouped_small, small_m_tc


def time_graph(fn, iters=200):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    with torch.cuda.graph(graph):
        fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    graph.replay()
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000.0  # microseconds


def main():
    torch.manual_seed(0)
    device = "cuda"
    experts, hidden, intermediate, top_k = 8, 4096, 14336, 2
    w_gate_up = (torch.randn(experts, 2 * intermediate, hidden, device=device) * 0.02).bfloat16()
    w_down = (torch.randn(experts, hidden, intermediate, device=device) * 0.02).bfloat16()
    all_exact = True
    print("tokens  routes  gate_up_exact  down_exact  small-tc us  grouped-small us  speedup")
    for tokens in (1, 2, 4, 8, 12, 16):
        x = torch.randn(tokens, hidden, device=device).bfloat16()
        h = torch.randn(tokens * top_k, intermediate, device=device).bfloat16()
        ids = torch.stack([torch.randperm(experts, device=device)[:top_k] for _ in range(tokens)])
        token_ids = torch.arange(tokens, device=device).repeat_interleave(top_k)
        expert_ids = ids.reshape(-1).to(torch.int32)
        row_ids = torch.arange(tokens * top_k, device=device, dtype=torch.int32)

        def run_tc():
            return (
                small_m_tc(x, w_gate_up, token_ids, expert_ids),
                small_m_tc(h, w_down, row_ids, expert_ids),
            )

        def run_gs():
            order = expert_route_order(expert_ids, experts)
            return (
                grouped_small(x, w_gate_up, token_ids, order),
                grouped_small(h, w_down, row_ids, order),
            )

        tc_gu, tc_down = run_tc()
        gs_gu, gs_down = run_gs()
        gu_exact = torch.equal(tc_gu, gs_gu)
        down_exact = torch.equal(tc_down, gs_down)
        all_exact &= gu_exact and down_exact
        tc_us = time_graph(run_tc)
        gs_us = time_graph(run_gs)
        print(
            f"{tokens:6d}  {tokens * top_k:6d}  {str(gu_exact):>13}  {str(down_exact):>10}  "
            f"{tc_us:11.1f}  {gs_us:16.1f}  {tc_us / gs_us:6.2f}x",
            flush=True,
        )
    print(f"grouped-small bitwise equal to small-tc for all cases: {all_exact}", flush=True)


if __name__ == "__main__":
    main()
