"""Plan A diagnosis (measurement only): why vLLM's fused MoE beats ours at batch 48-128.

On the expert calls saved by moe_layer_capture_bench.py, for one implementation per process
(ours needs the main venv, vLLM its own venv), report per (batch, layer):
  - routes per expert (sorted), active experts, padded rows for 16/32/64-row tiles
  - CUDA-graph time per call (median of --captures fresh graphs)
  - effective weight bandwidth = active experts * one expert's BF16 weights / time, and % of HBM peak
  - kernel breakdown from torch.profiler over --prof-iters eager calls: launches per call and
    device time per call for every kernel
  - exactness vs the captured stock output
Usage:
  python moe_planA_diag.py --load CAP.pt --impl ours --json out_ours.json
  python moe_planA_diag.py --load CAP.pt --impl vllm --json out_vllm.json
No kernel code is changed; ours runs with the code defaults (adaptive-all-fused, 128-row hand-over).
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import json
import math
import statistics

import torch

HBM_PEAK = 4.8e12  # H200 HBM3e, bytes/s


def graph_time_us(fn, iters=200, trials=5):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(trials):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            graph.replay()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e) * 1000.0 / iters)
    return statistics.median(out)


def kernel_breakdown(fn, iters):
    from torch.profiler import ProfilerActivity, profile
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    rows = []
    for ev in prof.key_averages():
        dev = getattr(ev, "device_time_total", None)
        if dev is None:
            dev = getattr(ev, "cuda_time_total", 0)
        if dev <= 0 or ev.count == 0:
            continue
        rows.append({"kernel": ev.key[:120], "launches_per_call": ev.count / iters,
                     "us_per_call": dev / iters})
    rows.sort(key=lambda r: -r["us_per_call"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", required=True)
    ap.add_argument("--impl", choices=["ours", "vllm"], required=True)
    ap.add_argument("--batches", default="48,64,96,128")
    ap.add_argument("--captures", type=int, default=5)
    ap.add_argument("--prof-iters", type=int, default=20)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    batches = {int(b) for b in args.batches.split(",")}
    data = torch.load(args.load, weights_only=False)
    weights = {i: {k: v.cuda() for k, v in w.items()} for i, w in data["weights"].items()}
    print(f"impl {args.impl}, torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}", flush=True)
    if args.impl == "vllm":
        import vllm
        from vllm.model_executor.layers.fused_moe import fused_experts
        print("vllm", vllm.__version__, flush=True)
    else:
        from moe_fixed_triton_baseline import fixed_grouped_moe
    results = []
    for (batch, index), call in sorted(data["calls"].items()):
        if batch not in batches:
            continue
        hidden = call["hidden"].cuda()
        ids = call["ids"].cuda()
        gates = call["gates"].cuda()
        w13 = weights[index]["gate_up_proj"]
        w2 = weights[index]["down_proj"]
        n_exp, two_i, hsz = w13.shape
        inter = two_i // 2
        if args.impl == "vllm":
            ids32, gates32 = ids.to(torch.int32), gates.float()

            def run():
                return fused_experts(hidden, w13, w2, gates32, ids32)
        else:
            router = weights[index]["router"]

            def run():
                result, _, _, _ = fixed_grouped_moe(
                    hidden, router, w13[:, :inter, :], w13[:, inter:, :], w2, top_k=ids.shape[1],
                    forced_experts=ids, forced_gates=gates, w_gate_up=w13, packing="padded-vectorized",
                    execution="adaptive-all-fused", combine_mode="fp32", activation_mode="bf16-silu",
                    block_m=32, block_n=128, block_k=64, num_warps=4, adaptive_threshold=128)
                return result.to(hidden.dtype)
        out = run()
        exact = bool(torch.equal(out, call["stock_out"].cuda()))
        times = [graph_time_us(run) for _ in range(args.captures)]
        t = statistics.median(times)
        counts = torch.bincount(ids.flatten().long(), minlength=n_exp).tolist()
        active = sum(1 for c in counts if c > 0)
        per_expert_bytes = (w13[0].numel() + w2[0].numel()) * w13.element_size()
        wbytes = active * per_expert_bytes
        pad = {m: sum(math.ceil(c / m) * m - c for c in counts if c) for m in (16, 32, 64)}
        tiles = {m: sum(math.ceil(c / m) for c in counts if c) for m in (16, 32, 64)}
        prof = kernel_breakdown(run, args.prof_iters)
        r = {"impl": args.impl, "batch": batch, "layer": index, "routes": int(ids.numel()),
             "routes_per_expert": sorted(counts, reverse=True), "active_experts": active,
             "padded_rows": pad, "row_tiles": tiles, "graph_us": t, "graph_us_all": times,
             "weight_GBps": wbytes / (t * 1e-6) / 1e9, "pct_hbm_peak": 100 * wbytes / (t * 1e-6) / HBM_PEAK,
             "exact_vs_stock": exact, "kernels": prof,
             "eager_launches_per_call": sum(k["launches_per_call"] for k in prof),
             "eager_kernel_us_per_call": sum(k["us_per_call"] for k in prof)}
        results.append(r)
        print(f"| {batch} | {index} | {t:.1f} us | {r['weight_GBps']:.0f} GB/s ({r['pct_hbm_peak']:.1f}%) | "
              f"exact {exact} | routes/expert {r['routes_per_expert']} | pad64 {pad[64]} | "
              f"launches {r['eager_launches_per_call']:.1f} |", flush=True)
        for k in prof[:6]:
            print(f"|   | {k['launches_per_call']:.1f}x {k['us_per_call']:.1f} us {k['kernel']} |", flush=True)
    json.dump(results, open(args.json, "w"), indent=1)
    print("Saved", args.json, flush=True)


if __name__ == "__main__":
    main()
