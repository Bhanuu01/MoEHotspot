"""Time vLLM's fused MoE kernel on the expert calls saved by moe_layer_capture_bench.py.

Run in a venv with vLLM installed, on the same GPU type:
    python moe_layer_vllm_bench.py --load moe_layer_capture.pt
Uses fused_experts(hidden, w13, w2, topk_weights, topk_ids) with Transformers'
gate_up_proj ([E, 2I, H], gate rows first, the layout vLLM uses for w13) and
down_proj ([E, H, I]); BF16, SiLU-and-mul, same top-k ids and gates as stock.
Times inside a CUDA graph, and compares each output with the captured stock one.
"""

import argparse
import inspect

import statistics

import torch


def graph_time_us(fn, iters=200, trials=5):
    """Median over trials of mean microseconds per replay of a captured graph."""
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
    results = []
    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        results.append(start.elapsed_time(end) * 1000.0 / iters)
    return statistics.median(results)


def compare(actual, expected):
    diff = actual.float() - expected.float()
    rel = float(diff.norm() / expected.float().norm().clamp_min(1e-12))
    return float(diff.abs().max()), rel, bool(torch.equal(actual, expected))


def load_fused_experts():
    from vllm.model_executor.layers.fused_moe import fused_experts
    return fused_experts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load", default="moe_layer_capture.pt")
    parser.add_argument("--captures", type=int, default=1)
    args = parser.parse_args()
    import vllm
    print(f"vllm {vllm.__version__}, torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}",
          flush=True)
    fused_experts = load_fused_experts()
    print("fused_experts signature:", inspect.signature(fused_experts), flush=True)
    data = torch.load(args.load, weights_only=False)
    weights = {
        index: {k: v.cuda() for k, v in w.items()} for index, w in data["weights"].items()
    }
    print("| batch | layer | stock us | ours us | fused us | vLLM us | vLLM/stock | "
          "vLLM time / fused time | vLLM exact | vLLM max abs | vLLM rel L2 |")
    for (batch, index), call in sorted(data["calls"].items()):
        hidden = call["hidden"].cuda()
        ids = call["ids"].cuda().to(torch.int32)
        gates = call["gates"].cuda().float()
        w13 = weights[index]["gate_up_proj"]
        w2 = weights[index]["down_proj"]

        def run_vllm():
            return fused_experts(hidden, w13, w2, gates, ids)

        try:
            out = run_vllm()
            max_abs, rel, exact = compare(out, call["stock_out"].cuda())
            vllm_all = [graph_time_us(run_vllm) for _ in range(args.captures)]
            vllm_us = statistics.median(vllm_all)
        except Exception as error:
            print(f"| {batch} | {index} | FAILED: {type(error).__name__}: {error} |", flush=True)
            continue
        fused_us = call.get("fused_us", float("nan"))
        print(f"| {batch} | {index} | {call['stock_us']:.1f} | {call['ours_us']:.1f} | "
              f"{fused_us:.1f} | {vllm_us:.1f} | {call['stock_us'] / vllm_us:.2f}x | "
              f"{vllm_us / fused_us:.2f} | {exact} | {max_abs:.3e} | {rel:.3e} |",
              flush=True)
        if args.captures > 1 and "fused_all" in call:
            f_all, v_all = call["fused_all"], vllm_all
            overlap = max(min(f_all), min(v_all)) <= min(max(f_all), max(v_all))
            print(f"|   | {index} ranges over {args.captures} captures: fused "
                  f"{min(f_all):.1f}-{max(f_all):.1f}, vLLM {min(v_all):.1f}-{max(v_all):.1f}, "
                  f"ours {min(call['ours_all']):.1f}-{max(call['ours_all']):.1f}; "
                  f"fused/vLLM ranges overlap: {overlap} |", flush=True)


if __name__ == "__main__":
    main()
