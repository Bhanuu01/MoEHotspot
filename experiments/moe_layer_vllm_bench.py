"""Time vLLM's fused MoE kernel on the expert calls saved by moe_layer_capture_bench.py.

Run in a venv with vLLM installed, on the same GPU type:
    python moe_layer_vllm_bench.py --load moe_layer_capture.pt
Uses fused_experts(hidden, w13, w2, topk_weights, topk_ids) with Transformers'
gate_up_proj ([E, 2I, H], gate rows first, the layout vLLM uses for w13) and
down_proj ([E, H, I]); BF16, SiLU-and-mul, same top-k ids and gates as stock.
Times inside a CUDA graph, and compares each output with the captured stock one.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse
import contextlib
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


def make_cutedsl_kernel(w13, w2, top_k, max_rows):
    """vLLM's default backend for BF16 MoE on H200: FlashInfer CuteDSL.

    Built as in vLLM 0.35's tests/kernels/moe/test_flashinfer_cutedsl_sm90_moe.py. Returns a
    function (hidden, gates, ids) -> output. Call it inside set_current_vllm_config.
    """
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig, FusedMoEQuantConfig, RoutingMethodType)
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe import (
        FlashInferCuteDSLSm90Experts)
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend, convert_to_unquantized_kernel_format, make_unquantized_moe_kernel)

    experts, two_inter, hidden_dim = w13.shape
    config = FusedMoEConfig(
        num_experts=experts, experts_per_token=top_k, hidden_dim=hidden_dim,
        intermediate_size=two_inter // 2, num_local_experts=experts, num_logical_experts=experts,
        activation=MoEActivation.SILU, device="cuda",
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(), in_dtype=torch.bfloat16,
        routing_method=RoutingMethodType.TopK, max_num_tokens=max_rows)
    backend = UnquantizedMoeBackend.FLASHINFER_CUTEDSL
    w13, w2 = convert_to_unquantized_kernel_format(backend, config, w13.clone(), w2.clone())
    kernel = make_unquantized_moe_kernel(
        FusedMoEQuantConfig.make(), config, backend, FlashInferCuteDSLSm90Experts)
    kernel.fused_experts.process_weights_after_loading(SimpleNamespace(expert_map=None))

    def run(hidden, gates, ids):
        return kernel.apply(hidden_states=hidden, w1=w13, w2=w2, topk_weights=gates, topk_ids=ids,
                            activation=config.activation, global_num_experts=experts, expert_map=None,
                            apply_router_weight_on_input=False)

    return run


def load_fused_experts():
    from vllm.model_executor.layers.fused_moe import fused_experts
    return fused_experts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load", default="moe_layer_capture.pt")
    parser.add_argument("--captures", type=int, default=1)
    parser.add_argument("--energy", type=int, default=0,
                        help="also measure vLLM energy per call: this many repeats of ~4 s replays; "
                             "printed next to the stock/ours/fused energy saved by the capture run")
    parser.add_argument("--energy-csv", default="")
    parser.add_argument("--backend", choices=("triton", "cutedsl"), default="triton",
                        help="triton: vLLM's fused_experts (sections 110-123). cutedsl: the kernel vLLM "
                             "itself picks for BF16 on H200")
    args = parser.parse_args()
    sampler = None
    energy_rows = []
    if args.energy:
        from moe_power import PowerSampler, graph_energy, idle_watts
        idle = idle_watts()
        print(f"Idle GPU power (vLLM process): {idle:.1f} W", flush=True)
        sampler = PowerSampler()
    import vllm
    print(f"vllm {vllm.__version__}, torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}",
          flush=True)
    fused_experts = load_fused_experts()
    print("fused_experts signature:", inspect.signature(fused_experts), flush=True)
    data = torch.load(args.load, weights_only=False)
    weights = {
        index: {k: v.cuda() for k, v in w.items()} for index, w in data["weights"].items()
    }
    cutedsl, scope = {}, contextlib.nullcontext()
    if args.backend == "cutedsl":
        from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
        from vllm.v1.worker.workspace import init_workspace_manager
        init_workspace_manager(torch.device(0))
        scope = set_current_vllm_config(
            VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1)))
    print(f"vLLM MoE backend: {args.backend}", flush=True)
    scope.__enter__()  # for the rest of the process
    print("| batch | layer | stock us | ours us | fused us | vLLM us | vLLM/stock | "
          "vLLM time / fused time | vLLM exact | vLLM max abs | vLLM rel L2 |")
    for (batch, index), call in sorted(data["calls"].items()):
        hidden = call["hidden"].cuda()
        ids = call["ids"].cuda().to(torch.int32)
        gates = call["gates"].cuda().float()
        w13 = weights[index]["gate_up_proj"]
        w2 = weights[index]["down_proj"]

        def run_vllm():
            if args.backend == "cutedsl":
                return cutedsl[index](hidden, gates, ids)
            return fused_experts(hidden, w13, w2, gates, ids)

        try:
            if args.backend == "cutedsl" and index not in cutedsl:
                max_rows = max(c["hidden"].shape[0] for c in data["calls"].values())
                cutedsl[index] = make_cutedsl_kernel(w13, w2, ids.shape[1], max_rows)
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
        if args.energy and call.get("energy"):
            v_e = [graph_energy(run_vllm, sampler, est_us=vllm_us) for _ in range(args.energy)]
            row = {"batch": batch, "layer": index, "idle_w_capture": data.get("idle_watts"),
                   "idle_w_vllm": idle}
            for name, values in list(call["energy"].items()) + [("vllm", v_e)]:
                row[f"{name}_mj"] = 1e3 * statistics.median(e[0] for e in values)
                row[f"{name}_mj_min"] = 1e3 * min(e[0] for e in values)
                row[f"{name}_mj_max"] = 1e3 * max(e[0] for e in values)
                row[f"{name}_w"] = statistics.median(e[1] for e in values)
                row[f"{name}_us"] = statistics.median(e[2] for e in values)
            energy_rows.append(row)
            print(f"|   | {index} energy mJ/call: stock {row['stock_mj']:.3f}, fused {row['fused_mj']:.3f}, "
                  f"vLLM {row['vllm_mj']:.3f} ({row['vllm_w']:.0f} W); vLLM/fused "
                  f"{row['vllm_mj'] / row['fused_mj']:.2f} |", flush=True)
        if args.captures > 1 and "fused_all" in call:
            f_all, v_all = call["fused_all"], vllm_all
            overlap = max(min(f_all), min(v_all)) <= min(max(f_all), max(v_all))
            print(f"|   | {index} ranges over {args.captures} captures: fused "
                  f"{min(f_all):.1f}-{max(f_all):.1f}, vLLM {min(v_all):.1f}-{max(v_all):.1f}, "
                  f"ours {min(call['ours_all']):.1f}-{max(call['ours_all']):.1f}; "
                  f"fused/vLLM ranges overlap: {overlap} |", flush=True)
    if sampler is not None:
        sampler.stop()
    if args.energy_csv and energy_rows:
        import csv
        with open(args.energy_csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(energy_rows[0]))
            writer.writeheader()
            writer.writerows(energy_rows)
        print(f"Saved {args.energy_csv}", flush=True)


if __name__ == "__main__":
    main()
