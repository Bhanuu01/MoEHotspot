"""Capture real Mixtral decode expert calls and time stock vs MoEHotspot per layer.

For each batch size, prefill a 128-token prompt and run one decode step with
stock experts, capturing for layers --layers the experts-module inputs (hidden
rows, top-k expert ids, top-k gates) and stock output. Then, on exactly those
inputs, time inside CUDA graphs:
  * stock  : the Transformers experts module (grouped_mm on this cluster)
  * ours   : fixed_grouped_moe, execution adaptive-mix (threshold 16), tuned
Each result is compared with the captured stock output. Everything needed to
repeat the measurement elsewhere (inputs, routes, gates, stock outputs, and the
layer's expert weights) is saved to --save so another venv (vLLM) can time its
own kernel on identical data without loading the model.

Run on a CUDA GPU:  python moe_layer_capture_bench.py --save moe_layer_capture.pt
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse
import os
import statistics

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mixtral_batch_baseline import batch_prompts, exact_prompt_ids
from moe_fixed_triton_baseline import fixed_grouped_moe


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1",
    )
    parser.add_argument("--batch-sizes", default="1,2,4,8,16")
    parser.add_argument("--layers", default="0,15,31")
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--save", default="moe_layer_capture.pt")
    parser.add_argument("--threshold", type=int, default=16,
                        help="adaptive threshold for ours (adaptive-mix) and fused (adaptive-mix-fused)")
    parser.add_argument("--fused-execution", default="adaptive-fused")
    parser.add_argument("--fused-threshold", type=int, default=16)
    parser.add_argument("--captures", type=int, default=1,
                        help="independent CUDA-graph captures per measurement; the reported "
                             "time is their median and all values are saved")
    parser.add_argument("--energy", type=int, default=0,
                        help="also measure GPU energy per call (J) for stock, ours and fused: "
                             "this many interleaved repeats of ~4 s back-to-back graph replays")
    args = parser.parse_args()
    layers = [int(v) for v in args.layers.split(",")]
    sampler = None
    if args.energy:
        from moe_power import PowerSampler, graph_energy, idle_watts
        idle = idle_watts()
        print(f"Idle GPU power before loading the model: {idle:.1f} W", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0},
        low_cpu_mem_usage=True, local_files_only=True,
    )
    model.eval()
    # Mixtral only: the stored layers feed the top-2, FP32-gate kernels and vLLM's fused_experts.
    # Other models: moehotspot_stress.py and moehotspot_tune.py work from the model's config.
    if model.config.model_type != "mixtral":
        raise SystemExit(f"{args.model}: model type {model.config.model_type!r}, this script is for Mixtral")
    if max(layers) >= model.config.num_hidden_layers:
        raise SystemExit(f"--layers {args.layers}: the model has {model.config.num_hidden_layers} layers")
    print("Experts implementation:", getattr(model.config, "_experts_implementation", "?"), flush=True)

    captured = {}
    handles = []
    for index in layers:
        def hook(module, hook_args, hook_kwargs, output, index=index):
            values = list(hook_args) + [hook_kwargs[k] for k in
                                        ("hidden_states", "top_k_index", "top_k_weights")
                                        if k in hook_kwargs]
            hidden, ids, gates = values[:3]
            captured[index] = (
                hidden.reshape(-1, hidden.shape[-1]).clone(), ids.clone(), gates.clone(),
                output.reshape(-1, output.shape[-1]).clone(),
            )
        handles.append(model.model.layers[index].mlp.experts.register_forward_hook(
            hook, with_kwargs=True))

    save = {"layers": layers, "weights": {}, "calls": {}}
    if args.energy:
        save["idle_watts"] = idle
        sampler = PowerSampler()
    for index in layers:
        moe = model.model.layers[index].mlp
        save["weights"][index] = {
            "gate_up_proj": moe.experts.gate_up_proj.detach().cpu(),
            "down_proj": moe.experts.down_proj.detach().cpu(),
            "router": moe.gate.weight.detach().cpu(),
        }

    print("| batch | layer | stock us | ours us | fused us | ours/stock | fused/stock | "
          "ours exact | fused exact | fused==ours | max abs |")
    with torch.inference_mode():
        for batch in (int(v) for v in args.batch_sizes.split(",")):
            ids_in = torch.tensor(
                [exact_prompt_ids(tokenizer, p, args.prompt_length) for p in batch_prompts(batch)],
                device="cuda:0",
            )
            out = model(input_ids=ids_in, use_cache=True)
            next_ids = out.logits[:, -1, :].argmax(-1, keepdim=True)
            captured.clear()
            model(input_ids=next_ids, past_key_values=out.past_key_values, use_cache=True)
            for index in layers:
                hidden, ids, gates, stock_out = captured[index]
                moe = model.model.layers[index].mlp
                experts = moe.experts
                gate_up = experts.gate_up_proj
                inter = gate_up.shape[1] // 2

                def run_stock():
                    return experts(hidden, ids, gates)

                def run_ours(execution="adaptive-mix", threshold=args.threshold):
                    result, _, _, _ = fixed_grouped_moe(
                        hidden, moe.gate.weight, gate_up[:, :inter, :], gate_up[:, inter:, :],
                        experts.down_proj, top_k=moe.top_k, forced_experts=ids,
                        forced_gates=gates, w_gate_up=gate_up, packing="padded-vectorized",
                        execution=execution, combine_mode="fp32",
                        activation_mode="bf16-silu", block_m=32, block_n=128, block_k=64,
                        num_warps=4, adaptive_threshold=threshold,
                    )
                    return result.to(hidden.dtype)

                def run_fused():
                    return run_ours(args.fused_execution, args.fused_threshold)

                ours_out = run_ours()
                max_abs, rel, exact = compare(ours_out, stock_out)
                fused_out = run_fused()
                f_abs, f_rel, f_exact = compare(fused_out, stock_out)
                fused_vs_old = bool(torch.equal(fused_out, ours_out))
                stock_all, ours_all, fused_all = [], [], []
                for _ in range(args.captures):  # interleaved, a fresh graph each time
                    stock_all.append(graph_time_us(run_stock))
                    ours_all.append(graph_time_us(run_ours))
                    fused_all.append(graph_time_us(run_fused))
                stock_us = statistics.median(stock_all)
                ours_us = statistics.median(ours_all)
                fused_us = statistics.median(fused_all)
                print(f"| {batch} | {index} | {stock_us:.1f} | {ours_us:.1f} | {fused_us:.1f} | "
                      f"{stock_us / ours_us:.2f}x | {stock_us / fused_us:.2f}x | {exact} | "
                      f"{f_exact} | {fused_vs_old} | {max(max_abs, f_abs):.3e} |", flush=True)
                energy = {}
                if args.energy:
                    for _ in range(args.energy):  # interleaved
                        for name, fn, est in (("stock", run_stock, stock_us), ("ours", run_ours, ours_us),
                                              ("fused", run_fused, fused_us)):
                            energy.setdefault(name, []).append(graph_energy(fn, sampler, est_us=est))
                    med = {k: statistics.median(e[0] for e in v) for k, v in energy.items()}
                    watts = {k: statistics.median(e[1] for e in v) for k, v in energy.items()}
                    print(f"|   | {index} energy mJ/call (median of {args.energy}): stock "
                          f"{med['stock'] * 1e3:.3f} ({watts['stock']:.0f} W), ours {med['ours'] * 1e3:.3f} "
                          f"({watts['ours']:.0f} W), fused {med['fused'] * 1e3:.3f} ({watts['fused']:.0f} W) |",
                          flush=True)
                save["calls"][(batch, index)] = {
                    "energy": energy,
                    "hidden": hidden.cpu(), "ids": ids.cpu(), "gates": gates.cpu(),
                    "stock_out": stock_out.cpu(), "stock_us": stock_us, "ours_us": ours_us,
                    "ours_exact": exact, "fused_us": fused_us, "fused_exact": f_exact,
                    "stock_all": stock_all, "ours_all": ours_all, "fused_all": fused_all,
                }
    for handle in handles:
        handle.remove()
    if sampler is not None:
        sampler.stop()
    torch.save(save, args.save)
    print(f"Saved {args.save}", flush=True)


if __name__ == "__main__":
    main()
