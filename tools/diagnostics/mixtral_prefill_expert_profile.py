"""Profile fixed-input stock versus Triton Mixtral expert prefill execution.

Captures a real prompt-prefill pass, then replays each of the 32 expert calls
with the same hidden states, routes, and router weights. It excludes attention,
KV-cache generation, and model loading from the expert replay timings.
"""
import os, sys  # noqa: E401
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "experiments")]  # moehotspot and the experiment scripts

import argparse
import os
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mixtral_batch_baseline import PROMPTS, exact_prompt_ids
from mixtral_triton_generation_benchmark import generate
from moe_fixed_triton_baseline import fixed_grouped_moe


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--prompt-length", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--packing",
        choices=("padded", "padded-vectorized", "padded-fused", "compact"),
        default="padded",
    )
    parser.add_argument("--block-m", type=int, default=16)
    parser.add_argument("--block-n", type=int, default=64)
    parser.add_argument("--block-k", type=int, default=64)
    parser.add_argument("--num-warps", type=int, default=4)
    return parser.parse_args()


def capture_prefill(model, tokenizer, batch_size, prompt_length):
    prompts = PROMPTS[:batch_size]
    prompt_ids = [
        exact_prompt_ids(tokenizer, prompt, prompt_length) for prompt in prompts
    ]
    input_ids = torch.tensor(prompt_ids, dtype=torch.long, device="cuda:0")
    inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    _, routes, trace = generate(model, inputs, tokenizer, 1, capture_routes=True)
    layers = model.model.layers
    expected_calls = len(layers)
    if not (
        len(routes)
        == len(trace["router_inputs"])
        == len(trace["expert_outputs"])
        == expected_calls
    ):
        raise RuntimeError(
            "Expected one captured prefill expert call per model layer; got "
            f"routes={len(routes)}, inputs={len(trace['router_inputs'])}, "
            f"outputs={len(trace['expert_outputs'])}, layers={expected_calls}."
        )

    records = []
    for route, router_input, expert_output in zip(
        routes, trace["router_inputs"], trace["expert_outputs"]
    ):
        layer_route, gates_cpu, ids_cpu = route
        layer_input, hidden_cpu = router_input
        layer_output, expected_cpu = expert_output
        if layer_route != layer_input or layer_route != layer_output:
            raise RuntimeError("Captured route/input/output layer ordering differs.")
        layer = layers[layer_route]
        experts = layer.mlp.experts
        gate_up = experts.gate_up_proj
        intermediate = gate_up.shape[1] // 2
        device = gate_up.device
        hidden = hidden_cpu.to(device).reshape(-1, hidden_cpu.shape[-1]).contiguous()
        ids = ids_cpu.to(device)
        gates = gates_cpu.to(device)
        counts = torch.bincount(ids_cpu.reshape(-1), minlength=gate_up.shape[0])
        records.append(
            {
                "layer": layer_route,
                "experts": experts,
                "router": layer.mlp.gate.weight,
                "hidden": hidden,
                "ids": ids,
                "gates": gates,
                "expected": expected_cpu.to(device),
                "gate_up": gate_up,
                "w_gate": gate_up[:, :intermediate, :],
                "w_up": gate_up[:, intermediate:, :],
                "w_down": experts.down_proj,
                "top_k": layer.mlp.top_k,
                "routed_rows_per_expert": counts.tolist(),
            }
        )
    return records


def run_expert_pass(
    records,
    mode,
    profile=False,
    verify=False,
    packing="padded",
    block_m=16,
    block_n=64,
    block_k=64,
    num_warps=4,
):
    """Run all captured layer calls once; optionally collect per-call events."""
    layer_profiles = []
    stage_profiles = []
    for record in records:
        layer = record["layer"]
        hidden = record["hidden"]
        if profile:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            host_start = time.perf_counter()
            start.record()

        if mode == "stock":
            actual = record["experts"].forward(
                hidden, record["ids"], record["gates"]
            )
        else:
            timings = [] if profile else None
            actual, _, _, _ = fixed_grouped_moe(
                hidden,
                record["router"],
                record["w_gate"],
                record["w_up"],
                record["w_down"],
                top_k=record["top_k"],
                forced_experts=record["ids"],
                forced_gates=record["gates"],
                w_gate_up=record["gate_up"],
                packing=packing,
                execution="grouped",
                combine_mode="fp32",
                activation_mode="bf16-silu",
                stage_timings=timings,
                block_m=block_m,
                block_n=block_n,
                block_k=block_k,
                num_warps=num_warps,
            )
            actual = actual.to(hidden.dtype)
            if profile:
                for timing in timings:
                    timing["layer"] = layer
                    stage_profiles.append(timing)

        if profile:
            host_ms = (time.perf_counter() - host_start) * 1000.0
            end.record()
            layer_profiles.append(
                {"layer": layer, "start": start, "end": end, "host_ms": host_ms}
            )

        if verify:
            expected = record["expected"]
            difference = actual.float() - expected.float()
            record["exact"] = torch.equal(actual, expected)
            record["max_abs"] = float(difference.abs().max().item())
            record["diff_sq"] = float(difference.square().sum().item())
            record["ref_sq"] = float(expected.float().square().sum().item())

    if profile:
        torch.cuda.synchronize()
        for profile_record in layer_profiles:
            profile_record["cuda_ms"] = profile_record["start"].elapsed_time(
                profile_record["end"]
            )
        for profile_record in stage_profiles:
            profile_record["cuda_ms"] = profile_record["start"].elapsed_time(
                profile_record["end"]
            )
    return layer_profiles, stage_profiles


def timed_expert_pass(
    records,
    mode,
    packing="padded",
    block_m=16,
    block_n=64,
    block_k=64,
    num_warps=4,
):
    torch.cuda.synchronize()
    start = time.perf_counter()
    run_expert_pass(
        records,
        mode,
        packing=packing,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_warps=num_warps,
    )
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0


def report_correctness(records):
    exact = sum(record["exact"] for record in records)
    max_abs = max(record["max_abs"] for record in records)
    diff_sq = sum(record["diff_sq"] for record in records)
    ref_sq = sum(record["ref_sq"] for record in records)
    rel_l2 = (diff_sq / ref_sq) ** 0.5 if ref_sq else 0.0
    print(
        f"Route-locked prefill expert outputs: exact={exact}/{len(records)}; "
        f"max abs={max_abs:.6e}; aggregate relative L2={rel_l2:.6e}",
        flush=True,
    )


def report_profile(label, layer_profiles, stage_profiles):
    layer_cuda_ms = sum(record["cuda_ms"] for record in layer_profiles)
    layer_host_ms = sum(record["host_ms"] for record in layer_profiles)
    print(
        f"{label} profiled expert calls: CUDA-event sum={layer_cuda_ms:.3f} ms; "
        f"host-call sum={layer_host_ms:.3f} ms",
        flush=True,
    )
    if stage_profiles:
        names = ("route_sort", "expert_pack", "gate_up_gemm", "swiglu", "down_gemm", "combine")
        for name in names:
            stage_records = [item for item in stage_profiles if item["stage"] == name]
            if not stage_records:
                continue
            print(
                f"  {name}: CUDA-event sum="
                f"{sum(item['cuda_ms'] for item in stage_records):.3f} ms; "
                f"host-call sum={sum(item['host_ms'] for item in stage_records):.3f} ms",
                flush=True,
            )
    slow_layers = sorted(layer_profiles, key=lambda item: item["host_ms"], reverse=True)[:5]
    print(
        "  Highest host-call layers (layer: host ms / CUDA-event ms): "
        + ", ".join(
            f"{item['layer']}: {item['host_ms']:.2f}/{item['cuda_ms']:.2f}"
            for item in slow_layers
        ),
        flush=True,
    )


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This diagnostic requires an allocated CUDA GPU.")
    if not 1 <= args.batch_size <= len(PROMPTS):
        raise ValueError(f"Batch size must be in 1..{len(PROMPTS)}")
    if args.prompt_length < 1 or args.repeats < 1:
        raise ValueError("Prompt length and repeats must be positive")

    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Model:", args.model, flush=True)
    print(
        f"Fixed-input prefill expert profile: batch={args.batch_size}, "
        f"prompt length={args.prompt_length}, repeats={args.repeats}; "
        f"packing={args.packing}; GEMM tile=({args.block_m}, {args.block_n}, "
        f"{args.block_k}); warps={args.num_warps}; stock and Triton receive identical "
        "captured inputs/routes/gates",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()

    print("Capturing one real prompt-prefill expert call per layer...", flush=True)
    records = capture_prefill(model, tokenizer, args.batch_size, args.prompt_length)
    total_rows = sum(record["hidden"].shape[0] for record in records)
    print(
        f"Captured calls={len(records)}; token rows/call="
        f"{records[0]['hidden'].shape[0]}; total token rows across layers={total_rows}; "
        f"routed rows/call={records[0]['hidden'].shape[0] * records[0]['top_k']}",
        flush=True,
    )
    print(
        "Layer 0 routed rows per expert:",
        records[0]["routed_rows_per_expert"],
        flush=True,
    )

    with torch.inference_mode():
        print("Warming stock expert replay...", flush=True)
        run_expert_pass(records, "stock", verify=True)
        print("Warming grouped Triton expert replay (includes compilation)...", flush=True)
        run_expert_pass(
            records,
            "triton",
            verify=True,
            packing=args.packing,
            block_m=args.block_m,
            block_n=args.block_n,
            block_k=args.block_k,
            num_warps=args.num_warps,
        )
        report_correctness(records)

        print("Collecting separate per-layer and grouped-stage diagnostic timings...", flush=True)
        stock_layer_profile, _ = run_expert_pass(records, "stock", profile=True)
        triton_layer_profile, triton_stage_profile = run_expert_pass(
            records,
            "triton",
            profile=True,
            packing=args.packing,
            block_m=args.block_m,
            block_n=args.block_n,
            block_k=args.block_k,
            num_warps=args.num_warps,
        )
        report_profile("Stock", stock_layer_profile, [])
        report_profile("Triton grouped", triton_layer_profile, triton_stage_profile)

        print("Measuring uninstrumented fixed-input replay wall time...", flush=True)
        stock_times = []
        triton_times = []
        for repeat in range(1, args.repeats + 1):
            stock_ms = timed_expert_pass(records, "stock")
            triton_ms = timed_expert_pass(
                records,
                "triton",
                packing=args.packing,
                block_m=args.block_m,
                block_n=args.block_n,
                block_k=args.block_k,
                num_warps=args.num_warps,
            )
            stock_times.append(stock_ms)
            triton_times.append(triton_ms)
            print(
                f"Repeat {repeat}: stock={stock_ms:.3f} ms; "
                f"Triton grouped={triton_ms:.3f} ms",
                flush=True,
            )

    stock_median = statistics.median(stock_times)
    triton_median = statistics.median(triton_times)
    print(
        f"Fixed-input prefill expert replay medians: stock={stock_median:.3f} ms; "
        f"Triton grouped={triton_median:.3f} ms; "
        f"Triton/stock latency={triton_median / stock_median:.3f}x",
        flush=True,
    )
    print(
        "Note: these timings exclude attention and generation; CUDA/host stage sums "
        "are nested diagnostics and must not be added together.",
        flush=True,
    )


if __name__ == "__main__":
    main()
