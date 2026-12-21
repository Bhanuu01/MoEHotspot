"""Compare stock Transformers generation with all-layer Triton expert execution.

Uses identical checkpoint, prompts, greedy decoding, generation lengths, warmup,
and timed repeats. The measured interval covers full ``generate`` latency,
including Python route packing/dispatch and Triton execution.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse
import csv
import os
import statistics
import time
from datetime import datetime

import torch
import torch.nn.functional as F
import triton
from transformers import AutoModelForCausalLM, AutoTokenizer

from mixtral_batch_baseline import batch_prompts, PROMPTS, exact_prompt_ids
from moe_fixed_triton_baseline import (
    SMALL_TC_MAX_ROWS,
    fixed_grouped_moe,
    small_m_gemv,
    small_m_tc,
    swiglu_kernel_bf16_silu_round,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1",
    )
    parser.add_argument("--batch-sizes", default="1,4,8,12,16")
    parser.add_argument("--prompt-length", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--execution",
        choices=("grouped", "small-gemv", "small-tc", "grouped-small",
                 "grouped-small-fused", "adaptive", "adaptive-tc", "adaptive-gs",
                 "adaptive-mix", "adaptive-fused", "adaptive-mix-fused",
                 "small-tc-fused", "adaptive-all-fused"),
        default="grouped",
        help=("expert execution path; adaptive modes use a small-workload "
              "kernel through --adaptive-threshold token rows"),
    )
    parser.add_argument(
        "--combine-mode",
        choices=("fp32", "bf16-ordered"),
        default="fp32",
        help=("route-combine accumulation: fp32 or Transformers-like "
              "BF16 rounding and expert-order accumulation"),
    )
    parser.add_argument(
        "--packing",
        choices=("padded", "padded-vectorized", "padded-fused", "compact"),
        default="padded",
        help="grouped expert-row packing strategy",
    )
    parser.add_argument("--block-m", type=int, default=16)
    parser.add_argument("--block-n", type=int, default=64)
    parser.add_argument("--block-k", type=int, default=64)
    parser.add_argument("--num-warps", type=int, default=4)
    parser.add_argument(
        "--adaptive-threshold",
        type=int,
        default=12,
        help=("select small-GEMV/small-TC when the expert input has at most "
              "this many token rows; used by adaptive execution modes"),
    )
    parser.add_argument("--output-csv", default="")
    parser.add_argument(
        "--keep-grouped-mm-decode",
        action="store_true",
        help=("stop generate() from switching stock experts to batched_mm for decoding. "
              "batched_mm gathers one copy of the expert weights per route, which needs "
              "about 56 GiB at batch 128 and runs out of memory; grouped_mm does not"),
    )
    parser.add_argument(
        "--time-on-route-variation",
        action="store_true",
        help=("allow timing after greedy token IDs match when expert IDs vary, "
              "but only if route-locked expert replay is exact"),
    )
    parser.add_argument(
        "--phase-profile",
        action="store_true",
        help=("run separate CUDA-event diagnostics for prefill, cached decode, "
              "and expert-module calls; exclude these passes from timed repeats"),
    )
    return parser.parse_args()


def make_triton_forward(
    moe, execution="grouped", combine_mode="fp32", packing="padded",
    block_m=16, block_n=64, block_k=64, num_warps=4,
    adaptive_threshold=12, validate_routes=True,
):
    """Build a Triton replacement for one Mixtral experts forward.

    ``validate_routes`` compares the returned expert IDs and gates with the
    router's on every call. Each comparison synchronizes with the host, so the
    CUDA-graph benchmark disables it; the IDs and gates are passed through
    unchanged either way.
    """
    experts = moe.experts
    gate_up = experts.gate_up_proj
    intermediate = gate_up.shape[1] // 2
    gate = gate_up[:, :intermediate, :]
    up = gate_up[:, intermediate:, :]
    down = experts.down_proj

    def forward(hidden_states, top_k_index, top_k_weights):
        hidden_rows = hidden_states.reshape(-1, hidden_states.shape[-1])
        result, used_indices, used_weights, _ = fixed_grouped_moe(
            hidden_rows,
            moe.gate.weight,
            gate,
            up,
            down,
            top_k=moe.top_k,
            forced_experts=top_k_index,
            forced_gates=top_k_weights,
            w_gate_up=gate_up,
            packing=packing,
            execution=execution,
            combine_mode=combine_mode,
            activation_mode="bf16-silu",
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            num_warps=num_warps,
            adaptive_threshold=adaptive_threshold,
        )
        if validate_routes:
            if not torch.equal(used_indices, top_k_index):
                raise RuntimeError("Triton path changed the original expert IDs.")
            if not torch.equal(used_weights, top_k_weights):
                raise RuntimeError("Triton path changed the original router weights.")
        return result.to(hidden_states.dtype).reshape_as(hidden_states)

    return forward


def patch_all_experts(
    model, execution="grouped", combine_mode="fp32", packing="padded",
    block_m=16, block_n=64, block_k=64, num_warps=4,
    adaptive_threshold=12, validate_routes=True,
):
    originals = []
    for layer in model.model.layers:
        experts = layer.mlp.experts
        originals.append((experts, experts.forward))
        experts.forward = make_triton_forward(
            layer.mlp,
            execution=execution,
            combine_mode=combine_mode,
            packing=packing,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            num_warps=num_warps,
            adaptive_threshold=adaptive_threshold,
            validate_routes=validate_routes,
        )
    return originals


def restore_experts(originals):
    for experts, original_forward in originals:
        experts.forward = original_forward


def generate(model, inputs, tokenizer, new_tokens, capture_routes=False):
    routes = []
    router_inputs = []
    expert_outputs = []
    attention_outputs = []
    layer_outputs = []
    handles = []
    if capture_routes:
        for layer_index, layer in enumerate(model.model.layers):
            def hook(module, args, output, layer_index=layer_index):
                routes.append(
                    (
                        layer_index,
                        output[1].detach().cpu().clone(),
                        output[2].detach().cpu().clone(),
                    )
                )
                router_inputs.append(
                    (layer_index, args[0].detach().cpu().clone())
                )
            handles.append(layer.mlp.gate.register_forward_hook(hook))

            def expert_hook(module, args, output, layer_index=layer_index):
                expert_outputs.append(
                    (layer_index, output.detach().cpu().clone())
                )
            handles.append(layer.mlp.experts.register_forward_hook(expert_hook))

            def attention_hook(module, args, output, layer_index=layer_index):
                hidden = output[0] if isinstance(output, (tuple, list)) else output
                attention_outputs.append(
                    (layer_index, hidden.detach().cpu().clone())
                )
            handles.append(layer.self_attn.register_forward_hook(attention_hook))

            def layer_hook(module, args, output, layer_index=layer_index):
                hidden = output[0] if isinstance(output, (tuple, list)) else output
                layer_outputs.append(
                    (layer_index, hidden.detach().cpu().clone())
                )
            handles.append(layer.register_forward_hook(layer_hook))
    try:
        with torch.inference_mode():
            sequences = model.generate(
                **inputs,
                max_new_tokens=new_tokens,
                min_new_tokens=new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    stage_trace = {
        "router_inputs": router_inputs,
        "expert_outputs": expert_outputs,
        "attention_outputs": attention_outputs,
        "layer_outputs": layer_outputs,
    } if capture_routes else None
    return sequences.detach().cpu(), routes, stage_trace


def timed_generate(model, inputs, tokenizer, new_tokens, repeats):
    # Compile Triton and warm the full output length before measuring.
    generate(model, inputs, tokenizer, new_tokens)
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for repeat in range(1, repeats + 1):
        start = time.perf_counter()
        generate(model, inputs, tokenizer, new_tokens)
        elapsed = time.perf_counter() - start
        samples.append(elapsed)
        print(f"Run {repeat}: {elapsed:.3f} s", flush=True)
    median_seconds = statistics.median(samples)
    return samples, median_seconds, torch.cuda.max_memory_allocated() / (1024**3)


def profile_generate_phases(model, inputs, tokenizer, new_tokens, batch_size, label):
    """Profile one separate generation pass using CUDA events and host timers."""
    model_calls = []
    expert_calls = []
    active_model_calls = []
    handles = []

    def model_pre_hook(module, args, kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args and torch.is_tensor(args[0]):
            input_ids = args[0]
        sequence_length = int(input_ids.shape[-1]) if torch.is_tensor(input_ids) else -1
        record = {
            "phase": "prefill" if sequence_length > 1 else "decode",
            "start": torch.cuda.Event(enable_timing=True),
            "end": torch.cuda.Event(enable_timing=True),
            "host_start": time.perf_counter(),
        }
        record["start"].record()
        active_model_calls.append(record)
        model_calls.append(record)

    def model_post_hook(module, args, kwargs, output):
        record = active_model_calls.pop()
        record["end"].record()
        record["host_ms"] = (time.perf_counter() - record["host_start"]) * 1000.0

    for layer_index, layer in enumerate(model.model.layers):
        active_expert_calls = []

        def expert_pre_hook(
            module, args, layer_index=layer_index,
            active_expert_calls=active_expert_calls,
        ):
            hidden = args[0] if args else None
            rows = int(hidden.shape[0]) if torch.is_tensor(hidden) else -1
            record = {
                "layer": layer_index,
                "phase": "prefill" if rows > batch_size else "decode",
                "start": torch.cuda.Event(enable_timing=True),
                "end": torch.cuda.Event(enable_timing=True),
                "host_start": time.perf_counter(),
            }
            record["start"].record()
            active_expert_calls.append(record)
            expert_calls.append(record)

        def expert_post_hook(module, args, output, active_expert_calls=active_expert_calls):
            record = active_expert_calls.pop()
            record["end"].record()
            record["host_ms"] = (time.perf_counter() - record["host_start"]) * 1000.0

        handles.append(layer.mlp.experts.register_forward_pre_hook(expert_pre_hook))
        handles.append(layer.mlp.experts.register_forward_hook(expert_post_hook))

    handles.append(model.register_forward_pre_hook(model_pre_hook, with_kwargs=True))
    handles.append(model.register_forward_hook(model_post_hook, with_kwargs=True))
    wall_start = time.perf_counter()
    try:
        generate(model, inputs, tokenizer, new_tokens, capture_routes=False)
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    total_wall_ms = (time.perf_counter() - wall_start) * 1000.0

    def event_ms(record):
        return record["start"].elapsed_time(record["end"])

    print(
        f"Phase profile ({label}; separate diagnostic pass): "
        f"end-to-end wall={total_wall_ms:.3f} ms; CUDA/host call sums below "
        "are nested measurements and must not be added together",
        flush=True,
    )
    for phase in ("prefill", "decode"):
        phase_model = [record for record in model_calls if record["phase"] == phase]
        phase_expert = [record for record in expert_calls if record["phase"] == phase]
        model_cuda_ms = sum(event_ms(record) for record in phase_model)
        expert_cuda_ms = sum(event_ms(record) for record in phase_expert)
        model_host_ms = sum(record["host_ms"] for record in phase_model)
        expert_host_ms = sum(record["host_ms"] for record in phase_expert)
        print(
            f"  {phase}: forwards={len(phase_model)}, model CUDA={model_cuda_ms:.3f} ms, "
            f"expert calls={len(phase_expert)}, expert CUDA={expert_cuda_ms:.3f} ms, "
            f"model host-call sum={model_host_ms:.3f} ms, "
            f"expert host-call sum={expert_host_ms:.3f} ms",
            flush=True,
        )


def compare_routes(reference_routes, candidate_routes):
    metrics = {
        "route_record_count_matches": len(reference_routes) == len(candidate_routes),
        "expert_ids_match": True,
        "changed_expert_rows": 0,
        "first_expert_id_difference": "",
        "gate_weights_exact": True,
        "gate_max_abs": 0.0,
        "gate_rms": 0.0,
        "gate_relative_l2": 0.0,
        "first_gate_difference": "",
    }
    if len(reference_routes) != len(candidate_routes):
        metrics["expert_ids_match"] = False
        return metrics, (
            f"route-hook count differs: {len(reference_routes)} vs "
            f"{len(candidate_routes)}"
        )
    diff_sq_sum = 0.0
    ref_sq_sum = 0.0
    value_count = 0
    for index, (reference, candidate) in enumerate(zip(reference_routes, candidate_routes)):
        layer_ref, gates_ref, ids_ref = reference
        layer_new, gates_new, ids_new = candidate
        if layer_ref != layer_new:
            metrics["expert_ids_match"] = False
            continue
        if not torch.equal(ids_ref, ids_new):
            metrics["expert_ids_match"] = False
            if ids_ref.shape == ids_new.shape:
                changed_rows = (ids_ref != ids_new).any(dim=-1)
                changed_count = int(changed_rows.sum().item())
                metrics["changed_expert_rows"] += changed_count
                if changed_count and not metrics["first_expert_id_difference"]:
                    token_row = int(changed_rows.nonzero(as_tuple=False)[0].item())
                    metrics["first_expert_id_difference"] = (
                        f"layer {layer_ref}, forward {index // 32}, token row {token_row}: "
                        f"{ids_ref[token_row].tolist()} vs {ids_new[token_row].tolist()}"
                    )
            elif not metrics["first_expert_id_difference"]:
                metrics["first_expert_id_difference"] = (
                    f"layer {layer_ref}, forward {index // 32} (ID tensor shape differs)"
                )
        if gates_ref.shape != gates_new.shape:
            metrics["gate_weights_exact"] = False
            metrics["first_gate_difference"] = (
                f"layer {layer_ref}, forward {index // 32} (shape differs)"
            )
            continue
        diff = (gates_ref.float() - gates_new.float()).abs()
        max_diff = float(diff.max().item()) if diff.numel() else 0.0
        diff_sq_sum += float(diff.square().sum().item())
        ref_sq_sum += float(gates_ref.float().square().sum().item())
        value_count += diff.numel()
        metrics["gate_max_abs"] = max(metrics["gate_max_abs"], max_diff)
        if not torch.equal(gates_ref, gates_new):
            metrics["gate_weights_exact"] = False
            if not metrics["first_gate_difference"]:
                metrics["first_gate_difference"] = (
                    f"layer {layer_ref}, forward {index // 32}"
                )
    metrics["gate_rms"] = (diff_sq_sum / value_count) ** 0.5 if value_count else 0.0
    metrics["gate_relative_l2"] = (
        diff_sq_sum / ref_sq_sum
    ) ** 0.5 if ref_sq_sum else 0.0
    message = (
        f"{len(reference_routes)} records; expert IDs same="
        f"{metrics['expert_ids_match']} (changed token rows="
        f"{metrics['changed_expert_rows']}); gate tensors exact="
        f"{metrics['gate_weights_exact']}; gate max abs="
        f"{metrics['gate_max_abs']:.6e}, RMS={metrics['gate_rms']:.6e}, "
        f"relative L2={metrics['gate_relative_l2']:.6e}"
    )
    if metrics["first_gate_difference"]:
        message += f"; first gate difference: {metrics['first_gate_difference']}"
    if metrics["first_expert_id_difference"]:
        message += f"; first expert-ID difference: {metrics['first_expert_id_difference']}"
    return metrics, message


def first_tensor_difference(reference_records, candidate_records, label):
    if len(reference_records) != len(candidate_records):
        return f"{label} record count differs: {len(reference_records)} vs {len(candidate_records)}"
    for index, (reference, candidate) in enumerate(zip(reference_records, candidate_records)):
        layer_ref, tensor_ref = reference
        layer_new, tensor_new = candidate
        if layer_ref != layer_new or tensor_ref.shape != tensor_new.shape:
            return (
                f"{label} record {index} structure differs "
                f"(layers {layer_ref}/{layer_new}, shapes "
                f"{tuple(tensor_ref.shape)}/{tuple(tensor_new.shape)})"
            )
        if not torch.equal(tensor_ref, tensor_new):
            diff = (tensor_ref.float() - tensor_new.float()).abs()
            diff_sq = float(diff.square().sum().item())
            reference_sq = float(tensor_ref.float().square().sum().item())
            rms = float(diff.square().mean().sqrt().item())
            relative_l2 = (diff_sq / reference_sq) ** 0.5 if reference_sq else 0.0
            return (
                f"{label}: layer {layer_ref}, forward {index // 32}; "
                f"max abs={float(diff.max().item()):.6e}, RMS={rms:.6e}, "
                f"relative L2={relative_l2:.6e}"
            )
    return f"{label}: all {len(reference_records)} records match exactly"


def compare_stage_traces(reference_trace, candidate_trace):
    router_message = first_tensor_difference(
        reference_trace["router_inputs"], candidate_trace["router_inputs"],
        "first router-input difference",
    )
    expert_message = first_tensor_difference(
        reference_trace["expert_outputs"], candidate_trace["expert_outputs"],
        "first expert-output difference",
    )
    attention_message = first_tensor_difference(
        reference_trace["attention_outputs"], candidate_trace["attention_outputs"],
        "first attention-output difference",
    )
    layer_message = first_tensor_difference(
        reference_trace["layer_outputs"], candidate_trace["layer_outputs"],
        "first transformer-layer-output difference",
    )
    return router_message, expert_message, attention_message, layer_message


def replay_first_decode_layer(
    model,
    reference_routes,
    reference_trace,
    layer_index,
    combine_mode="fp32",
    packing="padded",
):
    """Replay one stock layer's first-decode input through Triton paths."""
    route_index = 32 + layer_index  # prefill records, then first decode call
    if len(reference_routes) <= route_index or len(reference_trace["expert_outputs"]) <= route_index:
        print(f"Layer-{layer_index} replay skipped: first decode capture is missing.", flush=True)
        return
    route_layer, gates_cpu, ids_cpu = reference_routes[route_index]
    expert_layer, reference_cpu = reference_trace["expert_outputs"][route_index]
    input_layer, hidden_cpu = reference_trace["router_inputs"][route_index]
    if route_layer != layer_index or expert_layer != layer_index or input_layer != layer_index:
        print(f"Layer-{layer_index} replay skipped: capture ordering was unexpected.", flush=True)
        return

    moe = model.model.layers[layer_index].mlp
    experts = moe.experts
    gate_up_weights = experts.gate_up_proj
    intermediate = gate_up_weights.shape[1] // 2
    hidden = hidden_cpu.to(gate_up_weights.device).reshape(-1, hidden_cpu.shape[-1])
    ids = ids_cpu.to(gate_up_weights.device)
    gates = gates_cpu.to(gate_up_weights.device)
    reference = reference_cpu.to(gate_up_weights.device)
    gate_weights = gate_up_weights[:, :intermediate, :]
    up_weights = gate_up_weights[:, intermediate:, :]

    def report_error(name, actual, expected):
        difference = (actual.float() - expected.float()).abs()
        difference_sq = float(difference.square().sum().item())
        expected_sq = float(expected.float().square().sum().item())
        rms = float(difference.square().mean().sqrt().item())
        relative_l2 = (difference_sq / expected_sq) ** 0.5 if expected_sq else 0.0
        print(
            f"Small-M stage {name}: max abs={float(difference.max().item()):.6e}, "
            f"RMS={rms:.6e}, relative L2={relative_l2:.6e}",
            flush=True,
        )

    route_token_ids = torch.arange(
        hidden.shape[0], device=hidden.device
    ).repeat_interleave(moe.top_k)
    route_expert_ids = ids.reshape(-1).to(torch.int32)
    flat_gates = gates.reshape(-1)
    with torch.inference_mode():
        reference_gate_up = torch.cat(
            [
                F.linear(
                    hidden[route_token_ids[row]:route_token_ids[row] + 1],
                    gate_up_weights[route_expert_ids[row].long()],
                )
                for row in range(route_token_ids.numel())
            ],
            dim=0,
        )
        reference_gate, reference_up = reference_gate_up.chunk(2, dim=-1)
        reference_hidden = F.silu(reference_gate) * reference_up
        reference_down = torch.cat(
            [
                F.linear(
                    reference_hidden[row:row + 1],
                    experts.down_proj[route_expert_ids[row].long()],
                )
                for row in range(route_token_ids.numel())
            ],
            dim=0,
        )
        route_rows = torch.arange(route_token_ids.numel(), device=hidden.device)
        reference_combined = torch.zeros(
            (hidden.shape[0], hidden.shape[1]), device=hidden.device,
            dtype=torch.float32,
        )
        reference_combined.index_add_(
            0, route_token_ids,
            reference_down.float() * flat_gates.float().unsqueeze(-1),
        )
        for mode, projection in (("small-gemv", small_m_gemv), ("small-tc", small_m_tc)):
            mode_gate_up = projection(
                hidden, gate_up_weights, route_token_ids, route_expert_ids
            )
            report_error(f"{mode} gate+up projection", mode_gate_up, reference_gate_up)
            mode_hidden = torch.empty(
                (route_token_ids.numel(), intermediate),
                device=hidden.device,
                dtype=hidden.dtype,
            )
            swiglu_kernel_bf16_silu_round[(triton.cdiv(
                route_token_ids.numel() * intermediate, 256
            ),)](
                mode_gate_up, mode_hidden, route_token_ids.numel(), intermediate, 256
            )
            report_error(f"{mode} SwiGLU", mode_hidden, reference_hidden)
            mode_down = projection(
                mode_hidden, experts.down_proj, route_rows, route_expert_ids
            )
            report_error(f"{mode} down projection", mode_down, reference_down)
            mode_combined = torch.zeros_like(reference_combined)
            mode_combined.index_add_(
                0, route_token_ids,
                mode_down.float() * flat_gates.float().unsqueeze(-1),
            )
            report_error(
                f"{mode} weighted combine (BF16 boundary)",
                mode_combined.to(hidden.dtype),
                reference_combined.to(hidden.dtype),
            )

    with torch.inference_mode():
        for execution in ("grouped", "small-gemv", "small-tc", "grouped-small",
                          "grouped-small-fused"):
            result, _, _, _ = fixed_grouped_moe(
                hidden,
                moe.gate.weight,
                gate_weights,
                up_weights,
                experts.down_proj,
                top_k=moe.top_k,
                forced_experts=ids,
                forced_gates=gates,
                w_gate_up=gate_up_weights,
                packing=packing,
                execution=execution,
                combine_mode=combine_mode,
                activation_mode="bf16-silu",
            )
            result = result.to(reference.dtype)
            diff = (result.float() - reference.float()).abs()
            diff_sq = float(diff.square().sum().item())
            reference_sq = float(reference.float().square().sum().item())
            rms = float(diff.square().mean().sqrt().item())
            relative_l2 = (diff_sq / reference_sq) ** 0.5 if reference_sq else 0.0
            print(
                f"Replay stock layer-{layer_index} first-decode input, {execution}: "
                f"max abs={float(diff.max().item()):.6e}, RMS={rms:.6e}, "
                f"relative L2={relative_l2:.6e}",
                flush=True,
            )


def replay_all_stock_expert_calls(
    model,
    reference_routes,
    reference_trace,
    execution,
    combine_mode="fp32",
    packing="padded",
    block_m=16,
    block_n=64,
    block_k=64,
    num_warps=4,
    adaptive_threshold=12,
):
    """Check every expert kernel call on captured stock inputs/routes/gates."""
    total_sq = 0.0
    reference_sq = 0.0
    max_abs = 0.0
    mismatches = 0
    first_mismatch = None
    call_count = min(
        len(reference_routes),
        len(reference_trace["router_inputs"]),
        len(reference_trace["expert_outputs"]),
    )
    if call_count == 0:
        print("Route-locked all-layer replay skipped: no stock trace was captured.", flush=True)
        return False

    for record_index in range(call_count):
        layer_index, gates_cpu, ids_cpu = reference_routes[record_index]
        input_layer, hidden_cpu = reference_trace["router_inputs"][record_index]
        output_layer, expected_cpu = reference_trace["expert_outputs"][record_index]
        if layer_index != input_layer or layer_index != output_layer:
            raise RuntimeError(
                f"Route-locked trace layer ordering differs at record {record_index}."
            )

        moe = model.model.layers[layer_index].mlp
        experts = moe.experts
        gate_up = experts.gate_up_proj
        intermediate = gate_up.shape[1] // 2
        device = gate_up.device
        hidden = hidden_cpu.to(device).reshape(-1, hidden_cpu.shape[-1])
        ids = ids_cpu.to(device)
        gates = gates_cpu.to(device)
        expected = expected_cpu.to(device)
        gate_weights = gate_up[:, :intermediate, :]
        up_weights = gate_up[:, intermediate:, :]

        call_execution = execution
        if execution == "adaptive-tc":
            call_execution = (
                "small-tc" if hidden.shape[0] <= adaptive_threshold else "grouped"
            )
        elif execution == "adaptive":
            call_execution = (
                "small-gemv" if hidden.shape[0] <= adaptive_threshold else "grouped"
            )
        elif execution == "adaptive-gs":
            call_execution = (
                "grouped-small" if hidden.shape[0] <= adaptive_threshold else "grouped"
            )
        elif execution == "adaptive-mix-fused":
            call_execution = (
                "small-tc" if hidden.shape[0] <= SMALL_TC_MAX_ROWS
                else "grouped-small-fused" if hidden.shape[0] <= adaptive_threshold
                else "grouped"
            )
        elif execution == "adaptive-all-fused":
            call_execution = (
                "small-tc-fused" if hidden.shape[0] <= SMALL_TC_MAX_ROWS
                else "grouped-small-fused" if hidden.shape[0] <= adaptive_threshold
                else "grouped"
            )
        elif execution == "adaptive-fused":
            call_execution = (
                "grouped-small-fused" if hidden.shape[0] <= adaptive_threshold else "grouped"
            )
        elif execution == "adaptive-mix":
            call_execution = (
                "small-tc" if hidden.shape[0] <= SMALL_TC_MAX_ROWS
                else "grouped-small" if hidden.shape[0] <= adaptive_threshold
                else "grouped"
            )

        with torch.inference_mode():
            actual, _, _, _ = fixed_grouped_moe(
                hidden,
                moe.gate.weight,
                gate_weights,
                up_weights,
                experts.down_proj,
                top_k=moe.top_k,
                forced_experts=ids,
                forced_gates=gates,
                w_gate_up=gate_up,
                packing=packing,
                execution=call_execution,
                combine_mode=combine_mode,
                activation_mode="bf16-silu",
                block_m=block_m,
                block_n=block_n,
                block_k=block_k,
                num_warps=num_warps,
                adaptive_threshold=adaptive_threshold,
            )
            actual = actual.to(hidden.dtype)

        difference = actual.float() - expected.float()
        if difference.numel():
            max_abs = max(max_abs, float(difference.abs().max().item()))
        total_sq += float(difference.square().sum().item())
        reference_sq += float(expected.float().square().sum().item())
        if not torch.equal(actual, expected):
            mismatches += 1
            if first_mismatch is None:
                rms = float(difference.square().mean().sqrt().item())
                ref_norm = float(expected.float().norm().item())
                rel_l2 = float(difference.norm().item()) / max(ref_norm, 1e-12)
                first_mismatch = (
                    f"layer {layer_index}, forward {record_index // 32}, "
                    f"path={call_execution}, max abs={float(difference.abs().max().item()):.6e}, "
                    f"RMS={rms:.6e}, relative L2={rel_l2:.6e}"
                )

    relative_l2 = (total_sq / reference_sq) ** 0.5 if reference_sq else 0.0
    print(
        f"Route-locked all-layer replay ({execution}): {call_count} stock expert calls; "
        f"exact BF16-boundary outputs={call_count - mismatches}/{call_count}; "
        f"max abs={max_abs:.6e}; aggregate relative L2={relative_l2:.6e}",
        flush=True,
    )
    if first_mismatch:
        print("First route-locked replay difference: " + first_mismatch, flush=True)
    return mismatches == 0


def main():
    args = parse_args()
    batch_sizes = [int(value) for value in args.batch_sizes.split(",")]
    if not batch_sizes or min(batch_sizes) < 1:
        raise ValueError("Batch sizes must be positive")
    if args.prompt_length < 1 or args.new_tokens < 1 or args.repeats < 1:
        raise ValueError("Prompt length, output length, and repeats must be positive")

    output_csv = args.output_csv or (
        "mixtral_triton_generation_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
    )
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Model:", args.model, flush=True)
    print(
        f"Precision: BF16; decoding: greedy; patched scope: all 32 MoE layers; "
        f"Triton execution: {args.execution}; combine mode: {args.combine_mode}; "
        f"packing: {args.packing}; GEMM tile=({args.block_m}, {args.block_n}, "
        f"{args.block_k}); warps={args.num_warps}; "
        f"adaptive threshold={args.adaptive_threshold} rows",
        flush=True,
    )
    print(
        f"Workloads: batches={batch_sizes}, prompt_tokens={args.prompt_length}, "
        f"new_tokens={args.new_tokens}, timed_repeats={args.repeats}",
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
    if args.keep_grouped_mm_decode:
        import contextlib
        model._optimize_model_for_decode = contextlib.nullcontext
        print("Stock decode keeps grouped_mm (generate() batched_mm switch disabled)", flush=True)

    results = []
    for batch_size in batch_sizes:
            prompts = batch_prompts(batch_size)
            prompt_ids = [
                exact_prompt_ids(tokenizer, prompt, args.prompt_length)
                for prompt in prompts
            ]
            input_ids = torch.tensor(prompt_ids, dtype=torch.long, device="cuda:0")
            attention_mask = torch.ones_like(input_ids)
            inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
            print(
                f"\n=== batch={batch_size}; prompt length={args.prompt_length}; "
                f"new tokens/request={args.new_tokens} ===",
                flush=True,
            )
            print("Benchmarking stock Transformers...", flush=True)
            stock_samples, stock_median, stock_peak = timed_generate(
                model, inputs, tokenizer, args.new_tokens, args.repeats
            )
            stock_output, stock_routes, stock_trace = generate(
                model, inputs, tokenizer, args.new_tokens, capture_routes=True
            )
            stock_repeat_output, stock_repeat_routes, stock_repeat_trace = generate(
                model, inputs, tokenizer, args.new_tokens, capture_routes=True
            )
            stock_repeat_metrics, stock_repeat_message = compare_routes(
                stock_routes, stock_repeat_routes
            )
            (
                stock_repeat_router,
                stock_repeat_expert,
                stock_repeat_attention,
                stock_repeat_layer,
            ) = compare_stage_traces(
                stock_trace, stock_repeat_trace
            )
            print(
                "Stock repeatability: "
                f"generated IDs same={torch.equal(stock_output, stock_repeat_output)}; "
                f"{stock_repeat_message}; {stock_repeat_router}; {stock_repeat_expert}; "
                f"{stock_repeat_attention}; {stock_repeat_layer}",
                flush=True,
            )
            route_locked_exact = replay_all_stock_expert_calls(
                model,
                stock_routes,
                stock_trace,
                args.execution,
                args.combine_mode,
                args.packing,
                args.block_m,
                args.block_n,
                args.block_k,
                args.num_warps,
                args.adaptive_threshold,
            )
            if args.phase_profile:
                profile_generate_phases(
                    model, inputs, tokenizer, args.new_tokens, batch_size, "stock"
                )
            if args.execution in ("adaptive", "adaptive-tc", "adaptive-gs", "adaptive-mix", "adaptive-fused", "adaptive-mix-fused", "adaptive-all-fused") and args.new_tokens > 1:
                replay_first_decode_layer(
                    model,
                    stock_routes,
                    stock_trace,
                    0,
                    args.combine_mode,
                    args.packing,
                )
                if args.prompt_length >= 512:
                    replay_first_decode_layer(
                        model,
                        stock_routes,
                        stock_trace,
                        15,
                        args.combine_mode,
                        args.packing,
                    )
            stock_throughput = batch_size * args.new_tokens / stock_median
            print(
                f"Stock median={stock_median:.4f}s; aggregate throughput="
                f"{stock_throughput:.2f} tokens/s; peak={stock_peak:.2f} GiB",
                flush=True,
            )
            results.append({
                "implementation": "transformers",
                "batch_size": batch_size,
                "prompt_tokens_per_request": args.prompt_length,
                "new_tokens_per_request": args.new_tokens,
                "repeats": args.repeats,
                "run_seconds": ";".join(f"{value:.6f}" for value in stock_samples),
                "median_batch_latency_seconds": f"{stock_median:.6f}",
                "aggregate_output_tokens_per_second": f"{stock_throughput:.6f}",
                "peak_pytorch_gpu_memory_gib": f"{stock_peak:.6f}",
                "generation_ids_match_stock": True,
                "expert_ids_match_stock": True,
                "gate_weights_exact_stock": True,
                "gate_max_abs_stock": 0.0,
                "gate_rms_stock": 0.0,
                "gate_relative_l2_stock": 0.0,
                "timed_with_route_variation": False,
                "packing": args.packing,
                "adaptive_threshold": args.adaptive_threshold,
                "block_m": args.block_m,
                "block_n": args.block_n,
                "block_k": args.block_k,
                "num_warps": args.num_warps,
            })

            # Pair stock and Triton measurements at each batch size, then
            # restore stock forwards before measuring the next workload.
            originals = patch_all_experts(
                model,
                execution=args.execution,
                combine_mode=args.combine_mode,
                packing=args.packing,
                block_m=args.block_m,
                block_n=args.block_n,
                block_k=args.block_k,
                num_warps=args.num_warps,
                adaptive_threshold=args.adaptive_threshold,
            )
            try:
                print(
                    f"Patched expert execution in all 32 layers "
                    f"({args.execution}, bf16-silu).",
                    flush=True,
                )
                candidate_output, candidate_routes, candidate_trace = generate(
                    model, inputs, tokenizer, args.new_tokens, capture_routes=True
                )
                output_matches = torch.equal(stock_output, candidate_output)
                route_metrics, route_message = compare_routes(stock_routes, candidate_routes)
                (
                    router_input_message,
                    expert_output_message,
                    attention_output_message,
                    layer_output_message,
                ) = compare_stage_traces(stock_trace, candidate_trace)
                print(
                    f"Greedy generated IDs match stock: {output_matches}; "
                    f"router comparison: {route_message}",
                    flush=True,
                )
                print(router_input_message, flush=True)
                print(expert_output_message, flush=True)
                print(attention_output_message, flush=True)
                print(layer_output_message, flush=True)
                _, repeat_route_message = compare_routes(
                    stock_repeat_routes, candidate_routes
                )
                (
                    repeat_router_input_message,
                    repeat_expert_output_message,
                    repeat_attention_output_message,
                    repeat_layer_output_message,
                ) = compare_stage_traces(stock_repeat_trace, candidate_trace)
                print(
                    "Candidate vs second stock capture: "
                    f"generated IDs same={torch.equal(stock_repeat_output, candidate_output)}; "
                    f"{repeat_route_message}; {repeat_router_input_message}; "
                    f"{repeat_expert_output_message}; {repeat_attention_output_message}; "
                    f"{repeat_layer_output_message}",
                    flush=True,
                )
                if args.phase_profile:
                    profile_generate_phases(
                        model,
                        inputs,
                        tokenizer,
                        args.new_tokens,
                        batch_size,
                        "Triton",
                    )
                if not output_matches:
                    raise RuntimeError(
                        "Triton generation changed output tokens; stopping before timing this batch."
                    )
                timed_with_route_variation = False
                if not route_metrics["expert_ids_match"]:
                    if args.time_on_route_variation and route_locked_exact:
                        timed_with_route_variation = True
                        print(
                            "WARNING: expert IDs vary from the stock capture; "
                            "route-locked expert replay is exact. Timing will be "
                            "reported separately from strict route parity.",
                            flush=True,
                        )
                    else:
                        raise RuntimeError(
                            "Triton generation changed selected experts; stopping before timing. "
                            "Use --time-on-route-variation only when route-locked replay is exact."
                        )

                print("Benchmarking all-layer Triton...", flush=True)
                triton_samples, triton_median, triton_peak = timed_generate(
                    model, inputs, tokenizer, args.new_tokens, args.repeats
                )
                triton_throughput = batch_size * args.new_tokens / triton_median
                print(
                    f"Triton median={triton_median:.4f}s; aggregate throughput="
                    f"{triton_throughput:.2f} tokens/s; peak={triton_peak:.2f} GiB",
                    flush=True,
                )
                results.append({
                    "implementation": (
                        f"triton_all_layers_{args.execution}_bf16_silu_"
                    f"{args.packing}_bm{args.block_m}_bn{args.block_n}_"
                    f"bk{args.block_k}_w{args.num_warps}_mle{args.adaptive_threshold}"
                    ),
                    "batch_size": batch_size,
                    "prompt_tokens_per_request": args.prompt_length,
                    "new_tokens_per_request": args.new_tokens,
                    "repeats": args.repeats,
                    "run_seconds": ";".join(f"{value:.6f}" for value in triton_samples),
                    "median_batch_latency_seconds": f"{triton_median:.6f}",
                    "aggregate_output_tokens_per_second": f"{triton_throughput:.6f}",
                    "peak_pytorch_gpu_memory_gib": f"{triton_peak:.6f}",
                    "generation_ids_match_stock": output_matches,
                    "expert_ids_match_stock": route_metrics["expert_ids_match"],
                    "gate_weights_exact_stock": route_metrics["gate_weights_exact"],
                    "gate_max_abs_stock": f"{route_metrics['gate_max_abs']:.9e}",
                    "gate_rms_stock": f"{route_metrics['gate_rms']:.9e}",
                    "gate_relative_l2_stock": f"{route_metrics['gate_relative_l2']:.9e}",
                    "timed_with_route_variation": timed_with_route_variation,
                    "packing": args.packing,
                    "adaptive_threshold": args.adaptive_threshold,
                    "block_m": args.block_m,
                    "block_n": args.block_n,
                    "block_k": args.block_k,
                    "num_warps": args.num_warps,
                })
            finally:
                restore_experts(originals)

    with open(output_csv, "w", newline="") as csv_file:
        fieldnames = list(results[0].keys())
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved results to: {os.path.abspath(output_csv)}", flush=True)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires an allocated CUDA GPU.")
    main()
