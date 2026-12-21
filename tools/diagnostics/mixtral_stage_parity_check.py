"""Compare Transformers and Triton intermediates for real Mixtral routes."""
import os, sys  # noqa: E401
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "experiments")]  # moehotspot and the experiment scripts

import argparse
import os

import torch
import torch.nn.functional as F
import triton
from transformers import AutoModelForCausalLM, AutoTokenizer

from mixtral_batch_baseline import PROMPTS, exact_prompt_ids
from mixtral_one_block_forward_check import error_metrics
from moe_fixed_triton_baseline import (
    _pack_expert_tiles,
    fixed_grouped_moe,
    grouped_mm,
    swiglu_kernel,
    swiglu_kernel_bf16_silu_round,
)


def report(name, actual, reference):
    values = error_metrics(actual, reference)
    print(
        f"{name} max abs / RMS / relative L2: "
        + " / ".join(f"{value:.6e}" for value in values),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1",
    )
    parser.add_argument("--tokens", type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This check requires an allocated CUDA GPU.")
    if args.tokens < 1:
        raise ValueError("Token count must be positive.")

    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Loading model from:", args.model, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()

    input_ids = torch.tensor(
        [exact_prompt_ids(tokenizer, PROMPTS[0], args.tokens)],
        dtype=torch.long,
        device="cuda:0",
    )
    attention_mask = torch.ones_like(input_ids)
    captured = {}

    def capture_expert_inputs(module, args):
        hidden, expert_ids, gates = args[:3]
        captured["hidden"] = hidden.detach().clone()
        captured["expert_ids"] = expert_ids.detach().clone()
        captured["gates"] = gates.detach().clone()

    def capture_stock_expert_output(module, args, output):
        captured["stock_expert_output"] = output.detach().clone()

    first_moe = model.model.layers[0].mlp
    input_handle = first_moe.experts.register_forward_pre_hook(capture_expert_inputs)
    output_handle = first_moe.experts.register_forward_hook(capture_stock_expert_output)
    try:
        print("Capturing real first-layer inputs and router outputs...", flush=True)
        with torch.inference_mode():
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        input_handle.remove()
        output_handle.remove()

    x = captured["hidden"].reshape(-1, captured["hidden"].shape[-1]).contiguous()
    expert_ids = captured["expert_ids"]
    gates = captured["gates"]
    stock_expert_output = captured["stock_expert_output"].reshape_as(x)
    top_k = expert_ids.shape[-1]
    gate_up_weights = first_moe.experts.gate_up_proj
    down_weights = first_moe.experts.down_proj
    num_experts, two_intermediate, hidden = gate_up_weights.shape
    intermediate = two_intermediate // 2

    token_ids = torch.arange(x.shape[0], device=x.device).repeat_interleave(top_k)
    slot_ids = torch.arange(top_k, device=x.device).repeat(x.shape[0])
    flat_experts = expert_ids.reshape(-1)
    order = flat_experts.argsort(stable=True)
    packed_token_ids = token_ids[order]
    packed_slots = slot_ids[order]
    packed_experts = flat_experts[order]
    packed_gates = gates[packed_token_ids, packed_slots]

    block_m = 16
    (
        packed_x,
        counts,
        offsets,
        tile_experts,
        tile_rows,
        valid_positions,
        _,
    ) = _pack_expert_tiles(
        x,
        packed_token_ids,
        packed_gates,
        packed_experts,
        num_experts,
        block_m,
        packing="padded",
    )

    print(
        f"Layer 0: token rows={x.shape[0]}, hidden={hidden}, "
        f"intermediate={intermediate}, experts={num_experts}, top_k={top_k}",
        flush=True,
    )
    print(
        "Real route IDs (first 8 prompt rows):",
        expert_ids[:8].detach().cpu().tolist(),
        flush=True,
    )
    print(
        "Routed rows per expert:",
        torch.bincount(packed_experts, minlength=num_experts).detach().cpu().tolist(),
        flush=True,
    )

    with torch.inference_mode():
        # Triton implementation. grouped_mm returns BF16 tensors because its
        # output buffer has the activation dtype, just like the HF linear output.
        triton_z = grouped_mm(
            packed_x,
            gate_up_weights,
            counts,
            offsets,
            tile_experts,
            tile_rows,
            block_m=block_m,
        )
        triton_h_padded = torch.empty(
            (packed_x.shape[0], intermediate), device=x.device, dtype=x.dtype
        )
        swiglu_kernel[(triton.cdiv(packed_x.shape[0] * intermediate, 256),)](
            triton_z,
            triton_h_padded,
            packed_x.shape[0],
            intermediate,
            256,
        )
        triton_h_bf16_silu_round = torch.empty_like(triton_h_padded)
        swiglu_kernel_bf16_silu_round[
            (triton.cdiv(packed_x.shape[0] * intermediate, 256),)
        ](
            triton_z,
            triton_h_bf16_silu_round,
            packed_x.shape[0],
            intermediate,
            256,
        )
        triton_y = grouped_mm(
            triton_h_padded,
            down_weights,
            counts,
            offsets,
            tile_experts,
            tile_rows,
            block_m=block_m,
        )
        triton_y_bf16_silu_round = grouped_mm(
            triton_h_bf16_silu_round,
            down_weights,
            counts,
            offsets,
            tile_experts,
            tile_rows,
            block_m=block_m,
        )

        # Transformers reference, evaluated expert-by-expert on the exact
        # same hidden rows/routes and filled into the same expert-sorted order.
        # Reference intermediates use compact route order. Triton intermediates
        # use padded expert segments, so compare Triton[valid_positions] to
        # these compact reference arrays rather than placing references at
        # route indices and then indexing them with padded offsets.
        route_count = packed_token_ids.numel()
        ref_z = torch.empty(
            (route_count, two_intermediate), device=x.device, dtype=x.dtype
        )
        ref_h = torch.empty(
            (route_count, intermediate), device=x.device, dtype=x.dtype
        )
        ref_y = torch.empty(
            (route_count, hidden), device=x.device, dtype=x.dtype
        )
        for expert in range(num_experts):
            positions = torch.where(packed_experts == expert)[0]
            if positions.numel() == 0:
                continue
            expert_x = x.index_select(0, packed_token_ids[positions])
            z = F.linear(expert_x, gate_up_weights[expert])
            gate, up = z.chunk(2, dim=-1)
            h = F.silu(gate) * up
            y = F.linear(h, down_weights[expert])
            ref_z[positions] = z
            ref_h[positions] = h
            ref_y[positions] = y

        valid = valid_positions
        report("Gate+up projection", triton_z[valid], ref_z)
        report("SwiGLU activation (current)", triton_h_padded[valid], ref_h)
        report(
            "SwiGLU activation (round SiLU to BF16 first)",
            triton_h_bf16_silu_round[valid],
            ref_h,
        )
        report("Down projection (current activation)", triton_y[valid], ref_y)
        report(
            "Down projection (BF16-rounded SiLU candidate)",
            triton_y_bf16_silu_round[valid],
            ref_y,
        )

        route_weights = packed_gates.unsqueeze(-1)
        triton_contributions = (
            triton_y[valid].float() * route_weights.float()
        ).to(x.dtype)
        reference_contributions = (
            ref_y.float() * route_weights.float()
        ).to(x.dtype)
        triton_bf16_silu_contributions = (
            triton_y_bf16_silu_round[valid].float() * route_weights.float()
        ).to(x.dtype)
        report(
            "Per-route weighted contribution (current activation)",
            triton_contributions,
            reference_contributions,
        )
        report(
            "Per-route weighted contribution (BF16-rounded SiLU candidate)",
            triton_bf16_silu_contributions,
            reference_contributions,
        )

        # Mirror Transformers' sequence of per-expert index_add_ updates so
        # projection/activation errors remain separate from combine ordering.
        triton_combined = torch.zeros((x.shape[0], hidden), device=x.device, dtype=x.dtype)
        triton_bf16_silu_combined = torch.zeros_like(triton_combined)
        reference_combined = torch.zeros_like(triton_combined)
        for expert in range(num_experts):
            mask = packed_experts == expert
            expert_tokens = packed_token_ids[mask]
            triton_combined.index_add_(
                0, expert_tokens, triton_contributions[mask]
            )
            triton_bf16_silu_combined.index_add_(
                0, expert_tokens, triton_bf16_silu_contributions[mask]
            )
            reference_combined.index_add_(
                0, expert_tokens, reference_contributions[mask]
            )
        report(
            "Combined output (current activation, BF16 expert-order sum)",
            triton_combined,
            reference_combined,
        )
        report(
            "Combined output (BF16-rounded SiLU candidate, BF16 expert-order sum)",
            triton_bf16_silu_combined,
            reference_combined,
        )

        gate_weights = gate_up_weights[:, :intermediate, :]
        up_weights = gate_up_weights[:, intermediate:, :]
        for combine_mode in ("fp32", "bf16-ordered"):
            actual_output, _, _, _ = fixed_grouped_moe(
                x,
                first_moe.gate.weight,
                gate_weights,
                up_weights,
                down_weights,
                top_k=top_k,
                forced_experts=expert_ids,
                forced_gates=gates,
                w_gate_up=gate_up_weights,
                execution="grouped",
                combine_mode=combine_mode,
                activation_mode="bf16-silu",
            )
            report(
                f"fixed_grouped_moe output ({combine_mode}) vs manual F.linear reference",
                actual_output,
                reference_combined,
            )
            report(
                f"fixed_grouped_moe output ({combine_mode}) vs manual staged BF16-SiLU combine",
                actual_output,
                triton_bf16_silu_combined,
            )
            report(
                f"fixed_grouped_moe output ({combine_mode}) vs actual Transformers expert output",
                actual_output,
                stock_expert_output,
            )
            report(
                f"fixed_grouped_moe output ({combine_mode}) after BF16 model-boundary cast vs actual Transformers expert output",
                actual_output.to(x.dtype),
                stock_expert_output,
            )
        report(
            "Manual F.linear reference vs actual Transformers expert output",
            reference_combined,
            stock_expert_output,
        )

    print("Done: this is a single-layer numerical diagnostic, not a speed benchmark.", flush=True)


if __name__ == "__main__":
    main()
