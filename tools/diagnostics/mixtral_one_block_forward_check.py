"""Patch one Mixtral MoE expert call and compare full-model forward outputs.

The original router and all checkpoint parameters remain untouched. Only the
first layer's expert execution is replaced for a comparison forward. This is
an integration/correctness experiment, not a generation benchmark.
"""
import os, sys  # noqa: E401
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "experiments")]  # moehotspot and the experiment scripts

import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mixtral_batch_baseline import PROMPTS, exact_prompt_ids
from moe_fixed_triton_baseline import fixed_grouped_moe

def error_metrics(actual, expected):
    delta = actual.float() - expected.float()
    return (
        delta.abs().max().item(),
        delta.square().mean().sqrt().item(),
        (delta.norm() / expected.float().norm().clamp_min(1e-12)).item(),
    )


def record_routes(model, input_ids, attention_mask):
    routes = []
    layer_outputs = []
    first_expert_output = []
    handles = []

    def make_hook(layer_index):
        def hook(module, args, output):
            router_weights = output[1].detach().clone()
            expert_ids = output[2].detach().clone()
            routes.append((layer_index, router_weights, expert_ids))

        return hook

    def make_layer_hook(layer_index):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            layer_outputs.append((layer_index, hidden.detach().clone()))

        return hook

    def expert_hook(module, args, output):
        first_expert_output.append(output.detach().clone())

    for index, layer in enumerate(model.model.layers):
        handles.append(layer.mlp.gate.register_forward_hook(make_hook(index)))
        handles.append(layer.register_forward_hook(make_layer_hook(index)))
    handles.append(model.model.layers[0].mlp.experts.register_forward_hook(expert_hook))
    try:
        with torch.inference_mode():
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
    finally:
        for handle in handles:
            handle.remove()
    routes.sort(key=lambda item: item[0])
    layer_outputs.sort(key=lambda item: item[0])
    return output.logits.detach(), routes, layer_outputs, first_expert_output[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1",
    )
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument(
        "--execution", choices=("grouped", "small-gemv"), default="grouped"
    )
    parser.add_argument(
        "--combine-mode", choices=("fp32", "bf16-ordered"), default="fp32",
        help=("fp32 accumulates all weighted routes in FP32; bf16-ordered "
              "tests Transformers-like BF16 rounding during route combination"),
    )
    parser.add_argument(
        "--activation-mode", choices=("current", "bf16-silu"), default="current",
        help=("current uses the original SwiGLU kernel; bf16-silu rounds the "
              "SiLU intermediate to BF16 before multiplying by the up branch"),
    )
    parser.add_argument(
        "--patch-scope", choices=("first", "all"), default="first",
        help="replace expert execution in only layer 0 or in all MoE layers",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This check requires an allocated CUDA GPU.")
    if args.tokens < 1:
        raise ValueError("Token count must be positive.")
    if args.execution == "small-gemv" and args.tokens > 16:
        raise ValueError("The current small-GEMV path supports at most 16 tokens.")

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

    print("Running unchanged Transformers full-model forward...", flush=True)
    (
        reference_logits,
        reference_routes,
        reference_layer_outputs,
        reference_first_expert_output,
    ) = record_routes(model, input_ids, attention_mask)

    def make_triton_expert_forward(moe, gate, up, down, gate_up):
        def triton_expert_forward(hidden_states, top_k_index, top_k_weights):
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
                execution=args.execution,
                combine_mode=args.combine_mode,
                activation_mode=args.activation_mode,
            )
            if not torch.equal(used_indices, top_k_index):
                raise RuntimeError("The expert execution path changed routed expert IDs.")
            if not torch.equal(used_weights, top_k_weights):
                raise RuntimeError("The expert execution path changed router gate weights.")
            return result.to(hidden_states.dtype).reshape_as(hidden_states)

        return triton_expert_forward

    patch_indices = range(len(model.model.layers)) if args.patch_scope == "all" else (0,)
    patched_expert_modules = []
    for layer_index in patch_indices:
        moe = model.model.layers[layer_index].mlp
        experts = moe.experts
        gate_up_weights = experts.gate_up_proj
        intermediate = gate_up_weights.shape[1] // 2
        gate_weights = gate_up_weights[:, :intermediate, :]
        up_weights = gate_up_weights[:, intermediate:, :]
        patched_expert_modules.append((experts, experts.forward))
        experts.forward = make_triton_expert_forward(
            moe, gate_weights, up_weights, experts.down_proj, gate_up_weights
        )

    print(
        f"Patching {args.patch_scope} MoE layer(s) with {args.execution}; "
        f"combine mode: {args.combine_mode}; activation mode: {args.activation_mode}",
        flush=True,
    )
    try:
        (
            patched_logits,
            patched_routes,
            patched_layer_outputs,
            patched_first_expert_output,
        ) = record_routes(model, input_ids, attention_mask)
    finally:
        for experts, original_expert_forward in patched_expert_modules:
            experts.forward = original_expert_forward

    print(f"Input token rows: {args.tokens}; output logits shape: {tuple(reference_logits.shape)}")
    print("First MoE expert output max abs / RMS / relative L2:")
    print("  " + " / ".join(
        f"{value:.6e}"
        for value in error_metrics(patched_first_expert_output, reference_first_expert_output)
    ), flush=True)

    print("Comparing router IDs and weights by layer (baseline vs patched):")
    all_routes_same = True
    first_layer_same = False
    for (layer_a, weights_a, ids_a), (layer_b, weights_b, ids_b) in zip(
        reference_routes, patched_routes
    ):
        ids_same = torch.equal(ids_a, ids_b)
        weights_close = torch.allclose(weights_a, weights_b, atol=1e-6, rtol=1e-6)
        gate_max_abs = (weights_b.float() - weights_a.float()).abs().max().item()
        gate_rms = (weights_b.float() - weights_a.float()).square().mean().sqrt().item()
        changed_rows = int((ids_a != ids_b).any(dim=-1).sum().item())
        print(
            f"layer {layer_a}: IDs same={ids_same}, gates close={weights_close}, "
            f"gate max abs={gate_max_abs:.6e}, gate RMS={gate_rms:.6e}, "
            f"rows with changed expert={changed_rows}",
            flush=True,
        )
        all_routes_same = all_routes_same and ids_same and weights_close
        if layer_a == 0 and layer_b == 0:
            first_layer_same = ids_same and weights_close

    print("Hidden-state error after each transformer layer (max abs / RMS / relative L2):")
    for (layer_a, hidden_a), (layer_b, hidden_b) in zip(
        reference_layer_outputs, patched_layer_outputs
    ):
        metrics = error_metrics(hidden_b, hidden_a)
        print(
            f"layer {layer_a}: " + " / ".join(f"{value:.6e}" for value in metrics),
            flush=True,
        )

    metrics = error_metrics(patched_logits, reference_logits)
    print(
        "Full-model logits max abs / RMS / relative L2: "
        + " / ".join(f"{value:.6e}" for value in metrics),
        flush=True,
    )
    reference_top1 = reference_logits.argmax(dim=-1)
    patched_top1 = patched_logits.argmax(dim=-1)
    top1_matches = reference_top1.eq(patched_top1)
    print(
        "Next-token argmax agreement by input position: "
        + ", ".join("same" if match else "DIFFERENT" for match in top1_matches[0].tolist()),
        flush=True,
    )
    reference_log_probs = torch.log_softmax(reference_logits.float(), dim=-1)
    patched_log_probs = torch.log_softmax(patched_logits.float(), dim=-1)
    reference_probs = reference_log_probs.exp()
    mean_kl = (
        reference_probs * (reference_log_probs - patched_log_probs)
    ).sum(dim=-1).mean().item()
    print(f"Mean per-position KL(reference || patched): {mean_kl:.6e}", flush=True)
    try:
        torch.testing.assert_close(
            patched_logits,
            reference_logits,
            atol=2e-2,
            rtol=2e-2,
        )
        print("PASS: logits meet the provisional BF16 tolerance.", flush=True)
    except AssertionError as error:
        print("FAIL: logits exceed the provisional BF16 tolerance.", flush=True)
        print(str(error).splitlines()[0], flush=True)

    print("First-layer routes/gates unchanged:", first_layer_same, flush=True)
    print("All-layer routes/gates unchanged:", all_routes_same, flush=True)
    print(
        f"Note: Triton expert execution was used in {len(patched_expert_modules)} "
        "MoE layer(s); this is full forward, not autoregressive generation.",
        flush=True,
    )


if __name__ == "__main__":
    main()
