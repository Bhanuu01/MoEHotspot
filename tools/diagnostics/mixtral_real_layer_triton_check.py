"""Route-locked correctness check using a real Mixtral checkpoint.

This does not replace the full model's expert implementation. It captures the
input to the first real Mixtral MoE block, asks the unchanged router for its
top-k routes/gates, and compares the standard expert computation with the
existing Triton grouped and small-M paths using those exact routes and weights.
"""
import os, sys  # noqa: E401
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "experiments")]  # moehotspot and the experiment scripts

import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from moe_fixed_triton_baseline import fixed_grouped_moe


def errors(actual, expected):
    delta = actual.float() - expected.float()
    max_abs = delta.abs().max().item()
    rms = delta.square().mean().sqrt().item()
    relative_l2 = (delta.norm() / expected.float().norm().clamp_min(1e-12)).item()
    return max_abs, rms, relative_l2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1",
    )
    parser.add_argument("--tokens", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.tokens <= 16:
        raise ValueError("Use 1..16 tokens so both current Triton paths can run.")
    if not torch.cuda.is_available():
        raise RuntimeError("This check requires an allocated CUDA GPU.")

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

    # Capture the actual first MoE block input during a normal model forward.
    block = model.model.layers[0].mlp
    captured = {}

    def save_moe_input(module, inputs):
        hidden = inputs[0]
        captured["hidden"] = hidden.detach().reshape(-1, hidden.shape[-1]).clone()

    hook = block.register_forward_pre_hook(save_moe_input)
    prompt = (
        "Explain how a mixture of experts model routes tokens to experts, "
        "and why it uses only a subset of experts for each token."
    )
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=args.tokens,
    )
    input_ids = encoded["input_ids"].to("cuda:0")
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to("cuda:0")

    with torch.inference_mode():
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hook.remove()

    hidden = captured["hidden"]
    if hidden.shape[0] != args.tokens:
        raise RuntimeError(
            f"Expected {args.tokens} captured token rows, got {hidden.shape[0]}"
        )

    with torch.inference_mode():
        _, top_k_weights, top_k_index = block.gate(hidden)
        reference = block.experts(hidden, top_k_index, top_k_weights)

        gate_up = block.experts.gate_up_proj
        down = block.experts.down_proj
        intermediate = gate_up.shape[1] // 2
        gate = gate_up[:, :intermediate, :]
        up = gate_up[:, intermediate:, :]

        print(
            f"First MoE layer: tokens={hidden.shape[0]}, hidden={hidden.shape[1]}, "
            f"intermediate={intermediate}, experts={gate_up.shape[0]}, "
            f"top_k={top_k_index.shape[1]}",
            flush=True,
        )
        print("Real router expert IDs:", top_k_index.cpu().tolist(), flush=True)
        counts = torch.bincount(
            top_k_index.reshape(-1), minlength=gate_up.shape[0]
        )
        print("Real route rows per expert:", counts.cpu().tolist(), flush=True)

        for execution in ("grouped", "small-gemv"):
            actual, used_experts, used_gates, used_counts = fixed_grouped_moe(
                hidden,
                block.gate.weight,
                gate,
                up,
                down,
                top_k=block.top_k,
                forced_experts=top_k_index,
                forced_gates=top_k_weights,
                w_gate_up=gate_up,
                execution=execution,
            )
            torch.cuda.synchronize()
            assert torch.equal(used_experts, top_k_index), "expert IDs changed"
            assert torch.equal(used_gates, top_k_weights), "gate weights changed"
            # The prototype accumulates token outputs in FP32; the stock HF
            # expert block returns the input dtype (BF16 here). Match the
            # model boundary dtype before comparing/asserting.
            actual_model_dtype = actual.to(reference.dtype)
            print(f"\nExecution: {execution}", flush=True)
            print("Rows per expert:", used_counts.cpu().tolist(), flush=True)
            print(
                f"Raw Triton output dtype: {actual.dtype}; "
                f"model-boundary dtype: {actual_model_dtype.dtype}",
                flush=True,
            )
            print(
                "Max abs / RMS / relative L2 vs Transformers: "
                + " / ".join(
                    f"{value:.6e}" for value in errors(actual_model_dtype, reference)
                ),
                flush=True,
            )
            torch.testing.assert_close(
                actual_model_dtype, reference, atol=2e-2, rtol=2e-2
            )
            print("PASS: output meets the existing provisional BF16 tolerance.", flush=True)

    print("\nPASS: both Triton paths used the original model routes and weights.", flush=True)
    print("Note: this checks one real MoE layer; it does not patch full-model inference.", flush=True)


if __name__ == "__main__":
    main()
