"""Correctness check for one Mixtral-shaped MoE layer on a CUDA GPU.

This is intentionally not a benchmark. It uses synthetic BF16 weights and a
small token batch, then compares routed/packed expert execution with a simple
token-by-token PyTorch reference.

Run on the NYU A100 allocation with:
    python moe_mixtral_layer_correctness.py
"""

import math

import torch
import torch.nn.functional as F


def reference(x, router, w_gate, w_up, w_down, top_k):
    logits = x @ router.T
    top_values, top_experts = logits.topk(top_k, dim=-1)
    gates = top_values.float().softmax(dim=-1)
    out = torch.zeros(x.shape, device=x.device, dtype=torch.float32)

    for token in range(x.shape[0]):
        for slot in range(top_k):
            expert = int(top_experts[token, slot])
            h = F.silu(x[token] @ w_gate[expert].T) * (x[token] @ w_up[expert].T)
            y = h @ w_down[expert].T
            out[token] += gates[token, slot] * y.float()
    return out, top_experts, gates


def packed_expert_path(x, router, w_gate, w_up, w_down, top_k):
    logits = x @ router.T
    top_values, top_experts = logits.topk(top_k, dim=-1)
    gates = top_values.float().softmax(dim=-1)

    tokens = x.shape[0]
    experts = router.shape[0]
    out = torch.zeros((tokens, x.shape[1]), device=x.device, dtype=torch.float32)

    token_ids = torch.arange(tokens, device=x.device).repeat_interleave(top_k)
    slot_ids = torch.arange(top_k, device=x.device).repeat(tokens)
    expert_ids = top_experts.reshape(-1)
    order = expert_ids.argsort(stable=True)
    packed_tokens = token_ids[order]
    packed_slots = slot_ids[order]
    packed_experts = expert_ids[order]

    counts = torch.bincount(packed_experts, minlength=experts)
    start = 0
    for expert, count_tensor in enumerate(counts):
        count = int(count_tensor)
        end = start + count
        if count:
            rows = packed_tokens[start:end]
            slots = packed_slots[start:end]
            h = F.silu(x[rows] @ w_gate[expert].T) * (x[rows] @ w_up[expert].T)
            y = h @ w_down[expert].T
            weighted_y = y.float() * gates[rows, slots].unsqueeze(-1)
            out.index_add_(0, rows, weighted_y)
        start = end
    return out, top_experts, gates, counts


def make_weights(experts, hidden, intermediate, device, dtype):
    # Fan-in scaling keeps synthetic activations in a numerically useful range.
    w_gate = torch.randn(experts, intermediate, hidden, device=device, dtype=dtype)
    w_gate.mul_(1.0 / math.sqrt(hidden))
    w_up = torch.randn_like(w_gate)
    w_up.mul_(1.0 / math.sqrt(hidden))
    w_down = torch.randn(experts, hidden, intermediate, device=device, dtype=dtype)
    w_down.mul_(1.0 / math.sqrt(intermediate))
    return w_gate, w_up, w_down


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Run this check inside a GPU allocation; CUDA is unavailable.")

    torch.manual_seed(17)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    # Mixtral 8x7B uses these expert dimensions: 8 experts, top-2,
    # hidden size 4096, and expert intermediate size 14336.
    tokens, hidden, intermediate, experts, top_k = 16, 4096, 14336, 8, 2
    x = torch.randn(tokens, hidden, device=device, dtype=dtype)
    router = torch.randn(experts, hidden, device=device, dtype=dtype)
    router.mul_(1.0 / math.sqrt(hidden))
    w_gate, w_up, w_down = make_weights(experts, hidden, intermediate, device, dtype)

    ref, ref_experts, ref_gates = reference(
        x, router, w_gate, w_up, w_down, top_k
    )
    actual, actual_experts, actual_gates, counts = packed_expert_path(
        x, router, w_gate, w_up, w_down, top_k
    )

    assert torch.equal(actual_experts, ref_experts), "top-k expert assignments differ"
    torch.testing.assert_close(actual_gates, ref_gates, atol=0, rtol=0)
    torch.testing.assert_close(actual, ref, atol=2e-2, rtol=2e-2)
    assert int(counts.sum()) == tokens * top_k, "packing lost or duplicated assignments"

    torch.cuda.synchronize()
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Dtype: {dtype}")
    print(
        f"Layer: tokens={tokens}, hidden={hidden}, intermediate={intermediate}, "
        f"experts={experts}, top_k={top_k}"
    )
    print(f"Packed tokens per expert: {counts.tolist()}")
    print(f"Max absolute output error: {(actual - ref).abs().max().item():.3e}")
    print("PASS: Mixtral-shaped routing, packing, expert computation, and combine.")


if __name__ == "__main__":
    main()
