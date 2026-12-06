"""Tiny synthetic MoE correctness check (PyTorch only; no Triton kernel yet).

Checks top-k routing, per-expert token packing, expert MLP computation, and
weighted output combination against a straightforward token/expert reference.
Run on the NYU A100 allocation with: python moe_correctness_smoke.py
"""

import torch
import torch.nn.functional as F


def reference(x, router, w_gate, w_up, w_down, top_k):
    """Direct reference: route and compute one token/expert pair at a time."""
    logits = x @ router.T
    top_values, top_experts = logits.topk(top_k, dim=-1)
    gates = top_values.softmax(dim=-1)

    out = torch.zeros_like(x)
    for token in range(x.shape[0]):
        for slot in range(top_k):
            expert = int(top_experts[token, slot])
            h = F.silu(x[token] @ w_gate[expert].T) * (x[token] @ w_up[expert].T)
            y = h @ w_down[expert].T
            out[token] += gates[token, slot] * y
    return out, top_experts, gates


def packed_expert_path(x, router, w_gate, w_up, w_down, top_k):
    """Pack routed rows by expert, run batched expert GEMMs, then combine."""
    logits = x @ router.T
    top_values, top_experts = logits.topk(top_k, dim=-1)
    gates = top_values.softmax(dim=-1)

    tokens, hidden = x.shape
    experts = router.shape[0]
    out = torch.zeros_like(x)

    # Flatten token/top-k assignments and group them by expert.
    token_ids = torch.arange(tokens, device=x.device).repeat_interleave(top_k)
    slot_ids = torch.arange(top_k, device=x.device).repeat(tokens)
    expert_ids = top_experts.reshape(-1)
    gate_values = gates.reshape(-1)
    order = expert_ids.argsort(stable=True)
    packed_tokens = token_ids[order]
    packed_slots = slot_ids[order]
    packed_experts = expert_ids[order]

    # Each expert processes its contiguous segment of packed rows.
    counts = torch.bincount(packed_experts, minlength=experts)
    start = 0
    for expert, count_tensor in enumerate(counts):
        count = int(count_tensor)
        end = start + count
        if count:
            rows = packed_tokens[start:end]
            x_e = x[rows]
            h = F.silu(x_e @ w_gate[expert].T) * (x_e @ w_up[expert].T)
            y = h @ w_down[expert].T
            weights = gates[rows, packed_slots[start:end]].unsqueeze(-1)
            out.index_add_(0, rows, y * weights)
        start = end
    return out, top_experts, gates, counts


def main():
    torch.manual_seed(7)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32

    # Deliberately tiny dimensions: this is a correctness check, not a benchmark.
    tokens, hidden, intermediate, experts, top_k = 11, 16, 24, 4, 2
    x = torch.randn(tokens, hidden, device=device, dtype=dtype)
    router = torch.randn(experts, hidden, device=device, dtype=dtype)
    w_gate = torch.randn(experts, intermediate, hidden, device=device, dtype=dtype)
    w_up = torch.randn(experts, intermediate, hidden, device=device, dtype=dtype)
    w_down = torch.randn(experts, hidden, intermediate, device=device, dtype=dtype)

    ref, ref_experts, ref_gates = reference(
        x, router, w_gate, w_up, w_down, top_k
    )
    actual, actual_experts, actual_gates, counts = packed_expert_path(
        x, router, w_gate, w_up, w_down, top_k
    )

    # Routing/gating must match exactly; GEMM accumulation is checked with tolerance.
    assert torch.equal(actual_experts, ref_experts), "top-k expert assignments differ"
    assert torch.allclose(actual_gates, ref_gates, atol=0, rtol=0), "gate weights differ"
    torch.testing.assert_close(actual, ref, atol=2e-4, rtol=2e-4)
    assert int(counts.sum()) == tokens * top_k, "packing lost or duplicated assignments"

    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Input: tokens={tokens}, hidden={hidden}, intermediate={intermediate}")
    print(f"Routing: experts={experts}, top_k={top_k}, packed counts={counts.tolist()}")
    print(f"Max absolute output error: {(actual - ref).abs().max().item():.3e}")
    print("PASS: routing, packing, expert computation, and output combination agree.")


if __name__ == "__main__":
    main()
