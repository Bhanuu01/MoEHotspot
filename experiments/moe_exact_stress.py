"""Exactness stress test (section 119): ours vs stock Transformers experts, bitwise, many inputs.

Real Mixtral weights (all 32 layers). Ours = fixed_grouped_moe(execution="adaptive-all-fused",
threshold 128, code defaults), with both route sorts (MOE_ROUTE_SORT=pairs and =counting).
Stock = the model's own experts module with grouped_mm, and with batched_mm for <=32 rows
(stock generate() decodes with batched_mm; above that it needs one weight copy per route).
Compared bitwise on the BF16 output (NaN positions must match; other bits must be equal).

Cases:
  A. every row count 1-256 on every layer, rotating input kind and routing
  B. layers 0, 15, 31: every row count 1-256 x every input kind x every routing
  C. real calls: prefill and first decode step of real prompts, all 32 layers
Input kinds: normal at the real activation scale, uniform, heavy-tailed, huge/tiny mixed with
alternating signs (cancellation: the result depends on the order of additions), subnormals,
zeros, one +Inf element per row, one NaN element per row.
Routings (distinct top-2 per token): random, skewed, all tokens on one expert pair,
round robin over all 8 experts. Gates: softmax of random logits, plus (1, 0) and (0.5, 0.5) rows.
Rows above 128 never reach our kernels in the real system (hybrid hands them to stock), so
129-256 test the kernel beyond its range; they are reported separately.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mixtral_batch_baseline import batch_prompts, exact_prompt_ids
from moe_fixed_triton_baseline import fixed_grouped_moe

E, TOPK = 8, 2
KINDS = ["normal", "uniform", "heavy", "cancel", "subnormal", "zeros", "inf", "nan"]
ROUTINGS = ["random", "skewed", "one-pair", "round-robin"]


def make_input(kind, rows, hidden, scale, g):
    dev = "cuda"
    if kind == "normal":
        x = torch.randn(rows, hidden, generator=g, device=dev) * scale
    elif kind == "uniform":
        x = (torch.rand(rows, hidden, generator=g, device=dev) * 2 - 1) * scale * 1.7
    elif kind == "heavy":
        x = torch.randn(rows, hidden, generator=g, device=dev) / torch.rand(
            rows, hidden, generator=g, device=dev).clamp_min(1e-3) * scale * 0.05
    elif kind == "cancel":
        mag = torch.where(torch.rand(rows, hidden, generator=g, device=dev) < 0.5,
                          torch.full((rows, hidden), 3e3, device=dev), torch.full((rows, hidden), 3e-3, device=dev))
        sign = torch.where(torch.arange(hidden, device=dev) % 2 == 0, 1.0, -1.0)
        x = mag * sign * (1 + 0.01 * torch.randn(rows, hidden, generator=g, device=dev))
    elif kind == "subnormal":
        x = torch.randn(rows, hidden, generator=g, device=dev) * 1e-39
    elif kind == "zeros":
        x = torch.zeros(rows, hidden, device=dev)
    else:
        x = torch.randn(rows, hidden, generator=g, device=dev) * scale
        col = torch.randint(0, hidden, (rows,), generator=g, device=dev)
        x[torch.arange(rows, device=dev), col] = float("inf") if kind == "inf" else float("nan")
    return x.bfloat16()


def make_routes(routing, rows, g, gate_dtype):
    dev = "cuda"
    if routing == "random":
        ids = torch.stack([torch.randperm(E, generator=g, device=dev)[:TOPK] for _ in range(rows)])
    elif routing == "skewed":
        p = torch.tensor([0.4, 0.2, 0.15, 0.1, 0.08, 0.05, 0.02, 0.0], device=dev)
        first = torch.multinomial(p, rows, replacement=True, generator=g)
        p2 = p.clone().repeat(rows, 1)
        p2[torch.arange(rows, device=dev), first] = 0
        p2 = p2 + 1e-6
        second = torch.multinomial(p2, 1, generator=g).squeeze(1)
        ids = torch.stack([first, second], 1)
    elif routing == "one-pair":
        ids = torch.tensor([[3, 5]], device=dev).repeat(rows, 1)
    else:
        r = torch.arange(rows, device=dev)
        ids = torch.stack([r % E, (r + 1 + r // E) % E], 1)
        ids[:, 1] = torch.where(ids[:, 1] == ids[:, 0], (ids[:, 0] + 1) % E, ids[:, 1])
    gates = torch.randn(rows, TOPK, generator=g, device=dev).softmax(-1)
    if rows >= 3:
        gates[0] = torch.tensor([1.0, 0.0], device=dev)
        gates[1] = torch.tensor([0.5, 0.5], device=dev)
    return ids.long(), gates.to(gate_dtype)


def bitwise_equal(a, b):
    nan_a, nan_b = torch.isnan(a), torch.isnan(b)
    if not torch.equal(nan_a, nan_b):
        return False
    same = a.view(torch.int16) == b.view(torch.int16)
    return bool((same | nan_a).all())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1")
    ap.add_argument("--max-rows", type=int, default=256)
    ap.add_argument("--full-layers", default="0,15,31")
    ap.add_argument("--real-batches", default="1,2,3,8,33,64,100,128")
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0},
                                                 low_cpu_mem_usage=True, local_files_only=True).eval()
    layers = model.model.layers
    print("experts implementation (load):", getattr(model.config, "_experts_implementation", "?"), flush=True)

    from mixtral_cuda_graph_decode_benchmark import set_stock_experts

    def set_impl(name):
        active = set_stock_experts(model, name)
        print(f"stock experts implementation set to {name} (config reports {active})", flush=True)

    # real activation scale and gate dtype from one real call
    seen = {}

    def hook(mod, a, kw, out, idx=None):
        vals = list(a) + [kw[k] for k in ("hidden_states", "top_k_index", "top_k_weights") if k in kw]
        rows = vals[0].reshape(-1, vals[0].shape[-1]).shape[0]
        if rows > args.max_rows:  # never reaches our kernels; do not keep it in memory
            seen.setdefault(idx, []).append(None)
            return
        seen.setdefault(idx, []).append(tuple(v.detach().clone() for v in vals[:3]) + (out.detach().clone(),))

    handles = [layers[i].mlp.experts.register_forward_hook(
        lambda m, a, kw, o, i=i: hook(m, a, kw, o, i), with_kwargs=True) for i in range(len(layers))]
    stats = {"cases": 0, "elements": 0, "mismatches": [], "by_part": {}}

    def ours(i, x, ids, gates, sort):
        moe = layers[i].mlp
        w13 = moe.experts.gate_up_proj
        inter = w13.shape[1] // 2
        os.environ["MOE_ROUTE_SORT"] = sort
        out, _, _, _ = fixed_grouped_moe(
            x, moe.gate.weight, w13[:, :inter, :], w13[:, inter:, :], moe.experts.down_proj, top_k=TOPK,
            forced_experts=ids, forced_gates=gates, w_gate_up=w13, packing="padded-vectorized",
            execution="adaptive-all-fused", combine_mode="fp32", activation_mode="bf16-silu",
            block_m=32, block_n=128, block_k=64, num_warps=4, adaptive_threshold=128)
        return out.to(x.dtype)

    def check(part, i, x, ids, gates, stock_out, label):
        for sort in ("pairs", "counting"):
            got = ours(i, x, ids, gates, sort)
            ok = bitwise_equal(got, stock_out)
            d = stats["by_part"].setdefault(part, {"cases": 0, "elements": 0, "mismatches": 0})
            d["cases"] += 1
            d["elements"] += got.numel()
            stats["cases"] += 1
            stats["elements"] += got.numel()
            if not ok:
                d["mismatches"] += 1
                diff = (got.float() - stock_out.float()).abs().nan_to_num(0)
                m = {"part": part, "layer": i, "rows": x.shape[0], "case": label, "sort": sort,
                     "elements_differing": int((got.view(torch.int16) != stock_out.view(torch.int16)).sum()),
                     "max_abs": float(diff.max())}
                stats["mismatches"].append(m)
                print("MISMATCH", m, flush=True)

    with torch.inference_mode():
        # C first: real calls (also gives the activation scale and gate dtype)
        set_impl("grouped_mm")
        for b in (int(v) for v in args.real_batches.split(",")):
            ids_in = torch.tensor([exact_prompt_ids(tok, p, 128) for p in batch_prompts(b)], device="cuda")
            seen.clear()
            out = model(input_ids=ids_in, use_cache=True)
            nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
            model(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True)
            for i, calls in seen.items():
                for step, call in enumerate(calls):
                    if call is None:
                        continue
                    h, ids, gates, sout = call
                    h2 = h.reshape(-1, h.shape[-1])
                    check("C real calls", i, h2, ids, gates, sout.reshape(-1, sout.shape[-1]),
                          f"real b{b} {'prefill' if step == 0 else 'decode'}")
            print(f"C real batch {b} done, cases {stats['cases']}, mismatches {len(stats['mismatches'])}", flush=True)
        last = [c for c in seen[0] if c is not None][-1]
        scale = float(last[0].float().std())
        gate_dtype = last[2].dtype
        for h in handles:
            h.remove()
        print(f"activation std (layer 0, decode) {scale:.4f}, gate dtype {gate_dtype}", flush=True)
        g = torch.Generator(device="cuda").manual_seed(1234)
        full = {int(v) for v in args.full_layers.split(",")}
        for impl in ("grouped_mm", "batched_mm"):
            set_impl(impl)
            max_rows = args.max_rows if impl == "grouped_mm" else 32
            for i in range(len(layers)):
                experts = layers[i].mlp.experts
                for rows in range(1, max_rows + 1):
                    combos = ([(k, r) for k in KINDS for r in ROUTINGS] if i in full else
                              [(KINDS[(rows + i) % len(KINDS)], ROUTINGS[(rows + i) % len(ROUTINGS)])])
                    for kind, routing in combos:
                        x = make_input(kind, rows, experts.gate_up_proj.shape[2], scale, g)
                        ids, gates = make_routes(routing, rows, g, gate_dtype)
                        sout = experts(x, ids, gates)
                        part = ("B" if i in full else "A") + f" {impl}" + (" rows>128" if rows > 128 else "")
                        check(part, i, x, ids, gates, sout, f"{kind}/{routing}")
                if i % 8 == 7 or i in full:
                    print(f"{impl} layer {i} done, cases {stats['cases']}, mismatches {len(stats['mismatches'])}, "
                          f"{time.time() - t0:.0f} s", flush=True)
    stats["seconds"] = time.time() - t0
    json.dump(stats, open(args.json, "w"), indent=1)
    print(json.dumps(stats["by_part"], indent=1))
    print(f"TOTAL cases {stats['cases']}, output elements {stats['elements']}, mismatches {len(stats['mismatches'])}")
    print(f"exact for all cases: {len(stats['mismatches']) == 0}", flush=True)


if __name__ == "__main__":
    main()
