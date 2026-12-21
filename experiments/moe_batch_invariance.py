"""Batch invariance (section 120): does a row's MoE output change with the batch around it?

Real decode rows (prompt 128, batch 128, layers 0/15/31: hidden, top-2 ids, gates). For each target
row: its output alone (1 row), then inside batches of 2-128 rows at a random position with random
other real rows. Bitwise comparison with the alone output, for ours (adaptive-all-fused, hand-over
128, code defaults), stock grouped_mm, and stock batched_mm (batches <= 32: it copies the expert
weights once per route). Reports, per implementation and batch size, how many placements changed
the target row's output bits.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mixtral_batch_baseline import batch_prompts, exact_prompt_ids
from mixtral_cuda_graph_decode_benchmark import set_stock_experts
from moe_fixed_triton_baseline import fixed_grouped_moe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1")
    ap.add_argument("--layers", default="0,15,31")
    ap.add_argument("--targets", type=int, default=16)
    ap.add_argument("--placements", type=int, default=5)
    ap.add_argument("--batches", default="2,3,4,8,16,32,33,48,64,65,96,128")
    ap.add_argument("--json", required=True)
    ap.add_argument("--save-pool", default="",
                    help="section 122: save the captured rows, the layer weights, stock's output per row and "
                         "our per-layer times at --time-batches to this file for the vLLM run, then exit")
    ap.add_argument("--time-batches", default="1,4,16,64,128")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0},
                                                 low_cpu_mem_usage=True, local_files_only=True).eval()
    layers = [int(v) for v in args.layers.split(",")]
    pool = {}

    def hook(m, a, kw, out, i):
        vals = list(a) + [kw[k] for k in ("hidden_states", "top_k_index", "top_k_weights") if k in kw]
        h = vals[0].reshape(-1, vals[0].shape[-1])
        if h.shape[0] <= 128:  # decode call only
            pool[i] = (h.clone(), vals[1].clone(), vals[2].clone())

    hs = [model.model.layers[i].mlp.experts.register_forward_hook(
        lambda m, a, kw, o, i=i: hook(m, a, kw, o, i), with_kwargs=True) for i in layers]
    g = torch.Generator().manual_seed(7)
    res = {}
    with torch.inference_mode():
        set_stock_experts(model, "grouped_mm")
        ids_in = torch.tensor([exact_prompt_ids(tok, p, 128) for p in batch_prompts(128)], device="cuda")
        out = model(input_ids=ids_in, use_cache=True)
        model(input_ids=out.logits[:, -1, :].argmax(-1, keepdim=True), past_key_values=out.past_key_values,
              use_cache=True)
        for h in hs:
            h.remove()
        del out
        if args.save_pool:
            from moe_layer_vllm_bench import graph_time_us
            save = {"layers": layers, "pool": {}, "weights": {}, "stock_out": {}, "ours_us": {},
                    "time_batches": [int(v) for v in args.time_batches.split(",")]}
            for i in layers:
                moe = model.model.layers[i].mlp
                ex = moe.experts
                w13 = ex.gate_up_proj
                inter = w13.shape[1] // 2
                H, I, G = pool[i]
                save["pool"][i] = (H.cpu(), I.cpu(), G.cpu())
                save["weights"][i] = {"gate_up_proj": w13.detach().cpu(), "down_proj": ex.down_proj.detach().cpu()}
                set_stock_experts(model, "grouped_mm")
                save["stock_out"][i] = ex(H, I, G).cpu()  # stock is batch-invariant here (section 120)
                for b in save["time_batches"]:
                    x, ids, gates = H[:b].contiguous(), I[:b].contiguous(), G[:b].contiguous()
                    save["ours_us"][(b, i)] = graph_time_us(lambda: fixed_grouped_moe(
                        x, moe.gate.weight, w13[:, :inter, :], w13[:, inter:, :], ex.down_proj, top_k=2,
                        forced_experts=ids, forced_gates=gates, w_gate_up=w13, packing="padded-vectorized",
                        execution="adaptive-all-fused", combine_mode="fp32", activation_mode="bf16-silu",
                        block_m=32, block_n=128, block_k=64, num_warps=4, adaptive_threshold=128)[0])
                    print(f"ours layer {i} batch {b}: {save['ours_us'][(b, i)]:.1f} us", flush=True)
            torch.save(save, args.save_pool)
            print("Saved", args.save_pool)
            return
        for i in layers:
            moe = model.model.layers[i].mlp
            ex = moe.experts
            w13 = ex.gate_up_proj
            inter = w13.shape[1] // 2
            H, I, G = pool[i]

            def ours(x, ids, gates):
                o, _, _, _ = fixed_grouped_moe(
                    x, moe.gate.weight, w13[:, :inter, :], w13[:, inter:, :], ex.down_proj, top_k=2,
                    forced_experts=ids, forced_gates=gates, w_gate_up=w13, packing="padded-vectorized",
                    execution="adaptive-all-fused", combine_mode="fp32", activation_mode="bf16-silu",
                    block_m=32, block_n=128, block_k=64, num_warps=4, adaptive_threshold=128)
                return o.to(x.dtype)

            def stock(impl):
                def f(x, ids, gates):
                    set_stock_experts(model, impl)
                    return ex(x, ids, gates)
                return f

            impls = {"ours": ours, "stock grouped_mm": stock("grouped_mm"), "stock batched_mm": stock("batched_mm")}
            targets = torch.randperm(H.shape[0], generator=g)[:args.targets].tolist()
            for name, fn in impls.items():
                for b in (int(v) for v in args.batches.split(",")):
                    if name == "stock batched_mm" and b > 32:
                        continue
                    d = res.setdefault(name, {}).setdefault(str(b), {"tested": 0, "changed": 0, "max_abs": 0.0, "layers": {}})
                    for t in targets:
                        alone = fn(H[t:t + 1], I[t:t + 1], G[t:t + 1])
                        for _ in range(args.placements):
                            others = torch.randperm(H.shape[0], generator=g)
                            others = others[others != t][:b - 1]
                            pos = int(torch.randint(0, b, (1,), generator=g))
                            idx = torch.cat([others[:pos], torch.tensor([t]), others[pos:]]).cuda()
                            got = fn(H[idx], I[idx], G[idx])[pos:pos + 1]
                            same = torch.equal(got.view(torch.int16), alone.view(torch.int16))
                            d["max_abs"] = max(d["max_abs"], float((got.float() - alone.float()).abs().max()))
                            d["tested"] += 1
                            d["changed"] += int(not same)
                            d["layers"][str(i)] = d["layers"].get(str(i), 0) + int(not same)
                print(f"layer {i} {name} done", flush=True)
    print("| implementation | batch | placements tested | target row output changed | max abs change |")
    print("|---|---|---|---|---|")
    for name, per in res.items():
        for b, d in per.items():
            print(f"| {name} | {b} | {d['tested']} | {d['changed']} | {d['max_abs']:.3e} |")
    json.dump(res, open(args.json, "w"), indent=1)
    print("Saved", args.json)


if __name__ == "__main__":
    main()
