"""Batch invariance and stock equality of vLLM's fused MoE kernel (section 122).

Run in the vLLM venv on the file saved by `moe_batch_invariance.py --save-pool`:
    python moe_batch_invariance_vllm.py --load pool.pt --json out.json
Run it twice: once as is (vLLM default), once with VLLM_BATCH_INVARIANT=1 in the environment
(vLLM's batch-invariant mode; it must be set before vllm is imported). The script records whether
the installed vLLM has that mode and whether it is on.

Same test as section 120: for 16 random target rows per layer (layers 0/15/31, real decode rows of
prompt 128 x batch 128), the output alone vs the output inside batches of 2-128 random other real
rows at a random position, 5 placements per batch size, same seed (7) and procedure. Also: each
alone output vs stock Transformers' output for that row (bitwise, max abs, relative L2), and the
CUDA-graph time per call at the saved batch sizes next to ours (saved by the capture run).
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import json
import os

import torch

from moe_layer_vllm_bench import graph_time_us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--targets", type=int, default=16)
    ap.add_argument("--placements", type=int, default=5)
    ap.add_argument("--batches", default="2,3,4,8,16,32,33,48,64,65,96,128")
    args = ap.parse_args()
    import vllm
    from vllm.model_executor.layers.fused_moe import fused_experts
    try:
        import vllm.envs as envs
        has_mode = hasattr(envs, "VLLM_BATCH_INVARIANT")
        mode_on = bool(getattr(envs, "VLLM_BATCH_INVARIANT", False))
    except Exception:
        has_mode, mode_on = False, False
    mode = "batch-invariant" if mode_on else "default"
    print(f"vllm {vllm.__version__}; VLLM_BATCH_INVARIANT available: {has_mode}; on: {mode_on}; "
          f"env value: {os.environ.get('VLLM_BATCH_INVARIANT')!r}", flush=True)
    if os.environ.get("VLLM_BATCH_INVARIANT") == "1" and not mode_on:
        print("WARNING: VLLM_BATCH_INVARIANT=1 was set but this vLLM does not report the mode as on", flush=True)
    data = torch.load(args.load, weights_only=False)
    g = torch.Generator().manual_seed(7)
    res = {"mode": mode, "vllm": vllm.__version__, "mode_available": has_mode, "mode_on": mode_on,
           "invariance": {}, "vs_stock": {}, "time_us": {}}
    with torch.inference_mode():
        for i in data["layers"]:
            H, I, G = (t.cuda() for t in data["pool"][i])
            I = I.to(torch.int32)
            G = G.float()
            w13 = data["weights"][i]["gate_up_proj"].cuda()
            w2 = data["weights"][i]["down_proj"].cuda()
            stock = data["stock_out"][i].cuda()
            fn = lambda x, ids, gates: fused_experts(x, w13, w2, gates, ids)
            # equality with stock, each row alone
            outs = torch.cat([fn(H[t:t + 1], I[t:t + 1], G[t:t + 1]) for t in range(H.shape[0])])
            diff = (outs.float() - stock.float())
            res["vs_stock"][str(i)] = {
                "rows": H.shape[0],
                "rows_bit_identical": int((outs.view(torch.int16) == stock.view(torch.int16)).all(-1).sum()),
                "max_abs": float(diff.abs().max()),
                "rel_l2": float(diff.norm() / stock.float().norm())}
            targets = torch.randperm(H.shape[0], generator=g)[:args.targets].tolist()
            for b in (int(v) for v in args.batches.split(",")):
                d = res["invariance"].setdefault(str(b), {"tested": 0, "changed": 0, "max_abs": 0.0})
                for t in targets:
                    alone = fn(H[t:t + 1], I[t:t + 1], G[t:t + 1])
                    for _ in range(args.placements):
                        others = torch.randperm(H.shape[0], generator=g)
                        others = others[others != t][:b - 1]
                        pos = int(torch.randint(0, b, (1,), generator=g))
                        idx = torch.cat([others[:pos], torch.tensor([t]), others[pos:]]).cuda()
                        got = fn(H[idx], I[idx], G[idx])[pos:pos + 1]
                        d["max_abs"] = max(d["max_abs"], float((got.float() - alone.float()).abs().max()))
                        d["tested"] += 1
                        d["changed"] += int(not torch.equal(got.view(torch.int16), alone.view(torch.int16)))
            for b in data["time_batches"]:
                x, ids, gates = H[:b].contiguous(), I[:b].contiguous(), G[:b].contiguous()
                res["time_us"][f"{b},{i}"] = {"vllm": graph_time_us(lambda: fn(x, ids, gates)),
                                              "ours": data["ours_us"][(b, i)]}
            print(f"layer {i} done", flush=True)
    print(f"\n### vLLM fused_experts, mode: {mode}\n")
    print("| batch | placements | row output changed | largest change |\n|---|---|---|---|")
    for b, d in res["invariance"].items():
        print(f"| {b} | {d['tested']} | {d['changed']} | {d['max_abs']:.3e} |")
    print("\n| layer | rows | bit-identical to stock | max abs | rel L2 |\n|---|---|---|---|---|")
    for i, d in res["vs_stock"].items():
        print(f"| {i} | {d['rows']} | {d['rows_bit_identical']} | {d['max_abs']:.3e} | {d['rel_l2']:.2e} |")
    print("\n| batch, layer | vLLM us | ours us |\n|---|---|---|")
    for k, d in res["time_us"].items():
        print(f"| {k} | {d['vllm']:.1f} | {d['ours']:.1f} |")
    json.dump(res, open(args.json, "w"), indent=1)
    print("Saved", args.json)


if __name__ == "__main__":
    main()
