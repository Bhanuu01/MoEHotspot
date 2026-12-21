"""Per-path MoE layer timing on Mixtral shapes, for the cost model and the prefill sweep.

--mode decode: for each token count, time one full MoE layer (route, experts,
  combine) in a CUDA graph for every execution path: stock Transformers experts
  (grouped_mm), small-tc, grouped-small, grouped-small-fused, grouped (large-M
  tiles). Writes one CSV row per (tokens, path). Used to fit and validate the
  cost model in moe_cost_model.py.
--mode prefill: for large row counts, sweep the grouped Triton kernel's tiles
  (BLOCK_M, BLOCK_N, BLOCK_K, warps) against stock grouped_mm. Each config's
  output is compared bitwise with the default grouped config.

Inputs are random BF16 with random distinct top-2 routes and softmax gates.

Run on a CUDA GPU:  python moe_path_timing.py --mode decode --output-csv paths.csv
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse
import csv
import itertools
import os

import torch
from transformers import AutoConfig
from transformers.models.mixtral.modeling_mixtral import MixtralExperts

from moe_fixed_triton_baseline import fixed_grouped_moe
from moe_layer_capture_bench import graph_time_us

DECODE_PATHS = ("stock", "small-tc", "grouped-small", "grouped-small-fused", "grouped")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("decode", "prefill"), default="decode")
    parser.add_argument("--tokens", default="")
    parser.add_argument("--model",
                        default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1")
    parser.add_argument("--output-csv", default="path_timing.csv")
    parser.add_argument("--save-calls", default="",
                        help="decode mode: save inputs, weights and timings in the per-layer "
                             "capture format so moe_layer_vllm_bench.py can time vLLM on them")
    args = parser.parse_args()
    torch.manual_seed(0)
    device = "cuda"
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    config._experts_implementation = "grouped_mm"
    experts = MixtralExperts(config).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        experts.gate_up_proj.normal_(0, 0.02)
        experts.down_proj.normal_(0, 0.02)
    w_gate_up, w_down = experts.gate_up_proj.data, experts.down_proj.data
    n_experts, two_inter, hidden = w_gate_up.shape
    inter = two_inter // 2
    router = torch.randn(n_experts, hidden, device=device).bfloat16()
    top_k = 2
    print(f"GPU {torch.cuda.get_device_name(0)}; experts impl "
          f"{getattr(experts, 'experts_implementation', config._experts_implementation)}", flush=True)

    def inputs(tokens):
        x = torch.randn(tokens, hidden, device=device).bfloat16()
        ids = torch.stack([torch.randperm(n_experts, device=device)[:top_k] for _ in range(tokens)])
        gates = torch.randn(tokens, top_k, device=device).softmax(-1)  # FP32, as Mixtral's router gives them; BF16 gates take the per-route path, which these checks do not test
        return x, ids, gates

    def ours(x, ids, gates, execution, tiles=(32, 128, 64, 4)):
        bm, bn, bk, warps = tiles
        out, _, _, _ = fixed_grouped_moe(
            x, router, w_gate_up[:, :inter], w_gate_up[:, inter:], w_down, top_k=top_k,
            forced_experts=ids, forced_gates=gates, w_gate_up=w_gate_up,
            packing="padded-vectorized", execution=execution, combine_mode="fp32",
            activation_mode="bf16-silu", block_m=bm, block_n=bn, block_k=bk, num_warps=warps,
        )
        return out

    rows = []
    with torch.inference_mode():
        if args.mode == "decode":
            counts = [int(t) for t in (args.tokens or
                                       "1,2,3,4,6,8,12,16,24,32,48,64,96,128").split(",")]
            print("tokens | " + " | ".join(f"{p} us" for p in DECODE_PATHS)
                  + " | our paths bitwise equal", flush=True)
            saved = {"layers": [0], "weights": {0: {
                "gate_up_proj": w_gate_up.cpu(), "down_proj": w_down.cpu(), "router": router.cpu()}},
                "calls": {}}
            all_exact = True
            for tokens in counts:
                x, ids, gates = inputs(tokens)
                times = {}
                outs = {}
                for path in DECODE_PATHS:
                    if path == "grouped-small-fused" and tokens * top_k > 256:
                        continue
                    if path == "small-tc" and tokens > 128:
                        continue
                    if path != "stock":
                        outs[path] = ours(x, ids, gates, path)
                    fn = ((lambda: experts(x, ids, gates)) if path == "stock"
                          else (lambda p=path: ours(x, ids, gates, p)))
                    times[path] = graph_time_us(fn, iters=100, trials=5)
                    rows.append({"mode": "decode", "tokens": tokens, "path": path,
                                 "us": f"{times[path]:.2f}"})
                ref = outs["grouped-small"]
                exact = all(torch.equal(o, ref) for o in outs.values())
                all_exact &= exact
                for row in rows:
                    if row["mode"] == "decode" and row["tokens"] == tokens and row["path"] != "stock":
                        row["exact"] = exact
                print(f"{tokens} | " + " | ".join(f"{times.get(p, float('nan')):.1f}"
                                                  for p in DECODE_PATHS) + f" | {exact}", flush=True)
                if args.save_calls:
                    best = min((p for p in times if p != "stock"), key=times.get)
                    saved["calls"][(tokens, 0)] = {
                        "hidden": x.cpu(), "ids": ids.cpu(), "gates": gates.cpu(),
                        "stock_out": experts(x, ids, gates).cpu(),
                        "stock_us": times["stock"], "ours_us": times[best],
                        "fused_us": times.get("grouped-small-fused", float("nan")),
                        "best_path": best,
                    }
            print(f"all our paths bitwise equal at every token count: {all_exact}", flush=True)
            if args.save_calls:
                torch.save(saved, args.save_calls)
                print(f"Saved calls to {args.save_calls}", flush=True)
        else:
            counts = [int(t) for t in (args.tokens or "1024,4096,16384").split(",")]
            grid = list(itertools.product((32, 64, 128), (64, 128, 256), (32, 64), (4, 8)))
            for tokens in counts:
                x, ids, gates = inputs(tokens)
                stock_us = graph_time_us(lambda: experts(x, ids, gates), iters=20, trials=3)
                ref = ours(x, ids, gates, "grouped")
                default_us = graph_time_us(lambda: ours(x, ids, gates, "grouped"), iters=20, trials=3)
                rows.append({"mode": "prefill", "tokens": tokens, "path": "stock",
                             "us": f"{stock_us:.2f}"})
                best = None
                for tiles in grid:
                    try:
                        out = ours(x, ids, gates, "grouped", tiles)
                        exact = bool(torch.equal(out, ref))
                        us = graph_time_us(lambda t=tiles: ours(x, ids, gates, "grouped", t),
                                           iters=20, trials=3)
                    except Exception as error:
                        rows.append({"mode": "prefill", "tokens": tokens, "path": "grouped",
                                     "config": "x".join(map(str, tiles)),
                                     "status": type(error).__name__})
                        continue
                    rows.append({"mode": "prefill", "tokens": tokens, "path": "grouped",
                                 "config": "x".join(map(str, tiles)), "us": f"{us:.2f}",
                                 "exact": exact, "status": "ok"})
                    if exact and (best is None or us < best[1]):
                        best = (tiles, us)
                print(f"rows {tokens}: stock grouped_mm {stock_us:.1f} us; Triton grouped default "
                      f"(32,128,64,4) {default_us:.1f} us ({stock_us / default_us:.2f}x of stock); "
                      f"best exact tiles {best[0]} {best[1]:.1f} us ({stock_us / best[1]:.2f}x of stock)",
                      flush=True)
    fields = ["mode", "tokens", "path", "config", "us", "exact", "status"]
    with open(args.output_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
