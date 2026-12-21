"""Exactness stress test of the moehotspot plug-in on any Transformers MoE model (bitwise).

The Mixtral test (moe_exact_stress.py, section 119) calls the kernels through the older
fixed_grouped_moe entry point and assumes 8 experts, top-2. This one calls exactly what
``moehotspot.patch(model)`` installs, ``moehotspot.experts.experts_forward``, on every expert
layer of the model, for any number of experts and experts per token (Qwen3-MoE: 128, top-8).

Stock = Transformers' grouped_mm, and batched_mm for at most 32 rows (generate() decodes with
batched_mm). Compared bitwise on the BF16 output (NaN positions must match).

Parts:
  C. real calls: prefill and the first decode step of real prompts, all layers
  A. every row count 1..--max-rows on every layer, rotating input kind and routing
  B. --full-layers: every row count x every input kind x every routing
  D. --full-layers: each row of a call against the same row alone, ours and, for comparison, stock's. On GPUs where
     stock's own bits depend on the number of rows (A100, L40S) this is the property that can hold, not A-C.
Calls of more than 256 routes or 128 rows are counted separately ("stock range"). On an H200, H100 or B200 they go to
stock inside experts_forward and are trivially equal. Where stock depends on the rows (A100, L40S) the script makes our
kernels take every size, as patch_invariant does, so there they run our kernels in pieces. (patch() alone hands over
above 160 rows on an A100 and 64 on an L40S; this script does not use those limits.)

Run on a CUDA GPU:
  python moehotspot_stress.py --model /path/to/Qwen3-30B-A3B-Instruct-2507 --json stress.json
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import json
import os
import time

import torch

KINDS = ["normal", "uniform", "heavy", "cancel", "subnormal", "zeros", "inf", "nan"]
ROUTINGS = ["random", "skewed", "one-set", "round-robin"]


def make_input(kind, rows, hidden, scale, g, device="cuda"):
    if kind == "normal":
        x = torch.randn(rows, hidden, generator=g, device=device) * scale
    elif kind == "uniform":
        x = (torch.rand(rows, hidden, generator=g, device=device) * 2 - 1) * scale * 1.7
    elif kind == "heavy":
        x = torch.randn(rows, hidden, generator=g, device=device) / torch.rand(
            rows, hidden, generator=g, device=device).clamp_min(1e-3) * scale * 0.05
    elif kind == "cancel":  # huge and tiny values with alternating signs: order of additions matters
        mag = torch.where(torch.rand(rows, hidden, generator=g, device=device) < 0.5,
                          torch.full((rows, hidden), 3e3, device=device),
                          torch.full((rows, hidden), 3e-3, device=device))
        sign = torch.where(torch.arange(hidden, device=device) % 2 == 0, 1.0, -1.0)
        x = mag * sign * (1 + 0.01 * torch.randn(rows, hidden, generator=g, device=device))
    elif kind == "subnormal":
        x = torch.randn(rows, hidden, generator=g, device=device) * 1e-39
    elif kind == "zeros":
        x = torch.zeros(rows, hidden, device=device)
    elif kind in ("inf", "nan"):
        x = torch.randn(rows, hidden, generator=g, device=device) * scale
        col = torch.randint(0, hidden, (rows,), generator=g, device=device)
        x[torch.arange(rows, device=device), col] = float("inf") if kind == "inf" else float("nan")
    else:
        raise ValueError(f"unknown input kind {kind!r}")
    return x.bfloat16()


def make_routes(routing, rows, experts, top_k, g, gate_dtype, device="cuda"):
    """Distinct experts per token, and gates that sum to one per token."""
    if routing == "random":
        ids = torch.rand(rows, experts, generator=g, device=device).argsort(1)[:, :top_k]
    elif routing == "skewed":  # a few experts take most routes
        p = 1.0 / torch.arange(1, experts + 1, device=device, dtype=torch.float32) ** 1.5
        ids = torch.multinomial(p.expand(rows, experts), top_k, replacement=False, generator=g)
    elif routing == "one-set":  # every token on the same experts
        ids = torch.randperm(experts, generator=g, device=device)[:top_k].expand(rows, top_k)
    elif routing == "round-robin":
        r = torch.arange(rows, device=device).unsqueeze(1)
        ids = (r * top_k + torch.arange(top_k, device=device)) % experts
    else:
        raise ValueError(f"unknown routing {routing!r}")
    gates = torch.randn(rows, top_k, generator=g, device=device).softmax(-1)
    if rows >= 3:
        gates[0] = 0
        gates[0, 0] = 1  # one expert only
        gates[1] = 1 / top_k  # all equal
    return ids.long().contiguous(), gates.to(gate_dtype)


def bitwise_equal(a, b):
    nan_a, nan_b = torch.isnan(a), torch.isnan(b)
    if not torch.equal(nan_a, nan_b):
        return False
    return bool(((a.view(torch.int16) == b.view(torch.int16)) | nan_a).all())


def kernels_take(rows, top_k):
    from moehotspot import kernels
    from moehotspot.experts import MAX_ROWS
    return rows <= MAX_ROWS and rows * top_k <= kernels.MAX_FUSED_ROUTES


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

    from mixtral_batch_baseline import make_prompts
    from moehotspot.experts import EVERY_SIZE, experts_forward, expert_modules, stock_depends_on_rows, unsupported_reason

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-rows", type=int, default=64)
    ap.add_argument("--full-layers", default="first,middle,last")
    ap.add_argument("--real-batches", default="1,2,3,8,16,32,64")
    ap.add_argument("--real-text", default="", help="GSM8K test.jsonl for the real calls")
    ap.add_argument("--parts", default="ABCD", help="D alone for a GPU on which stock is no reference")
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0},
                                                 low_cpu_mem_usage=True, local_files_only=True).eval()
    layers = expert_modules(model)
    if stock_depends_on_rows(model.device):  # as patch_invariant has them there: part D tests every size
        for module in layers:
            setattr(module, EVERY_SIZE, True)
    reasons = {unsupported_reason(m) for m in layers} - {None}
    if reasons:
        raise SystemExit(f"model not supported: {reasons}")
    n = len(layers)
    full = {"first": 0, "middle": n // 2, "last": n - 1}
    full_layers = {full[v] if v in full else int(v) for v in args.full_layers.split(",") if v}
    experts = layers[0].num_experts
    print(f"{type(model).__name__}: {n} expert layers, {experts} experts, hidden "
          f"{layers[0].gate_up_proj.shape[2]}, intermediate {layers[0].gate_up_proj.shape[1] // 2}", flush=True)

    stats = {"model": args.model, "cases": 0, "elements": 0, "mismatches": [], "by_part": {}}

    def check(part, layer, x, ids, gates, stock_out, label):
        for sort in ("pairs", "counting"):
            os.environ["MOE_ROUTE_SORT"] = sort
            got = experts_forward(layers[layer], x, ids, gates)
            ok = bitwise_equal(got, stock_out)
            name = part + ("" if kernels_take(x.shape[0], ids.shape[1]) else " (stock range)")
            d = stats["by_part"].setdefault(name, {"cases": 0, "elements": 0, "mismatches": 0})
            d["cases"] += 1
            d["elements"] += got.numel()
            stats["cases"] += 1
            stats["elements"] += got.numel()
            if not ok:
                d["mismatches"] += 1
                diff = (got.float() - stock_out.float()).abs().nan_to_num(0)
                m = {"part": part, "layer": layer, "rows": x.shape[0], "case": label, "sort": sort,
                     "elements_differing": int((got.view(torch.int16) != stock_out.view(torch.int16)).sum()),
                     "max_abs": float(diff.max())}
                stats["mismatches"].append(m)
                print("MISMATCH", m, flush=True)

    seen = {}

    def hook(module, a, kw, out, idx):
        vals = list(a) + [kw[k] for k in ("hidden_states", "top_k_index", "top_k_weights") if k in kw]
        h = vals[0].reshape(-1, vals[0].shape[-1])
        if h.shape[0] > 128:  # prefill calls above 128 rows never reach the kernels
            return
        seen.setdefault(idx, []).append((h.clone(), vals[1].clone(), vals[2].clone(),
                                         out.reshape(-1, out.shape[-1]).clone()))

    with torch.inference_mode():
        model.set_experts_implementation("grouped_mm")
        handles = [m.register_forward_hook(lambda m, a, kw, o, i=i: hook(m, a, kw, o, i), with_kwargs=True)
                   for i, m in enumerate(layers)]
        top_k = scale = gate_dtype = None
        for b in (int(v) for v in args.real_batches.split(",")):
            ids_in = torch.tensor(make_prompts(tok, b, 128, args.real_text), device="cuda")
            seen.clear()
            out = model(input_ids=ids_in, use_cache=True)
            nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
            model(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True)
            for i, calls in seen.items():
                for h, ids, gates, sout in calls:
                    kind = "decode" if h.shape[0] == b else "prefill"
                    if "C" in args.parts:
                        check("C real calls", i, h, ids, gates, sout, f"real b{b} {kind}")
                    top_k, gate_dtype = ids.shape[1], gates.dtype
                    if i == 0 and kind == "decode":
                        scale = float(h.float().std())
            print(f"C real batch {b} done, cases {stats['cases']}, mismatches {len(stats['mismatches'])}", flush=True)
        for handle in handles:
            handle.remove()
        print(f"top-k {top_k}, gate dtype {gate_dtype}, activation std (layer 0, decode) {scale:.4f}", flush=True)
        stats.update(top_k=top_k, gate_dtype=str(gate_dtype), experts=experts, layers=n)

        g = torch.Generator(device="cuda").manual_seed(1234)
        if "D" in args.parts:
            stock = ALL_EXPERTS_FUNCTIONS["grouped_mm"]
            alone = {"ours": [0, 0], "stock": [0, 0]}  # rows compared, rows that differ
            for i in sorted(full_layers):
                for kind in KINDS:
                    for number, rows in enumerate((2, 9, 17, 32, 33, 100, 300)):
                        x = make_input(kind, rows, layers[i].gate_up_proj.shape[2], scale, g)
                        ids, gates = make_routes(ROUTINGS[number % len(ROUTINGS)], rows, experts, top_k, g, gate_dtype)
                        for name, run in (("ours", experts_forward), ("stock", stock)):
                            together = run(layers[i], x, ids, gates)
                            single = torch.cat([run(layers[i], x[r:r + 1], ids[r:r + 1], gates[r:r + 1]) for r in range(rows)])
                            same = (together.view(torch.int16) == single.view(torch.int16)) | (together.isnan() & single.isnan())
                            alone[name][0] += rows
                            alone[name][1] += int((~same.all(-1)).sum())
                print(f"D layer {i} done, {time.time() - t0:.0f} s", flush=True)
            stats["alone"] = alone
            print("D rows that differ from the same row alone: " + ", ".join(f"{k} {v[1]} of {v[0]}" for k, v in alone.items()), flush=True)
            if alone["ours"][1]:
                stats["mismatches"].append({"part": "D", "rows": alone["ours"][1]})
        for impl in ("grouped_mm", "batched_mm") if "A" in args.parts or "B" in args.parts else ():
            stock = ALL_EXPERTS_FUNCTIONS[impl]
            max_rows = args.max_rows if impl == "grouped_mm" else min(32, args.max_rows)
            for i, module in enumerate(layers):
                hidden = module.gate_up_proj.shape[2]
                for rows in range(1, max_rows + 1):
                    combos = ([(k, r) for k in KINDS for r in ROUTINGS] if i in full_layers else
                              [(KINDS[(rows + i) % len(KINDS)], ROUTINGS[(rows + i) % len(ROUTINGS)])])
                    for kind, routing in combos:
                        x = make_input(kind, rows, hidden, scale, g)
                        ids, gates = make_routes(routing, rows, experts, top_k, g, gate_dtype)
                        part = ("B" if i in full_layers else "A") + f" {impl}"
                        check(part, i, x, ids, gates, stock(module, x, ids, gates), f"{kind}/{routing}")
                if i % 8 == 7 or i in full_layers:
                    print(f"{impl} layer {i} done, cases {stats['cases']}, mismatches "
                          f"{len(stats['mismatches'])}, {time.time() - t0:.0f} s", flush=True)
    stats["seconds"] = time.time() - t0
    json.dump(stats, open(args.json, "w"), indent=1)
    print(json.dumps(stats["by_part"], indent=1))
    taken = sum(d["cases"] for k, d in stats["by_part"].items() if "stock range" not in k)
    print(f"TOTAL cases {stats['cases']} ({taken} in the kernels' range), output elements "
          f"{stats['elements']}, mismatches {len(stats['mismatches'])}")
    print(f"exact for all cases: {len(stats['mismatches']) == 0}", flush=True)


if __name__ == "__main__":
    main()
