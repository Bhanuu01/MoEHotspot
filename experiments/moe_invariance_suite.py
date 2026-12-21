"""Batch-invariance suite for the MoE expert layer (extends section 120 to a research-level test).

Claim tested: a row's output bits depend only on that row (hidden state, expert ids, gates), not on
the batch size, its position, the other rows, earlier memory contents, concurrent GPU work, the run
or the process; and they equal unmodified Transformers' output for that row alone.

Every check compares ALL rows of a batch with the stock output of the same row computed alone, bit
for bit (signed zeros count as different; a NaN must be a NaN in the same place). One row in one
batch is one placement. Rows are real: hidden states, ids and gates of the GSM8K prompts of section
127 (prefill rows and one decode step per prompt), duplicates removed, on all 32 layers.

Implementations:
  deployed  ours up to 128 rows, stock grouped_mm above (the hand-over of the hybrid)
  stock     Transformers' grouped_mm for every size
  control   a deliberately batch-dependent layer (splits the K sum in two above 64 rows, the usual
            cause of batch variance). The suite is only valid if this one FAILS the size checks.

Parts (per layer):
  size       every row count 1-160 and 192, 256, 512, 1024; random rows in random order
  position   one batch in several random orders (batch 2, 3, 16, 64, 65, 128, 129)
  partition  a fixed set of 256 rows cut at random points into consecutive calls
  hostile    real rows next to rows of NaN, Inf, huge or zero values, or all on one expert pair
  repeat     the same call repeated, with poisoned free memory and concurrent GPU work
  slots      the two routed experts listed in the other order (the top-2 sum must not care)

The digest of all stock-alone and ours-alone outputs is written to the JSON; --compare checks that
separate processes produced the same digests.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import hashlib
import json
import os
import time

import torch

PARTS = ("size", "position", "partition", "hostile", "repeat", "slots")
SIZES = list(range(1, 161)) + [192, 256, 512, 1024]
EDGE_BATCHES = (2, 3, 16, 64, 65, 128, 129)


def rows_differ(got, want):
    """Per row: does any output bit differ? NaN positions must match; NaN payloads are ignored."""
    nan_got, nan_want = torch.isnan(got), torch.isnan(want)
    bits = torch.int16 if got.element_size() == 2 else torch.int32
    different = (got.contiguous().view(bits) != want.contiguous().view(bits)) & ~(nan_got & nan_want)
    return (different | (nan_got != nan_want)).any(-1)


def digest(tensor):
    return hashlib.sha256(tensor.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def poison_free_memory(device, byte, gib):
    """Fill cached blocks with a byte pattern and free them, so stale reads become visible."""
    if device.type != "cuda":
        return
    blocks = [torch.full((int(size),), byte, dtype=torch.uint8, device=device)
              for size in (2**20, 2**22, 2**24, 2**26, gib * 2**30)]
    del blocks


class SideLoad:
    """Bandwidth-bound work on another CUDA stream, so the timing of our programs changes."""

    def __init__(self, device):
        self.on = device.type == "cuda"
        if self.on:
            self.stream = torch.cuda.Stream(device)
            self.a = torch.ones(2**28, dtype=torch.float32, device=device)
            self.b = torch.zeros_like(self.a)

    def kick(self, times=4):
        if self.on:
            with torch.cuda.stream(self.stream):
                for _ in range(times):
                    self.b.copy_(self.a)


class Suite:
    """Runs the parts on one layer. ``fn(x, ids, gates)`` returns the layer output per row."""

    def __init__(self, pool, reference, generator, repeats=50, orders=8, partitions=8):
        self.x, self.ids, self.gates = pool
        self.reference = reference
        self.g = generator
        self.repeats, self.orders, self.partitions = repeats, orders, partitions
        self.device = self.x.device
        self.side = None

    def pick(self, count):
        order = torch.randperm(self.x.shape[0], generator=self.g)[:count]
        return order.to(self.device)

    def call(self, fn, index):
        return fn(self.x[index], self.ids[index], self.gates[index])

    def size(self, fn, add):
        for rows in SIZES:
            if rows <= self.x.shape[0]:
                index = self.pick(rows)
                add(rows, rows_differ(self.call(fn, index), self.reference[index]))

    def position(self, fn, add):
        for rows in EDGE_BATCHES:
            base = self.pick(rows)
            for _ in range(self.orders):
                index = base[torch.randperm(rows, generator=self.g).to(self.device)]
                add(rows, rows_differ(self.call(fn, index), self.reference[index]))

    def partition(self, fn, add):
        index = self.pick(256)
        total = len(index)
        for _ in range(self.partitions):
            cuts = torch.randperm(total - 1, generator=self.g)[:int(torch.randint(1, 12, (1,), generator=self.g))] + 1
            edges = [0] + sorted(cuts.tolist()) + [total]
            out = torch.cat([self.call(fn, index[a:b]) for a, b in zip(edges, edges[1:])])
            add(total, rows_differ(out, self.reference[index]))

    def hostile(self, fn, add):
        for rows in EDGE_BATCHES:
            for kind in ("nan", "inf", "huge", "zero", "one-pair"):
                index = self.pick(rows)
                keep = torch.zeros(rows, dtype=torch.bool)
                keep[torch.randperm(rows, generator=self.g)[:max(1, rows // 2)]] = True
                keep = keep.to(self.device)
                x, ids, gates = self.x[index].clone(), self.ids[index].clone(), self.gates[index].clone()
                if kind == "one-pair":  # every neighbour joins the experts of one real row
                    ids[~keep] = ids[keep][0]
                else:
                    x[~keep] = {"nan": float("nan"), "inf": float("inf"), "huge": 1e30, "zero": 0.0}[kind]
                got = fn(x, ids, gates)
                add(rows, rows_differ(got[keep], self.reference[index][keep]), kind)

    def repeat(self, fn, add):
        if self.side is None:
            self.side = SideLoad(self.device)
        for rows in EDGE_BATCHES:
            index = self.pick(rows)
            for i in range(self.repeats):
                if i % 10 == 0:
                    poison_free_memory(self.device, (0x7F, 0xFF, 0x00)[(i // 10) % 3], 1)
                if i % 2:
                    self.side.kick()
                add(rows, rows_differ(self.call(fn, index), self.reference[index]))

    def slots(self, fn, add):
        for rows in EDGE_BATCHES:
            index = self.pick(rows)
            got = fn(self.x[index], self.ids[index].flip(-1), self.gates[index].flip(-1))
            add(rows, rows_differ(got, self.reference[index]))

    def run(self, fn, parts=PARTS):
        results = {}
        for part in parts:
            entry = results[part] = {"calls": 0, "placements": 0, "changed": 0, "failures": []}

            def add(rows, differs, note=""):
                changed = int(differs.sum())
                entry["calls"] += 1
                entry["placements"] += len(differs)
                entry["changed"] += changed
                if changed:
                    entry["smallest_failing_batch"] = min(rows, entry.get("smallest_failing_batch", rows))
                if changed and len(entry["failures"]) < 20:
                    entry["failures"].append({"rows": rows, "changed": changed, "note": note})

            getattr(self, part)(fn, add)
        return results


def split_k_control(gate_up, down, act):
    """Same maths as the layer, but above 64 rows the K sum is split in two and then added."""
    def mm(x, weight, split):
        if not split:
            return x @ weight.T
        half = weight.shape[1] // 2
        return ((x[:, :half].float() @ weight[:, :half].float().T)
                + (x[:, half:].float() @ weight[:, half:].float().T)).to(x.dtype)

    def fn(x, ids, gates):
        split = x.shape[0] > 64
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for expert in range(gate_up.shape[0]):
            row, slot = torch.where(ids == expert)
            if len(row):
                g, u = mm(x[row], gate_up[expert], split).chunk(2, -1)
                y = mm(act(g) * u, down[expert], split)
                out.index_add_(0, row, y.float() * gates[row, slot, None].float())
        return out.to(x.dtype)
    return fn


def capture_pool(model, prompt_ids, layers, rows, seed):
    """Real rows per layer: every prefill row and one decode row of each prompt, no duplicates."""
    store = {i: [] for i in layers}

    def hook(i):
        def record(module, args, kwargs, output):
            values = list(args) + [kwargs[k] for k in ("hidden_states", "top_k_index", "top_k_weights")
                                   if k in kwargs]
            store[i].append(tuple(v.detach().reshape(-1, v.shape[-1]).cpu() for v in values[:3]))
        return record

    handles = [model.model.layers[i].mlp.experts.register_forward_hook(hook(i), with_kwargs=True) for i in layers]
    device = next(model.parameters()).device
    for prompt in prompt_ids:  # one prompt at a time: no padding rows
        out = model(input_ids=torch.tensor([prompt], device=device), use_cache=True)
        model(input_ids=out.logits[:, -1:].argmax(-1), past_key_values=out.past_key_values, use_cache=True)
    for handle in handles:
        handle.remove()
    pools = {}
    for i in layers:
        decode = [torch.cat(v) for v in zip(*store[i][1::2])]
        prefill = [torch.cat(v) for v in zip(*store[i][0::2])]
        order = torch.randperm(prefill[0].shape[0], generator=torch.Generator().manual_seed(seed + i))
        x, ids, gates = (torch.cat([d, p[order]]) for d, p in zip(decode, prefill))
        seen, keep = set(), []
        for n in range(x.shape[0]):
            key = x[n].view(torch.uint8).numpy().tobytes()
            if key not in seen:
                seen.add(key)
                keep.append(n)
            if len(keep) == rows:
                break
        pools[i] = tuple(v[keep].to(device) for v in (x, ids, gates))
    return pools


def merge(total, part_results):
    for part, r in part_results.items():
        t = total.setdefault(part, {"calls": 0, "placements": 0, "changed": 0, "failures": []})
        for key in ("calls", "placements", "changed"):
            t[key] += r[key]
        t["failures"] = (t["failures"] + r["failures"])[:20]
        if "smallest_failing_batch" in r:
            t["smallest_failing_batch"] = min(r["smallest_failing_batch"], t.get("smallest_failing_batch", 1 << 30))


def verdict(totals, alone_changed):
    """Pass only if the real implementations never change a bit and the control is caught."""
    clean = all(r["changed"] == 0 and r["placements"] > 0
                for name in ("deployed", "stock") for r in totals[name].values())
    caught = totals["control"]["size"].get("smallest_failing_batch", 0) > 64  # fails, and only once it splits
    return {"no_bit_changed": clean and alone_changed == 0, "control_caught": caught,
            "pass": clean and alone_changed == 0 and caught}


def compare(paths):
    runs = [json.load(open(p)) for p in paths]
    same = all(r["digests"] == runs[0]["digests"] and r["pool_digests"] == runs[0]["pool_digests"] for r in runs)
    print(f"{len(runs)} processes, {len(runs[0]['digests'])} layers: alone outputs identical = {same}")
    return same and len(runs) > 1 and all(r["verdict"]["pass"] for r in runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1")
    ap.add_argument("--prompts", default="logs/gsm8k_prompts.pt")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--pool", type=int, default=2048, help="real rows per layer")
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0, help="draws of batches; the row pool does not depend on it")
    ap.add_argument("--json", default="")
    ap.add_argument("--compare", nargs="+", default=[], help="only compare the JSON files of earlier runs")
    args = ap.parse_args()
    if args.compare:
        raise SystemExit(0 if compare(args.compare) else 1)
    if not args.json:
        ap.error("--json is required")

    import transformers
    import triton
    from transformers import AutoModelForCausalLM
    from mixtral_cuda_graph_decode_benchmark import set_stock_experts
    from moe_fixed_triton_baseline import fixed_grouped_moe
    started = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0},
                                                 low_cpu_mem_usage=True, local_files_only=True).eval()
    set_stock_experts(model, "grouped_mm")
    layers = list(range(len(model.model.layers))) if args.layers == "all" else [int(v) for v in args.layers.split(",")]
    prompts = torch.load(args.prompts, weights_only=True)["prompt_ids"]
    from torch.nn.attention import SDPBackend, sdpa_kernel
    out = {"args": vars(args), "env": {"torch": torch.__version__, "transformers": transformers.__version__,
                                       "triton": triton.__version__, "gpu": torch.cuda.get_device_name(0)},
           "digests": {}, "pool_digests": {}, "totals": {}, "by_layer": {}, "alone_vs_stock_changed": 0,
           "pool_rows": {}}
    with torch.inference_mode():
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):  # repeatable rows (section 127)
            pools = capture_pool(model, prompts, layers, args.pool, seed=7)
        for i in layers:
            moe = model.model.layers[i].mlp
            experts = moe.experts
            w13 = experts.gate_up_proj
            inter = w13.shape[1] // 2

            def ours(x, ids, gates):
                y, _, _, _ = fixed_grouped_moe(
                    x, moe.gate.weight, w13[:, :inter, :], w13[:, inter:, :], experts.down_proj, top_k=2,
                    forced_experts=ids, forced_gates=gates, w_gate_up=w13, packing="padded-vectorized",
                    execution="adaptive-all-fused", combine_mode="fp32", activation_mode="bf16-silu",
                    block_m=32, block_n=128, block_k=64, num_warps=4, adaptive_threshold=128)
                return y.to(x.dtype)

            def stock(x, ids, gates):
                return experts(x, ids, gates)

            def deployed(x, ids, gates):
                return ours(x, ids, gates) if x.shape[0] <= 128 else stock(x, ids, gates)

            x, ids, gates = pools[i]
            alone = {name: torch.cat([fn(x[n:n + 1], ids[n:n + 1], gates[n:n + 1]) for n in range(x.shape[0])])
                     for name, fn in (("stock", stock), ("ours", ours))}
            changed = int(rows_differ(alone["ours"], alone["stock"]).sum())
            out["alone_vs_stock_changed"] += changed
            out["pool_rows"][i] = x.shape[0]
            out["digests"][i] = {name: digest(v) for name, v in alone.items()}
            out["pool_digests"][i] = [digest(v) for v in pools[i]]
            control = split_k_control(w13, experts.down_proj, torch.nn.functional.silu)
            out["by_layer"][i] = {}
            for name, fn in (("deployed", deployed), ("stock", stock), ("control", control)):
                g = torch.Generator().manual_seed(1000 * args.seed + i)  # same draws for each one
                suite = Suite(pools[i], alone["stock"], g, repeats=args.repeats)
                r = suite.run(fn, ("size",) if name == "control" else PARTS)
                merge(out["totals"].setdefault(name, {}), r)
                out["by_layer"][i][name] = r
                del suite
            print(f"layer {i}: pool {x.shape[0]}, alone vs stock {changed} changed; " + "; ".join(
                f"{name} {sum(p['changed'] for p in r.values())}/{sum(p['placements'] for p in r.values())}"
                for name, r in out["by_layer"][i].items()) + f"; {time.time() - started:.0f} s", flush=True)
    out["verdict"] = verdict(out["totals"], out["alone_vs_stock_changed"])
    out["seconds"] = time.time() - started
    with open(args.json, "w") as handle:
        json.dump(out, handle, indent=1)
    print("\n| implementation | part | calls | placements | changed |\n|---|---|---|---|---|")
    for name, parts in out["totals"].items():
        for part, r in parts.items():
            print(f"| {name} | {part} | {r['calls']:,} | {r['placements']:,} | {r['changed']:,} |")
    print(out["verdict"], flush=True)
    raise SystemExit(0 if out["verdict"]["pass"] else 1)


if __name__ == "__main__":
    main()
