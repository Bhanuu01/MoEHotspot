"""Where does one Mixtral decode step spend its GPU time? (stock+graph vs ours+graph)

For each implementation and batch size:
  1. Eager attribution: forward hooks wrap every module of interest in a profiler range
     (attention, norms, MoE experts, the rest of the MoE block = router/top-k/combine,
     lm_head). 5 eager decode steps are profiled; each GPU kernel is assigned to the
     innermost range that launched it (via the CUDA runtime/driver launch correlation in
     the Chrome trace). This gives a kernel name -> category table.
  2. CUDA-graph timing: the decode step is captured as in the benchmarks and 10 replays
     are profiled. Kernel times come from the graph replays; each kernel name gets the
     category it had in eager mode (names used by several categories are split in
     proportion to their eager time). The graph step time is measured separately with
     CUDA events over 50 replays; the difference between it and the sum of kernel times
     is idle time between kernels inside the graph.
  3. Achieved bandwidth of the MoE expert kernels: bytes = expert weights actually used
     (active experts per layer measured from the routing of the profiled eager steps;
     small-tc reads one expert per route) / graph kernel time, against 4.8 TB/s.

Outputs a CSV (category times), a per-kernel CSV and a stacked-bar figure.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse
import csv
import json
import os
import statistics
import tempfile
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import AutoModelForCausalLM, AutoTokenizer

from mixtral_batch_baseline import batch_prompts, exact_prompt_ids
from mixtral_cuda_graph_decode_benchmark import GreedyStaticRunner, make_hybrid_forward
from mixtral_triton_generation_benchmark import patch_all_experts, restore_experts

CATEGORIES = ("moe experts", "moe router/other", "attention", "norms", "lm_head", "other")
HBM_PEAK_GBS = 4800.0
SMALL_TC_MAX_ROWS = 2


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",
                        default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1")
    parser.add_argument("--batch-sizes", default="1,4,16,64")
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--threshold", type=int, default=32)
    parser.add_argument("--hybrid-max-rows", type=int, default=128)
    parser.add_argument("--output-prefix", default="step_profile")
    return parser.parse_args()


class Ranges:
    """Forward hooks that open a profiler range per module of interest."""

    def __init__(self, model):
        self.handles = []
        self.stack = []
        self.active_experts = []
        self.routes = []
        labels = [(model.model.norm, "norms"), (model.lm_head, "lm_head")]
        for layer in model.model.layers:
            labels += [(layer.self_attn, "attention"), (layer.input_layernorm, "norms"),
                       (layer.post_attention_layernorm, "norms"),
                       (layer.mlp, "moe router/other"), (layer.mlp.experts, "moe experts")]
        for module, label in labels:
            self.handles.append(module.register_forward_pre_hook(self._enter(label)))
            self.handles.append(module.register_forward_hook(self._exit))
        for layer in model.model.layers:
            self.handles.append(layer.mlp.experts.register_forward_pre_hook(self._route, with_kwargs=True))

    def _enter(self, label):
        def hook(module, args):
            ctx = record_function(f"cat::{label}")
            ctx.__enter__()
            self.stack.append(ctx)
        return hook

    def _exit(self, module, args, output):
        self.stack.pop().__exit__(None, None, None)

    def _route(self, module, args, kwargs):
        ids = args[1] if len(args) > 1 else kwargs["top_k_index"]
        self.active_experts.append(int(torch.unique(ids).numel()))
        self.routes.append(int(ids.numel()))

    def remove(self):
        for handle in self.handles:
            handle.remove()


def trace_events(prof):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as handle:
        path = handle.name
    prof.export_chrome_trace(path)
    events = json.load(open(path)).get("traceEvents", [])
    os.unlink(path)
    return events


def attribute_eager(events):
    """kernel name -> {category: total us} from range enclosure of each launch."""
    ranges = defaultdict(list)  # tid -> [(start, end, label)]
    launches = {}               # correlation -> (tid, ts)
    for ev in events:
        cat = ev.get("cat", "")
        if cat == "user_annotation" and ev.get("name", "").startswith("cat::"):
            ranges[ev["tid"]].append((ev["ts"], ev["ts"] + ev.get("dur", 0), ev["name"][5:]))
        elif cat in ("cuda_runtime", "cuda_driver") and "correlation" in ev.get("args", {}):
            launches[ev["args"]["correlation"]] = (ev["tid"], ev["ts"])
    table = defaultdict(lambda: defaultdict(float))
    for ev in events:
        if ev.get("cat") != "kernel":
            continue
        corr = ev.get("args", {}).get("correlation")
        label = "other"
        if corr in launches:
            tid, ts = launches[corr]
            inner = None
            for start, end, name in ranges.get(tid, []):
                if start <= ts <= end and (inner is None or end - start < inner[1] - inner[0]):
                    inner = (start, end, name)
            if inner:
                label = inner[2]
        table[ev["name"]][label] += ev.get("dur", 0.0)
    return table


def graph_kernels(events, replays):
    per_name = defaultdict(float)
    for ev in events:
        if ev.get("cat") == "kernel":
            per_name[ev["name"]] += ev.get("dur", 0.0) / replays
    return per_name


def classify(graph_per_name, eager_table):
    out = defaultdict(float)
    unknown = 0.0
    for name, us in graph_per_name.items():
        shares = eager_table.get(name)
        if not shares:
            out["other"] += us
            unknown += us
            continue
        total = sum(shares.values())
        for label, value in shares.items():
            out[label] += us * value / total
    return out, unknown


def main():
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True,
        local_files_only=True)
    model.eval()
    layers = len(model.model.layers)
    cfg = model.config
    expert_bytes = 3 * cfg.hidden_size * cfg.intermediate_size * 2
    print(f"GPU {torch.cuda.get_device_name(0)}; torch {torch.__version__}; "
          f"{layers} layers; expert weights {expert_bytes / 1e6:.1f} MB", flush=True)

    rows, kernel_rows = [], []
    with torch.inference_mode():
        for batch in [int(v) for v in args.batch_sizes.split(",")]:
            ids = torch.tensor([exact_prompt_ids(tokenizer, p, args.prompt_length)
                                for p in batch_prompts(batch)], dtype=torch.long, device="cuda:0")
            for impl in ("stock+graph", "ours+graph"):
                originals = None
                if impl == "ours+graph":
                    originals = patch_all_experts(
                        model, execution="adaptive-mix-fused", combine_mode="fp32",
                        packing="padded-vectorized", block_m=32, block_n=128, block_k=64,
                        num_warps=4, adaptive_threshold=args.threshold, validate_routes=False)
                    for experts, stock_forward in originals:
                        experts.forward = make_hybrid_forward(
                            stock_forward, experts.forward, args.hybrid_max_rows)
                try:
                    # room for 3+5 eager steps and, after capture, 3 + 5 + 50 + 10 graph replays
                    runner = GreedyStaticRunner(model, ids, 100, tokenizer.eos_token_id)
                    # 1. eager attribution
                    hooks = Ranges(model)
                    runner.reset()
                    runner.prefill()
                    for _ in range(3):
                        runner.decode_step()
                    hooks.active_experts.clear()
                    hooks.routes.clear()
                    torch.cuda.synchronize()
                    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                        for _ in range(5):
                            runner.decode_step()
                        torch.cuda.synchronize()
                    eager = attribute_eager(trace_events(prof))
                    active = statistics.mean(hooks.active_experts)
                    routes = statistics.mean(hooks.routes)
                    hooks.remove()
                    eager_cat = defaultdict(float)
                    for name, shares in eager.items():
                        for label, us in shares.items():
                            eager_cat[label] += us / 5
                    # 2. graph timing
                    runner.capture()
                    for _ in range(5):
                        runner.graph.replay()
                    torch.cuda.synchronize()
                    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
                    start.record()
                    for _ in range(50):
                        runner.graph.replay()
                    end.record()
                    torch.cuda.synchronize()
                    step_us = start.elapsed_time(end) * 1000.0 / 50
                    with profile(activities=[ProfilerActivity.CUDA]) as prof:
                        for _ in range(10):
                            runner.graph.replay()
                        torch.cuda.synchronize()
                    per_name = graph_kernels(trace_events(prof), 10)
                    graph_cat, unknown = classify(per_name, eager)
                    runner.release()
                finally:
                    if originals is not None:
                        restore_experts(originals)
                    torch.cuda.empty_cache()

                kernel_sum = sum(per_name.values())
                moe_us = graph_cat["moe experts"]
                use_routes = impl == "ours+graph" and batch <= SMALL_TC_MAX_ROWS
                bytes_step = layers * expert_bytes * (routes if use_routes else active)
                bw = bytes_step / (moe_us * 1e-6) / 1e9 if moe_us else float("nan")
                print(f"\n=== {impl}, batch {batch}: graph step {step_us:.1f} us; kernel sum "
                      f"{kernel_sum:.1f} us; gaps {step_us - kernel_sum:.1f} us; kernels not seen "
                      f"in eager {unknown:.1f} us; active experts/layer {active:.2f}, "
                      f"routes/layer {routes:.1f}", flush=True)
                print("| category | graph us/step | share of step | eager kernel us/step |")
                print("|---|---|---|---|")
                for label in CATEGORIES:
                    print(f"| {label} | {graph_cat[label]:.1f} | {100 * graph_cat[label] / step_us:.1f}% | "
                          f"{eager_cat[label]:.1f} |")
                    rows.append({"impl": impl, "batch": batch, "category": label,
                                 "graph_us": f"{graph_cat[label]:.2f}",
                                 "eager_us": f"{eager_cat[label]:.2f}",
                                 "step_us": f"{step_us:.2f}"})
                rows.append({"impl": impl, "batch": batch, "category": "gaps",
                             "graph_us": f"{step_us - kernel_sum:.2f}", "eager_us": "",
                             "step_us": f"{step_us:.2f}"})
                print(f"| gaps (idle inside graph) | {step_us - kernel_sum:.1f} | "
                      f"{100 * (step_us - kernel_sum) / step_us:.1f}% | |")
                print(f"MoE experts: {moe_us:.1f} us/step for {bytes_step / 1e9:.2f} GB of expert "
                      f"weights -> {bw:.0f} GB/s = {100 * bw / HBM_PEAK_GBS:.0f}% of 4.8 TB/s", flush=True)
                print("MoE expert kernels (graph, us/step, all layers):")
                for name, us in sorted(per_name.items(), key=lambda kv: -kv[1]):
                    shares = eager.get(name, {})
                    if shares.get("moe experts", 0) > 0.5 * sum(shares.values() or [0]):
                        print(f"  {us:9.1f}  {name[:110]}")
                for name, us in per_name.items():
                    shares = eager.get(name, {})
                    kernel_rows.append({"impl": impl, "batch": batch, "kernel": name,
                                        "graph_us": f"{us:.2f}",
                                        "categories": ";".join(f"{k}:{v / 5:.1f}" for k, v in shares.items())})
                rows.append({"impl": impl, "batch": batch, "category": "moe bandwidth GB/s",
                             "graph_us": f"{bw:.1f}", "eager_us": f"{bytes_step / 1e9:.3f} GB",
                             "step_us": f"{step_us:.2f}"})

    with open(f"{args.output_prefix}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(f"{args.output_prefix}_kernels.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(kernel_rows[0]))
        writer.writeheader()
        writer.writerows(kernel_rows)
    print(f"Saved {args.output_prefix}.csv and {args.output_prefix}_kernels.csv")


if __name__ == "__main__":
    main()
