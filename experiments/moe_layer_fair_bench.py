"""One expert layer of a real model: our kernels against the other fast kernels, each one tuned.

Three commands, because vLLM lives in its own environment:

  capture       run the model on GSM8K text and save the expert calls of one decode step, for a few
                layers and batch sizes, with those layers' weights and stock's output
  transformers  time grouped_mm (stock), SonicMoE and moehotspot on the saved calls, each called the
                way Transformers calls it
  vllm          time vLLM's Triton kernel and FlashInfer's CuteDSL kernel, vLLM's default for BF16 on
                an H200, on the same calls. CuteDSL runs in three ways:
                  vllm-cutedsl-untuned  outside any tuning context (what sections 130 and 132 timed)
                  vllm-cutedsl-engine   the settings the vLLM engine's own warm-up stored
                  vllm-cutedsl-tuned    tuned here for exactly these row counts, timed inside a CUDA
                                        graph like the measurement itself

Every time is the GPU time of a captured CUDA graph, the median over fresh captures, with the
implementations interleaved. Being tuned is checked, not assumed: the CuteDSL runs count FlashInfer's
own cache hits and misses (a miss in the tuned run is fatal), and for SonicMoE every candidate's result is read
back from its tuner.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import contextlib
import importlib
import json
import math
import os
import statistics
import sys

import torch


def graph_time_us(fn, min_ms=20.0, trials=5):
    """Microseconds per replay of `fn`'s CUDA graph: median over trials of at least min_ms each."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()

    def replay(count):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(count):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / count

    count = max(20, math.ceil(min_ms / replay(20)))
    return 1e3 * statistics.median(replay(count) for _ in range(trials))


def interleaved(runs, captures, context=lambda name: contextlib.nullcontext()):
    """{name: [us per capture]}, a fresh graph each time, the order rotated between rounds."""
    times = {name: [] for name in runs}
    names = list(runs)
    for round_ in range(captures):
        for name in names[round_ % len(names):] + names[:round_ % len(names)]:
            with context(name):
                times[name].append(graph_time_us(runs[name]))
    return times


def difference(output, stock):
    """(all bits equal, relative L2 error) of an output against stock's."""
    same = output.dtype == stock.dtype and torch.equal(
        output.contiguous().view(torch.int16), stock.contiguous().view(torch.int16))
    a, b = output.double(), stock.double()
    return same, float((a - b).norm() / b.norm())


# ---- capture ------------------------------------------------------------------------------------

def layers_to_use(text, count):
    """Layer numbers: given ones, or the first, the middle and the last."""
    layers = [int(v) for v in text.split(",")] if text else [0, (count - 1) // 2, count - 1]
    if len(set(layers)) != len(layers) or min(layers) < 0 or max(layers) >= count:
        raise ValueError(f"layers {layers} do not fit a model with {count} layers")
    return layers


def capture_calls(model, batches, layers):
    """Expert calls of the first decode step after each prompt batch: {(batch, layer): tensors}."""
    seen, calls = {}, {}

    def hook(index):
        def save(module, args, kwargs, output):
            names = ("hidden_states", "top_k_index", "top_k_weights")
            hidden, ids, gates = list(args) + [kwargs[n] for n in names[len(args):]]
            seen[index] = {"hidden": hidden.reshape(-1, hidden.shape[-1]).clone(), "ids": ids.clone(),
                           "gates": gates.clone()}
        return save

    handles = [model.model.layers[i].mlp.experts.register_forward_hook(hook(i), with_kwargs=True)
               for i in layers]
    try:
        with torch.inference_mode():
            for ids in batches:
                out = model(input_ids=ids, use_cache=True)
                token = out.logits[:, -1].argmax(-1, keepdim=True)
                seen.clear()
                model(input_ids=token, past_key_values=out.past_key_values, use_cache=True)
                for index in layers:
                    call = seen[index]
                    if call["hidden"].shape[0] != ids.shape[0]:
                        raise RuntimeError("a decode step must have one row per sequence")
                    calls[ids.shape[0], index] = {k: v.cpu() for k, v in call.items()}
    finally:
        for handle in handles:
            handle.remove()
    return calls


def capture(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from mixtral_batch_baseline import make_prompts
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True,
        local_files_only=True, experts_implementation="grouped_mm").eval()
    layers = layers_to_use(args.layers, model.config.num_hidden_layers)
    batches = [torch.tensor(make_prompts(tokenizer, int(b), args.prompt_length, args.real_text), device="cuda")
               for b in args.batch_sizes.split(",")]
    calls = capture_calls(model, batches, layers)
    experts = {i: model.model.layers[i].mlp.experts for i in layers}
    kind = type(experts[layers[0]])  # by name: vLLM's environment has another Transformers version
    torch.save({"model": args.model, "class": (kind.__module__, kind.__name__),
                "calls": calls, "weights": {i: {"gate_up_proj": e.gate_up_proj.detach().cpu(),
                                                "down_proj": e.down_proj.detach().cpu()}
                                            for i, e in experts.items()}}, args.calls)
    print(f"saved {len(calls)} calls of layers {layers} to {args.calls}", flush=True)


# ---- Transformers: stock, SonicMoE, ours --------------------------------------------------------

def build_experts(data, config, index, device="cuda"):
    """The model's own expert module of one layer, with its real weights."""
    module, name = data["class"]
    with torch.device("meta"):
        experts = getattr(importlib.import_module(module), name)(config)
    for name, value in data["weights"][index].items():
        setattr(experts, name, torch.nn.Parameter(value.to(device), requires_grad=False))
    return experts.eval()


def sonicmoe_tuning():
    """What SonicMoE's autotuner measured in this process: one entry per kernel and call shape."""
    entries = []
    for name, module in list(sys.modules.items()):
        if name.startswith("_sonic_moe") and name.endswith(".quack.gemm_interface"):
            for tuner in (v for v in vars(module).values() if type(v).__name__ == "Autotuner"):
                for key, best in tuner.cache.items():
                    entries.append({"kernel": tuner.fn.__name__, "key": list(key), "best": str(best)})
    return entries


def sonicmoe_records(folder):
    """The candidates' times that the tuner stored: [{kernel, key, candidates, failed, best, ...}]."""
    records = []
    for root, _, files in os.walk(folder):
        for file in files:
            if not file.endswith(".autotune.json"):
                continue
            with open(os.path.join(root, file)) as handle:
                stored = json.load(handle)
            times = {config: timing[0] for config, timing in stored["configs_timings"]}
            good = {config: t for config, t in times.items() if math.isfinite(t)}
            records.append({"kernel": file[:-len(".autotune.json")], "key": stored["key"],
                            "candidates": len(times), "failed": len(times) - len(good),
                            "best": min(good, key=good.get) if good else None,
                            "best_ms": min(good.values()) if good else None,
                            "slowest_ms": max(good.values()) if good else None})
    return records


def untuned(records, allowed=0.25):
    """Records whose tuning cannot be trusted: more than `allowed` of the candidates failed."""
    return [r for r in records if r["best"] is None or r["failed"] > allowed * r["candidates"]]


def time_transformers(args):
    import transformers
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

    import moehotspot
    moehotspot.register()
    data = torch.load(args.calls, weights_only=True)
    config = transformers.AutoConfig.from_pretrained(data["model"], local_files_only=True)
    names = args.implementations.split(",")
    rows, current, experts = [], None, None
    print(f"torch {torch.__version__}, transformers {transformers.__version__}, "
          f"{torch.cuda.get_device_name(0)}", flush=True)
    with torch.inference_mode():
        for (batch, index), call in sorted(data["calls"].items(), key=lambda item: item[0][::-1]):
            if index != current:
                experts, current = None, index
                torch.cuda.empty_cache()
                experts = build_experts(data, config, index)
            hidden, ids, gates = (call[k].cuda() for k in ("hidden", "ids", "gates"))
            runs = {name: (lambda f=ALL_EXPERTS_FUNCTIONS[name]: f(experts, hidden, ids, gates))
                    for name in names}
            # The first call of a shape is where SonicMoE tunes, so no tuning falls into a capture.
            outputs = {name: run() for name, run in runs.items()}
            stock = ALL_EXPERTS_FUNCTIONS["grouped_mm"](experts, hidden, ids, gates)
            times = interleaved(runs, args.captures)
            rows += record(batch, index, ids, times, outputs, stock)
            call["stock"] = stock.cpu()
    if args.save_stock:
        torch.save({key: call["stock"] for key, call in data["calls"].items()}, args.save_stock)
    result = {"model": data["model"], "environment": "transformers", "rows": rows,
              "sonicmoe_best": sonicmoe_tuning()}
    folder = os.environ.get("QUACK_CACHE_DIR")
    if "sonicmoe" in names:
        if not folder:
            raise SystemExit("set QUACK_CACHE_DIR to a fresh folder (tools/sonicmoe_env.sh)")
        result["sonicmoe_records"] = records = sonicmoe_records(folder)
        bad = untuned(records)
        print(f"SonicMoE: {len(records)} tunings, {sum(r['failed'] for r in records)} of "
              f"{sum(r['candidates'] for r in records)} candidates failed, {len(bad)} not usable", flush=True)
        if not records or bad:
            save(args.output, result)
            raise SystemExit(f"SonicMoE is not tuned: {bad[:3]}")
    save(args.output, result)


def record(batch, index, ids, times, outputs, stock):
    rows = []
    for name, values in times.items():
        same, error = difference(outputs[name], stock)
        rows.append({"batch": batch, "layer": index, "routes": ids.numel(),
                     "experts_hit": int(ids.unique().numel()), "implementation": name,
                     "us": statistics.median(values), "captures_us": values, "equal_to_stock": same,
                     "relative_error": error})
        print(f"b{batch} layer {index} {name}: {rows[-1]['us']:.1f} us "
              f"({min(values):.1f}-{max(values):.1f}), equal to stock {same}, error {error:.1e}", flush=True)
    return rows


def save(path, result):
    with open(path, "w") as handle:
        json.dump(result, handle, indent=1)
    print(f"Saved {path}", flush=True)


# ---- vLLM ---------------------------------------------------------------------------------------

def check_report(name, report):
    """Every lookup of the run must have found a tuned setting."""
    if report.misses or report.skipped or not report.hits:
        raise SystemExit(f"{name} is not tuned: {report.hits} hits, {report.misses} misses, "
                         f"{report.skipped} skipped; {report.records[:2]}")


def time_vllm(args):
    import vllm
    from flashinfer import autotune_v2
    from flashinfer.autotune_cache import MeasurementPolicy, ReplayCoverage
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import fused_experts
    from vllm.v1.worker.workspace import init_workspace_manager

    from moe_layer_vllm_bench import make_cutedsl_kernel
    print(f"vllm {vllm.__version__}, torch {torch.__version__}, {torch.cuda.get_device_name(0)}", flush=True)
    data = torch.load(args.calls, weights_only=True)
    stock = torch.load(args.stock, weights_only=True)
    init_workspace_manager(torch.device(0))
    batches = sorted({batch for batch, _ in data["calls"]})
    # Tuned for exactly the row counts timed below. Both blocks must name the same identity.
    exact = dict(cache_root=args.tune_folder, cache_scope="context", tuning_buckets=tuple(batches),
                 round_up=True, measurement_policy=MeasurementPolicy(execution_mode="cuda_graph"))
    reports = {"vllm-cutedsl-engine": ReplayCoverage(max_records=4096),
               "vllm-cutedsl-tuned": ReplayCoverage(max_records=4096)}

    def context(name):
        if name == "vllm-cutedsl-engine":  # the store and the bucket rule the engine serves with
            return autotune_v2(mode="replay", cache_scope="context", replay_report=reports[name])
        if name == "vllm-cutedsl-tuned":
            return autotune_v2(mode="replay", strict_replay=True, replay_report=reports[name], **exact)
        return contextlib.nullcontext()

    rows, current, kernel = [], None, None
    with torch.inference_mode(), set_current_vllm_config(
            VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))):
        for (batch, index), call in sorted(data["calls"].items(), key=lambda item: item[0][::-1]):
            hidden, gates = call["hidden"].cuda(), call["gates"].cuda().float()
            ids = call["ids"].cuda().to(torch.int32)
            if index != current:
                kernel, current = None, index
                torch.cuda.empty_cache()
                w13, w2 = (data["weights"][index][k].cuda() for k in ("gate_up_proj", "down_proj"))
                kernel = make_cutedsl_kernel(w13, w2, ids.shape[1], max(batches))
            with autotune_v2(mode="tune", **exact):  # measures only shapes it has no result for
                kernel(hidden, gates, ids)

            def cutedsl():
                return kernel(hidden, gates, ids)

            runs = {"vllm-triton": lambda: fused_experts(hidden, w13, w2, gates, ids),
                    "vllm-cutedsl-untuned": cutedsl, "vllm-cutedsl-engine": cutedsl,
                    "vllm-cutedsl-tuned": cutedsl}
            outputs = {}
            for name, run in runs.items():
                with context(name):
                    outputs[name] = run().clone()
            times = interleaved(runs, args.captures, context)
            rows += record(batch, index, ids, times, outputs, stock[batch, index].cuda())
    check_report("vllm-cutedsl-tuned", reports["vllm-cutedsl-tuned"])
    lookups = {}
    for name, report in reports.items():
        chosen = {str(r["input_shapes"][0]): [r["status"], r["selected_tactic"]] for r in report.records}
        lookups[name] = {"hits": report.hits, "misses": report.misses, "chosen": chosen}
        print(f"{name}: {report.hits} lookups found a tuned setting, {report.misses} did not", flush=True)
    save(args.output, {"model": data["model"], "environment": "vllm", "rows": rows, "lookups": lookups})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("capture", "transformers", "vllm"))
    parser.add_argument("--calls", required=True, help="file of saved calls")
    parser.add_argument("--model", default="")
    parser.add_argument("--batch-sizes", default="1,2,4,8,16,32,48,64,96,128")
    parser.add_argument("--layers", default="", help="default: first, middle and last")
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--real-text", default="logs/gsm8k_test.jsonl")
    parser.add_argument("--implementations", default="grouped_mm,sonicmoe,moehotspot")
    parser.add_argument("--captures", type=int, default=3)
    parser.add_argument("--save-stock", default="", help="transformers: save stock's outputs here")
    parser.add_argument("--stock", default="", help="vllm: stock's outputs saved by `transformers`")
    parser.add_argument("--tune-folder", default="", help="vllm: folder for the settings tuned here")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    {"capture": capture, "transformers": time_transformers, "vllm": time_vllm}[args.command](args)


if __name__ == "__main__":
    main()
