"""CUDA-graph decode benchmark for stock and Triton expert execution (Mixtral; any model with ``moehotspot``).

Every implementation runs the same greedy loop over a static KV cache:

1. Prefill runs eagerly and produces the first output token (TTFT).
2. Each later token comes from one decode forward. With ``+graph`` the decode
   forward is captured once into a CUDA graph and replayed, so the host issues
   one launch per token instead of thousands of kernel launches.

Implementations (comma-separated in ``--implementations``; add ``+graph`` to
capture decode):

* ``stock-default``    whatever experts implementation the checkpoint loads
                       with (printed at start); this matches the "stock" of
                       the earlier log.
* ``stock-eager``      Transformers' per-expert loop (the "stock" used in the
                       earlier log). It synchronizes with the host, so it cannot
                       be captured.
* ``stock-grouped_mm`` Transformers' grouped_mm experts implementation, a
                       stronger and graph-safe stock baseline on H200.
* ``stock-batched_mm`` Transformers' batched_mm experts implementation.
* ``stock-switched``   as ``model.generate()`` runs stock: grouped_mm for the prompt, batched_mm for
                       decoding. With ``+graph`` only. The stock that can be recorded on GPUs older
                       than Hopper, where grouped_mm copies from the CPU.
* ``moehotspot``       ``moehotspot.patch(model)``: the package as a user gets it, for any
                       supported model (Qwen3-MoE too). No @execution settings.
* ``triton``           MoEHotspot Triton experts with the selected execution,
                       packing, tile, and threshold settings.
Triton and hybrid entries may override the execution mode and adaptive
threshold, e.g. ``hybrid@adaptive-gs/16+graph``.

* ``hybrid``           stock experts (the checkpoint default) for expert calls
                       with more than ``--hybrid-max-rows`` token rows, which is
                       prefill, and Triton experts for smaller calls, which is
                       decode. Prefill keeps the stock TTFT; decode gets the
                       Triton kernels (and the CUDA graph with ``+graph``).

Further suffixes (combine as e.g. ``+graph+xkv``):

* ``+xkv``  static KV cache stored expanded to all query heads (``moehotspot/kv_cache.py``), so
            decode does not copy the cache 4x per step. Exact, 4x the KV memory.
* ``+fkv``  stock static KV cache, read without the copy by folding the query heads
            (``moehotspot/kv_cache.py``). No extra memory; exactness must be checked.
* ``+dyn``  Transformers' DynamicCache, the default of ``generate()``; no graph capture.

``--attn-backend`` pins one PyTorch SDPA backend for every implementation (section 127:
the default choice is not bitwise repeatable in decode).

The first implementation listed is the token reference. Every other
implementation's greedy tokens are compared with it position by position.
Graph capture time is reported separately and excluded from TTFT and decode
time. Model loading and Triton compilation are excluded as well.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse
import contextlib
import csv
import os
import statistics
import time
from datetime import datetime

import torch
import transformers
import triton
from transformers import AutoModelForCausalLM, AutoTokenizer

import moehotspot
from mixtral_batch_baseline import make_prompts
from mixtral_triton_generation_benchmark import patch_all_experts, restore_experts
from moehotspot.generation import GreedyStaticRunner, eos_ids

STOCK_IMPLEMENTATIONS = {
    "stock-default": None,
    "stock-eager": "eager",
    "stock-grouped_mm": "grouped_mm",
    "stock-batched_mm": "batched_mm",
    "stock-switched": "grouped_mm",
    "stock-sonicmoe": "sonicmoe",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1",
    )
    parser.add_argument("--batch-sizes", default="1,2,4,8,16")
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--real-text", default="",
                        help="GSM8K test.jsonl: use real text instead of the repeated filler sentence")
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--implementations",
        default="stock-default,stock-grouped_mm+graph,triton,triton+graph",
        help="comma-separated list; the first one is the token reference",
    )
    parser.add_argument(
        "--execution",
        choices=EXECUTIONS,
        default="adaptive-tc",
    )
    parser.add_argument(
        "--packing",
        choices=("padded", "padded-vectorized", "padded-fused", "compact"),
        default="padded-vectorized",
        help="grouped packing; graph capture needs padded-vectorized or padded-fused",
    )
    parser.add_argument("--combine-mode", choices=("fp32", "bf16-ordered"), default="fp32")
    parser.add_argument("--block-m", type=int, default=32)
    parser.add_argument("--block-n", type=int, default=128)
    parser.add_argument("--block-k", type=int, default=64)
    parser.add_argument("--num-warps", type=int, default=4)
    parser.add_argument("--adaptive-threshold", type=int, default=12)
    parser.add_argument(
        "--save-tokens", default="",
        help="directory: save each implementation's generated tokens per batch as "
             "tokens_p<prompt>_b<batch>.pt ({label: tensor}) for later agreement checks",
    )
    parser.add_argument(
        "--hybrid-prefill-max-rows", type=int, default=64,
        help=("prefill MoE calls with more rows than this go to stock even when within "
              "--hybrid-max-rows (section 102); 0 disables the separate prefill limit"),
    )
    parser.add_argument(
        "--hybrid-max-rows",
        type=int,
        default=128,
        help=("hybrid: expert calls with at most this many token rows use Triton, larger "
              "calls use stock (default 128 from the section 96/97 crossover; sections "
              "85-101 ran with 64, which is --hybrid-max-rows 64)"),
    )
    parser.add_argument(
        "--check-generate",
        action="store_true",
        help=("also run model.generate() with the dynamic cache once per batch and "
              "report whether the static-cache reference tokens match it"),
    )
    parser.add_argument(
        "--attn-backend", choices=("default", "efficient", "flash", "math"), default="default",
        help=("pin one SDPA backend for all implementations (section 127); flash rejects the "
              "attention mask of static-cache decode, so it only works with +dyn"),
    )
    parser.add_argument("--output-csv", default="")
    parser.add_argument(
        "--energy",
        action="store_true",
        help=("sample GPU power with nvidia-smi every 20 ms during the timed runs and "
              "report decode-phase joules per generated token and mean watts"),
    )
    return parser.parse_args()


class PowerSampler:
    """Background nvidia-smi power sampler with host timestamps (seconds since epoch)."""

    def __init__(self, interval_ms=20):
        import subprocess
        import threading
        self.samples = []
        self.proc = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={os.environ.get('MOE_POWER_FIELD', 'power.draw.instant')}", "--format=csv,noheader,nounits",
             f"-lms={interval_ms}"],
            stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.samples.append((time.time(), float(line.split(",")[0])))
            except ValueError:
                pass

    def window(self, start, end):
        return [w for t, w in self.samples if start <= t <= end]

    def stop(self):
        self.proc.terminate()
        self.proc.wait()


def idle_watts(seconds=3.0):
    torch.cuda.synchronize()
    sampler = PowerSampler()
    time.sleep(seconds)
    sampler.stop()
    values = [w for _, w in sampler.samples]
    return statistics.median(values) if values else float("nan")


EXECUTIONS = (
    "grouped", "small-tc", "grouped-small", "grouped-small-fused",
    "adaptive-tc", "adaptive-gs", "adaptive-mix", "adaptive-fused", "adaptive-mix-fused",
    "adaptive-all-fused",
)


def attention_backend(name):
    """Context manager that pins one SDPA backend, or leaves PyTorch's default choice."""
    if name == "default":
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([{
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "flash": SDPBackend.FLASH_ATTENTION,
        "math": SDPBackend.MATH,
    }[name]])


def cache_kind(label):
    """KV cache selected by an implementation label's suffixes."""
    flags = label.split("+")[1:]
    return next((kind for flag, kind in (("xkv", "expanded"), ("fkv", "folded"), ("dyn", "dynamic"))
                 if flag in flags), "static")


def parse_implementations(text):
    parsed = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        name, *flags = item.split("+")
        name, _, execution = name.partition("@")
        execution, _, threshold = execution.partition("/")
        execution = execution or None
        threshold = int(threshold) if threshold else None
        if execution and name not in ("triton", "hybrid"):
            raise ValueError(f"@execution only applies to triton/hybrid: {item!r}")
        if execution and execution not in EXECUTIONS:
            raise ValueError(f"Unknown execution in {item!r}")
        if not set(flags) <= {"graph", "xkv", "fkv", "dyn"}:
            raise ValueError(f"Unknown suffix in {item!r}; use +graph, +xkv, +fkv, +dyn")
        if {"xkv", "fkv"} <= set(flags):
            raise ValueError(f"choose one of +xkv and +fkv: {item!r}")
        if "dyn" in flags and len(flags) > 1:
            raise ValueError(f"+dyn grows its tensors and cannot be combined: {item!r}")
        if name not in ("triton", "hybrid", "moehotspot") and name not in STOCK_IMPLEMENTATIONS:
            raise ValueError(f"Unknown implementation {name!r}")
        if name == "stock-eager" and "graph" in flags:
            raise ValueError(
                "stock-eager synchronizes with the host (nonzero/where) and cannot "
                "be captured; use stock-grouped_mm+graph as the graph-safe stock baseline"
            )
        if name == "stock-switched" and "graph" not in flags:
            raise ValueError("stock-switched would switch the experts in every step; use +graph, or generate() itself")
        parsed.append((name, "graph" in flags, item, (execution, threshold)))
    if not parsed:
        raise ValueError("No implementations given")
    return parsed


def set_stock_experts(model, implementation):
    """Select a Transformers experts implementation; return the active name."""
    if hasattr(model, "set_experts_implementation"):
        model.set_experts_implementation(implementation)
    else:
        experts = model.model.layers[0].mlp.experts
        if not hasattr(getattr(experts, "config", None), "_experts_implementation"):
            raise RuntimeError(
                f"transformers {transformers.__version__} has no experts_implementation "
                f"switch, so {implementation!r} is unavailable"
            )
        for layer in model.model.layers:
            layer.mlp.experts.config._experts_implementation = implementation
    return getattr(model.config, "_experts_implementation", implementation)


def make_hybrid_forward(stock_forward, triton_forward, max_rows,
                        prefill_max_rows=None, batch=None):
    """Dispatch on the static token-row count, so CUDA-graph capture sees one path.

    With ``batch`` and ``prefill_max_rows`` given, calls of more than prefill_max_rows
    rows use Triton only if they are decode calls (one row per sequence, rows <= batch);
    prefill calls (batch x prompt rows) above prefill_max_rows go to stock. Section 102:
    a 128-row prefill was 8.5% slower on Triton than stock, a 128-row decode 9% faster.
    """

    def forward(hidden_states, top_k_index, top_k_weights):
        rows = hidden_states.numel() // hidden_states.shape[-1]
        if prefill_max_rows is not None and batch is not None and rows > prefill_max_rows \
                and rows > batch:
            return stock_forward(hidden_states, top_k_index, top_k_weights)
        if rows <= max_rows:
            return triton_forward(hidden_states, top_k_index, top_k_weights)
        return stock_forward(hidden_states, top_k_index, top_k_weights)

    return forward


def compare_tokens(reference, candidate):
    if reference is None:
        return True, "reference"
    if torch.equal(reference, candidate):
        return True, "exact match"
    differs = (reference != candidate)
    first = differs.nonzero(as_tuple=False)[0].tolist()
    return False, (
        f"{int(differs.sum())} of {differs.numel()} tokens differ; first at "
        f"request {first[0]}, output position {first[1]}"
    )


def benchmark_one(model, tokenizer, input_ids, args, name, use_graph, override=(None, None),
                  cache="static"):
    execution = override[0] or args.execution
    threshold = override[1] or args.adaptive_threshold
    batch = input_ids.shape[0]
    originals = None
    experts_impl = "triton"
    if name in ("triton", "hybrid"):
        if name == "hybrid" and args.default_experts in ("unknown", "eager"):
            raise ValueError(
                f"hybrid needs a stock experts implementation for prefill; the checkpoint "
                f"default is {args.default_experts!r}"
            )
        if use_graph:
            grouped_decode = execution == "grouped" or (
                execution in ("adaptive-tc", "adaptive-gs", "adaptive-mix", "adaptive-fused",
                              "adaptive-mix-fused", "adaptive-all-fused")
                and batch > threshold
            )
            if grouped_decode and args.packing in ("padded", "compact"):
                raise ValueError(
                    f"--packing {args.packing} copies expert counts to the CPU; "
                    "use padded-vectorized or padded-fused for graph capture"
                )
            if args.combine_mode == "bf16-ordered":
                raise ValueError("bf16-ordered combine uses masked indexing; use fp32 for graphs")
        originals = patch_all_experts(
            model,
            execution=execution,
            combine_mode=args.combine_mode,
            packing=args.packing,
            block_m=args.block_m,
            block_n=args.block_n,
            block_k=args.block_k,
            num_warps=args.num_warps,
            adaptive_threshold=threshold,
            validate_routes=False,
        )
        if name == "hybrid":
            experts_impl = f"{args.default_experts}-prefill+triton-decode"
            for experts, stock_forward in originals:
                experts.forward = make_hybrid_forward(
                    stock_forward, experts.forward, args.hybrid_max_rows,
                    args.hybrid_prefill_max_rows or None, batch
                )
    elif name == "moehotspot":
        # The package as a user gets it: patch() through Transformers' experts registry, for
        # any supported model. Calls the kernels do not cover go to stock grouped_mm.
        moehotspot.patch(model)
        experts_impl = "moehotspot"
    else:
        requested = STOCK_IMPLEMENTATIONS[name] or args.default_experts
        experts_impl = (
            set_stock_experts(model, requested) if requested != "unknown" else "unknown"
        )

    runner = GreedyStaticRunner(model, input_ids, args.new_tokens, eos_ids(model),
                                cache=cache)
    if name == "stock-switched":
        one_step = runner.decode_step

        def switched_step():
            with model._optimize_model_for_decode():
                one_step()
        runner.decode_step = switched_step
        experts_impl = "grouped_mm, batched_mm for decoding"
    try:
        # Untimed warm-up: compiles Triton kernels and initializes the cache.
        runner.run()
        capture_ms = runner.capture() if use_graph else 0.0
        torch.cuda.reset_peak_memory_stats()
        ttfts, decodes, totals = [], [], []
        energy = []  # (decode joules, mean watts, samples)
        sampler = PowerSampler() if args.energy else None
        if sampler is not None:
            time.sleep(0.5)
        tokens = None
        for repeat in range(1, args.repeats + 1):
            run_start = time.time()
            ttft, decode, out = runner.run()
            run_end = time.time()
            if sampler is not None:
                # Decode window, trimmed 10% at each end to stay in steady state.
                d0 = run_start + ttft + 0.1 * decode
                d1 = run_end - 0.1 * decode
                watts = sampler.window(d0, d1)
                mean_w = statistics.mean(watts) if watts else float("nan")
                energy.append((mean_w * decode, mean_w, len(watts)))
            if tokens is None:
                tokens = out
            elif not torch.equal(tokens, out):
                print(f"  WARNING: repeat {repeat} tokens differ from repeat 1", flush=True)
            ttfts.append(ttft)
            decodes.append(decode)
            totals.append(ttft + decode)
            print(
                f"  run {repeat}: TTFT {ttft * 1000:.2f} ms, decode {decode * 1000:.2f} ms, "
                f"total {(ttft + decode):.4f} s",
                flush=True,
            )
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        if sampler is not None:
            sampler.stop()
    finally:
        runner.release()
        if originals is not None:
            restore_experts(originals)
        if name == "moehotspot":
            moehotspot.unpatch(model)
        torch.cuda.empty_cache()

    decode_steps = max(args.new_tokens - 1, 1)
    total_median = statistics.median(totals)
    return {
        "ttft_ms": statistics.median(ttfts) * 1000.0,
        "tpot_ms": statistics.median(decodes) * 1000.0 / decode_steps,
        "total_s": total_median,
        "tok_s": batch * args.new_tokens / total_median,
        "decode_tok_s": batch * decode_steps / statistics.median(decodes),
        "capture_ms": capture_ms,
        "peak_gib": peak,
        "experts_impl": experts_impl,
        "tokens": tokens,
        "samples_total_s": ";".join(f"{value:.5f}" for value in totals),
        "decode_j_per_token": (
            statistics.median(e[0] for e in energy) / (batch * decode_steps) if energy else None),
        "decode_watts": statistics.median(e[1] for e in energy) if energy else None,
        "energy_samples": ";".join(f"{e[0] / (batch * decode_steps):.5f}" for e in energy),
        "power_samples_per_run": min((e[2] for e in energy), default=0),
    }


def main():
    args = parse_args()
    implementations = parse_implementations(args.implementations)
    batch_sizes = [int(value) for value in args.batch_sizes.split(",")]
    if min(batch_sizes) < 1:
        raise ValueError("Batch sizes must be positive")
    if args.new_tokens < 2 or args.repeats < 1 or args.prompt_length < 1:
        raise ValueError("Need prompt length >= 1, new tokens >= 2, repeats >= 1")

    output_csv = args.output_csv or (
        "mixtral_cuda_graph_decode_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
    )
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    if args.energy:
        print(f"Idle GPU power before loading the model: {idle_watts():.1f} W", flush=True)
    print(
        f"Versions: torch {torch.__version__}, transformers {transformers.__version__}, "
        f"triton {triton.__version__}",
        flush=True,
    )
    print(
        f"Implementations: {[item for _, _, item, _ in implementations]} "
        f"(reference: {implementations[0][2]})",
        flush=True,
    )
    print(
        f"Triton settings: execution={args.execution}, packing={args.packing}, "
        f"combine={args.combine_mode}, tile=({args.block_m},{args.block_n},{args.block_k}), "
        f"warps={args.num_warps}, adaptive threshold={args.adaptive_threshold}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()
    default_experts = getattr(model.config, "_experts_implementation", "unknown")
    print(f"Default Transformers experts implementation: {default_experts}", flush=True)
    args.default_experts = default_experts

    rows = []
    print(f"SDPA backend: {args.attn_backend}", flush=True)
    with torch.inference_mode(), attention_backend(args.attn_backend):
        for batch in batch_sizes:
            prompt_ids = make_prompts(tokenizer, batch, args.prompt_length, args.real_text)
            input_ids = torch.tensor(prompt_ids, dtype=torch.long, device="cuda:0")
            print(
                f"\n=== batch={batch}; prompt={args.prompt_length}; "
                f"new tokens={args.new_tokens}; repeats={args.repeats} ===",
                flush=True,
            )
            reference_tokens = None
            reference_result = None
            saved_tokens = {}
            for name, use_graph, label, override in implementations:
                print(f"{label}:", flush=True)
                try:
                    result = benchmark_one(
                        model, tokenizer, input_ids, args, name, use_graph, override,
                        cache=cache_kind(label)
                    )
                except Exception as error:  # report and continue with the next implementation
                    print(f"  FAILED: {type(error).__name__}: {error}", flush=True)
                    rows.append({"batch": batch, "implementation": label, "status": f"failed: {error}"})
                    if name not in ("triton", "hybrid") and default_experts != "unknown":
                        set_stock_experts(model, default_experts)
                    continue
                saved_tokens[label] = result["tokens"].cpu()
                matches, message = compare_tokens(reference_tokens, result["tokens"])
                if reference_tokens is None:
                    reference_tokens = result["tokens"]
                    reference_result = result
                speedup = (
                    reference_result["total_s"] / result["total_s"] if reference_result else 1.0
                )
                tpot_speedup = (
                    reference_result["tpot_ms"] / result["tpot_ms"] if reference_result else 1.0
                )
                print(
                    f"  median: TTFT {result['ttft_ms']:.2f} ms, TPOT {result['tpot_ms']:.3f} ms, "
                    f"total {result['total_s']:.4f} s, {result['tok_s']:.2f} output tok/s; "
                    f"capture {result['capture_ms']:.0f} ms; peak {result['peak_gib']:.2f} GiB; "
                    f"vs reference: {speedup:.2f}x total, {tpot_speedup:.2f}x TPOT; tokens: {message}",
                    flush=True,
                )
                if result["decode_j_per_token"] is not None:
                    print(f"  energy: decode {result['decode_j_per_token']:.4f} J/token "
                          f"(runs {result['energy_samples']}), mean {result['decode_watts']:.1f} W, "
                          f">= {result['power_samples_per_run']} power samples per run", flush=True)
                rows.append({
                    "batch": batch,
                    "implementation": label,
                    "status": "ok",
                    "cuda_graph": use_graph,
                    "kv_cache": cache_kind(label),
                    "attn_backend": args.attn_backend,
                    "experts_impl": result["experts_impl"],
                    "prompt_length": args.prompt_length,
                    "prompts": "real" if args.real_text else "filler",
                    "new_tokens": args.new_tokens,
                    "repeats": args.repeats,
                    "ttft_ms": f"{result['ttft_ms']:.3f}",
                    "tpot_ms": f"{result['tpot_ms']:.4f}",
                    "total_s": f"{result['total_s']:.5f}",
                    "output_tok_s": f"{result['tok_s']:.3f}",
                    "decode_tok_s": f"{result['decode_tok_s']:.3f}",
                    "speedup_vs_reference": f"{speedup:.4f}",
                    "tpot_speedup_vs_reference": f"{tpot_speedup:.4f}",
                    "tokens_match_reference": matches,
                    "token_comparison": message,
                    "capture_ms": f"{result['capture_ms']:.1f}",
                    "peak_gib": f"{result['peak_gib']:.3f}",
                    "samples_total_s": result["samples_total_s"],
                    "decode_j_per_token": (f"{result['decode_j_per_token']:.5f}"
                                           if result["decode_j_per_token"] is not None else ""),
                    "decode_watts": (f"{result['decode_watts']:.2f}"
                                     if result["decode_watts"] is not None else ""),
                    "energy_samples_j_per_token": result["energy_samples"],
                    "execution": (override[0] or args.execution) if name in ("triton", "hybrid") else "",
                    "packing": args.packing if name in ("triton", "hybrid") else "",
                    "tile": f"{args.block_m}x{args.block_n}x{args.block_k}w{args.num_warps}"
                    if name in ("triton", "hybrid") else "",
                    "adaptive_threshold": (override[1] or args.adaptive_threshold)
                    if name in ("triton", "hybrid") else "",
                    "torch": torch.__version__,
                    "transformers": transformers.__version__,
                    "triton": triton.__version__,
                })
            if default_experts != "unknown":
                set_stock_experts(model, default_experts)
            if args.save_tokens:
                os.makedirs(args.save_tokens, exist_ok=True)
                torch.save({"prompt_ids": input_ids.cpu(), "tokens": saved_tokens},
                           os.path.join(args.save_tokens, f"tokens_p{args.prompt_length}_b{batch}.pt"))
            if args.check_generate and reference_tokens is not None:
                sequences = model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=args.new_tokens,
                    min_new_tokens=args.new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
                generated = sequences[:, args.prompt_length:].cpu()
                _, message = compare_tokens(reference_tokens, generated)
                print(f"Static-cache reference vs model.generate(): {message}", flush=True)

    fields = sorted({key for row in rows for key in row}, key=lambda key: (key != "batch", key))
    with open(output_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {output_csv}", flush=True)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires an allocated CUDA GPU.")
    main()
