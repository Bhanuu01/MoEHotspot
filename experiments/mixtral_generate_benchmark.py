"""Decode speed through ordinary ``model.generate()``, the baseline a Transformers user has.

The main benchmark (mixtral_cuda_graph_decode_benchmark.py) times a custom greedy loop on a
static cache. This one times ``generate()`` itself, which uses a dynamic cache and switches
stock experts to batched_mm for decoding:

  generate              Transformers as shipped
  generate+grouped      the same without the batched_mm switch. batched_mm copies expert
                        weights per route (about 56 GiB at batch 128) and may run out of memory
  generate+sonicmoe     Transformers' own SonicMoE integration (needs `kernels`, not bit-exact)
  generate+moehotspot   moehotspot.patch(model), nothing else changed
  moehotspot            moehotspot.generate: our kernels, static cache, CUDA graph. Capturing the
  moehotspot+fkv        graph is part of the time here. +fkv uses the folded KV cache
  ...+rowsN             one of ours with the kernels taking calls of up to N rows (default: moehotspot.experts.max_rows)

Time per output token = (time for all new tokens - time for one token) / (new tokens - 1),
the definition used for vLLM in mixtral_vllm_e2e.py.

--warmup-tokens N keeps the run that is not timed short, for long outputs.
--energy-seconds S repeats the whole generation for S more seconds per setting and samples the GPU's power:
joules per new token = mean power * time / new tokens, the prompt and the capture of the graph included.

Run on a CUDA GPU:
  python mixtral_generate_benchmark.py --batch-sizes 1,16,96,128 --real-text logs/gsm8k_test.jsonl
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import contextlib
import csv
import os
import statistics
import time

import torch
import transformers

import moehotspot
from moehotspot.generation import eos_ids
from mixtral_batch_baseline import make_prompts
from moe_power import PowerSampler, idle_watts

IMPLEMENTATIONS = ("generate", "generate+grouped", "generate+sonicmoe", "generate+moehotspot",
                   "moehotspot", "moehotspot+fkv")


def split_rows(name):
    """("moehotspot", 256) of "moehotspot+rows256"; None where the name sets no row limit."""
    base, found, rows = name.partition("+rows")
    return base, int(rows) if found else None


@contextlib.contextmanager
def row_limit(device, rows):
    """Calls of up to ``rows`` rows go to our kernels; None leaves the package's own limit."""
    if rows is None:
        yield
        return
    limits, capability = moehotspot.experts.MAX_ROWS_OF, torch.cuda.get_device_capability(device)
    before = limits.get(capability)
    limits[capability] = rows
    try:
        yield
    finally:
        limits.pop(capability)
        if before is not None:
            limits[capability] = before


@contextlib.contextmanager
def experts_for(model, name):
    """Select the expert kernels of one implementation, and restore stock afterwards."""
    stock, (name, rows) = model.get_experts_implementation(), split_rows(name)
    with row_limit(model.device, rows):
        try:
            if "moehotspot" in name:
                moehotspot.patch(model)
            elif name.endswith("+sonicmoe"):
                model.set_experts_implementation("sonicmoe")
            elif name.endswith("+grouped"):
                model._optimize_model_for_decode = contextlib.nullcontext
            yield
        finally:
            model.__dict__.pop("_optimize_model_for_decode", None)
            model.__dict__.pop("_moehotspot_previous", None)
            model.set_experts_implementation(stock)


def pad_token(model):
    """The model's own pad id, else its (first) EOS id. Every row makes exactly the same number of
    tokens (min_new_tokens == max_new_tokens), so no pad appears in the output either way."""
    config = model.generation_config
    if config.pad_token_id is not None:
        return config.pad_token_id
    eos = config.eos_token_id
    return eos[0] if isinstance(eos, (list, tuple)) else eos


def run(model, ids, new_tokens, name):
    """Returns (seconds, new tokens on the CPU)."""
    name, _ = split_rows(name)
    if ids.is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    if name.startswith("generate"):
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=new_tokens,
                             min_new_tokens=new_tokens, do_sample=False, use_cache=True,
                             pad_token_id=pad_token(model))[:, ids.shape[1]:]
    else:
        # min_new_tokens above keeps every EOS id of the model from being chosen; the same here,
        # so all rows end the same way and the sequence comparison is fair.
        out = moehotspot.generate(model, ids, new_tokens, eos_token_id=eos_ids(model), suppress_eos=True,
                                  kv_cache="folded" if name.endswith("+fkv") else "static")
    out = out.cpu()  # waits for the GPU
    return time.perf_counter() - start, out


def measure(model, ids, new_tokens, repeats, name, warmup=0):
    with experts_for(model, name):
        run(model, ids, 1, name)
        run(model, ids, warmup or new_tokens, name)  # compiles the kernels
        firsts, totals = [], []
        for _ in range(repeats):
            firsts.append(run(model, ids, 1, name)[0])
            total, tokens = run(model, ids, new_tokens, name)
            totals.append(total)
    per_token = [(total - first) / (new_tokens - 1) * 1e3 for total, first in zip(totals, firsts)]
    return {"tpot_ms": statistics.median(per_token), "first_token_ms": statistics.median(firsts) * 1e3,
            "total_s": statistics.median(totals), "tpot_samples_ms": per_token, "tokens": tokens}


def measure_energy(model, ids, new_tokens, name, seconds, sampler):
    """Whole generations back to back for at least `seconds`, after one that is not counted."""
    with experts_for(model, name):
        run(model, ids, new_tokens, name)
        runs, start = 0, time.time()
        while time.time() - start < seconds:
            run(model, ids, new_tokens, name)
            runs += 1
        end = time.time()
    time.sleep(0.1)  # the last samples arrive
    watts = sampler.window(start, end)
    if len(watts) < 10 * seconds:  # 50 per second are asked for
        raise RuntimeError(f"only {len(watts)} power samples in {end - start:.1f} s")
    mean, tokens = statistics.mean(watts), runs * len(ids) * new_tokens
    return {"energy_j_per_token": mean * (end - start) / tokens, "watts": mean,
            "energy_run_s": (end - start) / runs, "energy_runs": runs, "power_samples": len(watts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model", default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1")
    parser.add_argument("--implementations", default=",".join(IMPLEMENTATIONS))
    parser.add_argument("--batch-sizes", default="1,4,16,64,96,128")
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-tokens", type=int, default=0, help="0: as many as --new-tokens")
    parser.add_argument("--real-text", default="", help="GSM8K test.jsonl; default: the filler prompts")
    parser.add_argument("--energy-seconds", type=float, default=0, help="0: no energy")
    parser.add_argument("--output-csv", default="generate_benchmark.csv")
    args = parser.parse_args()
    names = args.implementations.split(",")
    if not all(base in IMPLEMENTATIONS and (rows is None or "moehotspot" in base and rows > 0) for base, rows in map(split_rows, names)) \
            or args.new_tokens < 2:
        raise ValueError(f"implementations must be from {IMPLEMENTATIONS}, ours also with +rowsN, with at least 2 new tokens")

    idle = idle_watts() if args.energy_seconds else None  # before the model is loaded
    sampler = PowerSampler() if args.energy_seconds else None
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True,
        local_files_only=True).eval()
    print(f"torch {torch.__version__}, transformers {transformers.__version__}, "
          f"{torch.cuda.get_device_name(0)}, experts {model.get_experts_implementation()}", flush=True)

    rows = []
    for batch in (int(value) for value in args.batch_sizes.split(",")):
        ids = torch.tensor(make_prompts(tokenizer, batch, args.prompt_length, args.real_text), device="cuda")
        reference = None
        for name in names:
            row = {"batch": batch, "prompt_length": args.prompt_length, "implementation": name,
                   "prompts": "real" if args.real_text else "filler", "new_tokens": args.new_tokens}
            torch.cuda.reset_peak_memory_stats()
            try:
                result = measure(model, ids, args.new_tokens, args.repeats, name, args.warmup_tokens)
                peak = torch.cuda.max_memory_allocated() / 2**30
                energy = measure_energy(model, ids, args.new_tokens, name, args.energy_seconds, sampler) if sampler else {}
            except Exception as error:  # out of memory or a missing package: report, go on
                print(f"b{batch} {name}: FAILED {type(error).__name__}: {str(error)[:200]}", flush=True)
                rows.append({**row, "status": f"failed: {type(error).__name__}"})
                torch.cuda.empty_cache()
                continue
            if reference is None:
                reference = result["tokens"]
            same = int((result["tokens"] == reference).all(1).sum())
            row.update(status="ok", tpot_ms=f"{result['tpot_ms']:.4f}",
                       first_token_ms=f"{result['first_token_ms']:.3f}", total_s=f"{result['total_s']:.5f}",
                       peak_gib=f"{peak:.2f}",
                       same_sequences=f"{same}/{batch}",
                       tpot_samples_ms=";".join(f"{v:.4f}" for v in result["tpot_samples_ms"]))
            if energy:
                row.update({k: f"{v:.5f}" for k, v in energy.items()}, idle_watts=f"{idle:.1f}")
                print(f"b{batch} {name}: {energy['energy_j_per_token']:.4f} J/token, {energy['watts']:.0f} W", flush=True)
            rows.append(row)
            print(f"b{batch} {name}: {result['tpot_ms']:.3f} ms/token, first token "
                  f"{result['first_token_ms']:.1f} ms, peak {row['peak_gib']} GiB, sequences equal to the "
                  f"first implementation {same}/{batch}", flush=True)
            torch.cuda.empty_cache()
        with open(args.output_csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row}))
            writer.writeheader()
            writer.writerows(rows)
    if sampler:
        sampler.stop()
    print(f"Saved {args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
