"""Tune the fused decode kernels' launch settings for one model's expert shapes (H200).

The defaults were tuned on Mixtral (hidden 4096, intermediate 14336, 8 experts, top-2). A model
with other shapes, such as Qwen3-30B-A3B (hidden 2048, intermediate 768, 128 experts, top-8),
may want other tiles. Launch settings never change the order of additions, but every candidate
is still checked: its output must be bitwise equal to stock grouped_mm on every call, or it is
dropped. On GPUs where stock's bits depend on the number of rows (A100, L40S) the reference is our
default setting.

Inputs are the model's own decode calls: real prompts, the first decode step, captured at
several layers. Each candidate is timed inside a CUDA graph, summed over the row counts.
Sweeps gate+up (down at its default), then down (gate+up at its best), and writes the best
exact pair as shell exports for MOE_FUSED_GATE_UP_CONFIG and MOE_FUSED_DOWN_CONFIG.

Run on a CUDA GPU:
  python moehotspot_tune.py --model /path/to/Qwen3-30B-A3B-Instruct-2507 --env-out qwen_fused.env
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import csv
import itertools
import os

import torch

KEYS = {"gate_up": "MOE_FUSED_GATE_UP_CONFIG", "down": "MOE_FUSED_DOWN_CONFIG"}


def candidates():
    for bn, bk, warps, stages in itertools.product((32, 64, 128, 256), (64, 128, 256), (2, 4, 8), (0, 3, 4)):
        yield f"{bn},{bk},{warps},{stages}"


def time_graph(fn, iters=100):
    fn()
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    from moehotspot.generation import recording
    graph = torch.cuda.CUDAGraph()
    with recording(graph):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    graph.replay()
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000.0  # microseconds


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

    from mixtral_batch_baseline import make_prompts
    from moehotspot import kernels
    from moehotspot.experts import experts_forward, expert_modules, stock_depends_on_rows

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", default="1,2,4,8,16,32")
    ap.add_argument("--layers", default="first,middle,last")
    ap.add_argument("--real-text", default="", help="GSM8K test.jsonl; default: the filler prompts")
    ap.add_argument("--output-csv", default="fused_tune.csv")
    ap.add_argument("--env-out", default="fused_best.env")
    args = ap.parse_args()
    for key in KEYS.values():
        os.environ.pop(key, None)  # start from the code defaults
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0},
                                                 low_cpu_mem_usage=True, local_files_only=True).eval()
    layers = expert_modules(model)
    n = len(layers)
    named = {"first": 0, "middle": n // 2, "last": n - 1}
    picked = sorted({named[v] if v in named else int(v) for v in args.layers.split(",")})
    rows_list = [int(v) for v in args.rows.split(",")]

    # The model's own decode calls at the largest row count; smaller counts take the first rows.
    captured = {}

    def hook(module, a, kw, out, idx):
        vals = list(a) + [kw[k] for k in ("hidden_states", "top_k_index", "top_k_weights") if k in kw]
        h = vals[0].reshape(-1, vals[0].shape[-1])
        if h.shape[0] == max(rows_list):
            captured[idx] = (h.clone(), vals[1].clone(), vals[2].clone())

    model.set_experts_implementation("grouped_mm")
    handles = [layers[i].register_forward_hook(lambda m, a, kw, o, i=i: hook(m, a, kw, o, i), with_kwargs=True)
               for i in picked]
    with torch.inference_mode():
        ids = torch.tensor(make_prompts(tok, max(rows_list), 128, args.real_text), device="cuda")
        out = model(input_ids=ids, use_cache=True)
        model(input_ids=out.logits[:, -1:].argmax(-1), past_key_values=out.past_key_values, use_cache=True)
    for handle in handles:
        handle.remove()
    calls = []
    own = stock_depends_on_rows(model.device)
    stock = experts_forward if own else ALL_EXPERTS_FUNCTIONS["grouped_mm"]
    print(f"reference: {'our default setting' if own else 'stock grouped_mm'}", flush=True)
    with torch.inference_mode():
        for i in picked:
            h, top, gates = captured[i]
            for r in rows_list:
                call = (h[:r].contiguous(), top[:r].contiguous(), gates[:r].contiguous())
                if r * top.shape[1] > kernels.MAX_FUSED_ROUTES:
                    raise SystemExit(f"{r} rows x top-{top.shape[1]} is beyond the kernels' range")
                calls.append((i, r, call, stock(layers[i], *call)))
    print(f"{n} expert layers, top-{captured[picked[0]][1].shape[1]}, layers {picked}, rows {rows_list}, "
          f"{len(calls)} calls; defaults gate_up {kernels.FUSED_CONFIGS['gate_up']}, "
          f"down {kernels.FUSED_CONFIGS['down']}", flush=True)

    def evaluate(stage, setting):
        """Total time in microseconds over all calls, or None if any call differs or fails."""
        if setting is None:
            os.environ.pop(KEYS[stage], None)
        else:
            os.environ[KEYS[stage]] = setting
        total = 0.0
        try:
            with torch.inference_mode():
                for i, r, call, expected in calls:
                    got = experts_forward(layers[i], *call)
                    if not torch.equal(got.view(torch.int16), expected.view(torch.int16)):
                        return None, "differs from the reference"
                    total += time_graph(lambda: experts_forward(layers[i], *call))
        except Exception as error:  # e.g. out of shared memory for this tile
            torch.cuda.synchronize()
            return None, f"{type(error).__name__}: {str(error)[:80]}"
        return total, "exact"

    results = []
    best = {}
    for stage in ("gate_up", "down"):
        base, status = evaluate(stage, None)
        if base is None:
            raise SystemExit(f"the default {stage} setting is not exact on this model: {status}")
        best[stage] = (base, None)
        print(f"{stage} default: {base:.1f} us", flush=True)
        for setting in candidates():
            total, status = evaluate(stage, setting)
            results.append({"stage": stage, "setting": setting, "total_us": total, "status": status})
            if total is not None and total < best[stage][0]:
                best[stage] = (total, setting)
                print(f"{stage} {setting}: {total:.1f} us (best so far, {base / total:.3f}x the default)", flush=True)
        if best[stage][1] is None:
            os.environ.pop(KEYS[stage], None)
        else:
            os.environ[KEYS[stage]] = best[stage][1]
        dropped = sum(1 for r in results if r["stage"] == stage and r["status"] != "exact")
        print(f"{stage}: best {best[stage][1] or 'default'} ({base / best[stage][0]:.3f}x the default), "
              f"{dropped} candidates dropped", flush=True)
    if any(r["status"] == "differs from the reference" for r in results):
        print("WARNING: some launch settings changed the output bits", flush=True)
    with open(args.output_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["stage", "setting", "total_us", "status"])
        writer.writeheader()
        writer.writerows(results)
    with open(args.env_out, "w") as handle:
        for stage, key in KEYS.items():
            setting = best[stage][1] or ",".join(str(v) for v in kernels.FUSED_CONFIGS[stage])
            handle.write(f"export {key}={setting}\n")
    print(f"BEST exact: {open(args.env_out).read().strip()}", flush=True)


if __name__ == "__main__":
    main()
