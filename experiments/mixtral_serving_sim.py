"""Single-GPU serving-style simulation: Poisson arrivals, static batching, latency percentiles.

Each implementation serves the same synthetic request trace. Requests have a
prompt length from --prompt-mix (e.g. 128:0.5,512:0.35,2048:0.15) and an output
length uniform in [--min-out, --max-out]. Arrival times are Poisson at
--rate requests/s. The server is a simple static batcher: whenever the GPU is
free it takes the oldest waiting request and up to --max-batch-1 more waiting
requests with the same prompt length (FIFO), pads the batch to the next bucket
in --buckets by repeating the last request, runs prefill plus greedy decode until
the longest output in the batch is done, and returns each request when its own
last token is produced. No continuous batching, no attention masks (same-length
batches only), no preemption.

Timing: GPU work is real (measured with CUDA events per decode step); the queue
runs on a virtual clock driven by those measured durations, so arrival traces
are identical for every implementation and host jitter between batches is not
counted. One-time costs (static-cache allocation, CUDA-graph capture per bucket
and prompt length, Triton compilation) happen before the clock starts and are
reported separately.

Per request: TTFT = queueing + prefill; TPOT = (end - first token) / (n - 1);
end-to-end latency = completion - arrival. Reported: p50/p95/p99 of each, plus
output tokens/s over the makespan. Greedy tokens of every request are compared
with the first implementation's (the reference).

Run on a CUDA GPU:  python mixtral_serving_sim.py --rates 0.5,1,2,4
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse
import csv
import os
import random
import statistics
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from mixtral_batch_baseline import PROMPTS, exact_prompt_ids
from mixtral_cuda_graph_decode_benchmark import (
    STOCK_IMPLEMENTATIONS,
    GreedyStaticRunner,
    make_hybrid_forward,
    parse_implementations,
    set_stock_experts,
)
from mixtral_triton_generation_benchmark import patch_all_experts, restore_experts


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1",
    )
    parser.add_argument("--implementations",
                        default="stock-default,stock-grouped_mm+graph,hybrid@adaptive-mix-fused/16+graph")
    parser.add_argument("--rates", default="0.5,1,2,4")
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--hybrid-max-rows", type=int, default=128,
                        help="hybrid row limit (section 95 ran with 64)")
    parser.add_argument("--prompt-mix", default="128:0.5,512:0.35,2048:0.15")
    parser.add_argument("--min-out", type=int, default=32)
    parser.add_argument("--max-out", type=int, default=128)
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--buckets", default="1,2,4,8,16")
    parser.add_argument("--long-prompt", type=int, default=2048,
                        help="prompts at least this long are batched at most --long-max-batch")
    parser.add_argument("--long-max-batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--packing", default="padded-vectorized")
    parser.add_argument("--output-csv", default="serving_sim.csv")
    parser.add_argument("--spot-check", type=int, default=8,
                        help="also run the first N requests of the rate-0.5 trace one at a "
                             "time (batch 1) and compare tokens with the reference implementation")
    parser.add_argument("--spot-check-only", action="store_true")
    return parser.parse_args()


def make_trace(args, rate, seed):
    rng = random.Random(seed)
    mix = [(int(p), float(w)) for p, w in (item.split(":") for item in args.prompt_mix.split(","))]
    lengths, weights = zip(*mix)
    t = 0.0
    trace = []
    for index in range(args.requests):
        t += rng.expovariate(rate)
        trace.append({
            "id": index,
            "arrival": t,
            "prompt_len": rng.choices(lengths, weights)[0],
            "out_len": rng.randint(args.min_out, args.max_out),
            "prompt_idx": rng.randrange(len(PROMPTS)),
        })
    return trace


class Server:
    """Static-cache runners (one per bucket x prompt length), optional CUDA graphs."""

    def __init__(self, model, tokenizer, use_graph, buckets, prompt_lens, max_out, cap):
        self.model, self.tokenizer, self.use_graph = model, tokenizer, use_graph
        self.buckets = buckets
        self.runners = {}
        self.setup_s = 0.0
        self.prompt_ids = {
            p: [exact_prompt_ids(tokenizer, text, p) for text in PROMPTS] for p in prompt_lens
        }
        start = time.perf_counter()
        for p in prompt_lens:
            for b in (b for b in buckets if b <= cap(p)):
                ids = torch.tensor(self.prompt_ids[p][:1] * b, dtype=torch.long, device="cuda:0")
                runner = GreedyStaticRunner(model, ids, max_out, tokenizer.eos_token_id)
                runner.run_steps = None
                # Warm-up (Triton compile, cache init) and capture, excluded from the clock.
                self._generate(runner, 4)
                if use_graph:
                    runner.capture()
                self.runners[(b, p)] = runner
        torch.cuda.synchronize()
        self.setup_s = time.perf_counter() - start

    def _generate(self, runner, steps):
        """Prefill plus steps-1 decode steps; returns (prefill_ms, [cumulative ms per token])."""
        runner.reset()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(steps + 1)]
        events[0].record()
        runner.prefill()
        events[1].record()
        for step in range(1, steps):
            if runner.graph is not None:
                runner.graph.replay()
            else:
                runner.decode_step()
            events[step + 1].record()
        torch.cuda.synchronize()
        cumulative = [events[0].elapsed_time(e) for e in events[1:]]
        return cumulative

    def run_batch(self, requests):
        p = requests[0]["prompt_len"]
        bucket = next(b for b in self.buckets if b >= len(requests))
        padded = requests + [requests[-1]] * (bucket - len(requests))
        runner = self.runners[(bucket, p)]
        ids = torch.tensor([self.prompt_ids[p][r["prompt_idx"]] for r in padded],
                           dtype=torch.long, device="cuda:0")
        runner.input_ids.copy_(ids)
        steps = max(r["out_len"] for r in requests)
        cumulative = self._generate(runner, steps)
        tokens = runner.tokens[:len(requests)].cpu()
        return cumulative, tokens, bucket


def simulate(server, trace, cap):
    pending = sorted(trace, key=lambda r: r["arrival"])
    queue, results = [], {}
    clock, index = 0.0, 0
    batches = []
    while index < len(pending) or queue:
        while index < len(pending) and pending[index]["arrival"] <= clock:
            queue.append(pending[index])
            index += 1
        if not queue:
            clock = pending[index]["arrival"]
            continue
        head = queue[0]
        batch = [r for r in queue if r["prompt_len"] == head["prompt_len"]][:cap(head["prompt_len"])]
        for r in batch:
            queue.remove(r)
        cumulative, tokens, bucket = server.run_batch(batch)
        start = clock
        for row, r in enumerate(batch):
            n = r["out_len"]
            first = start + cumulative[0] / 1000.0
            done = start + cumulative[n - 1] / 1000.0
            results[r["id"]] = {
                "ttft": first - r["arrival"],
                "tpot": (done - first) / max(n - 1, 1),
                "e2e": done - r["arrival"],
                "out_len": n,
                "tokens": tokens[row, :n].clone(),
            }
        clock = start + cumulative[-1] / 1000.0
        batches.append((len(batch), bucket, head["prompt_len"]))
    makespan = clock - min(r["arrival"] for r in trace)
    return results, makespan, batches


def pct(values, q):
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def main():
    args = parse_args()
    implementations = parse_implementations(args.implementations)
    if any(flag in label.split("+") for flag in ("xkv", "fkv", "dyn") for _, _, label, _ in implementations):
        raise ValueError("the serving simulation only runs the stock static cache (no +xkv/+dyn)")
    rates = [float(v) for v in args.rates.split(",")]
    buckets = [int(v) for v in args.buckets.split(",")]
    def cap(prompt_len):
        return min(args.max_batch, args.long_max_batch) if prompt_len >= args.long_prompt else args.max_batch

    prompt_lens = sorted({int(item.split(":")[0]) for item in args.prompt_mix.split(",")})
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0},
        low_cpu_mem_usage=True, local_files_only=True,
    )
    model.eval()
    default_experts = getattr(model.config, "_experts_implementation", "unknown")
    print(f"GPU {torch.cuda.get_device_name(0)}; torch {torch.__version__}; transformers "
          f"{transformers.__version__}; default experts {default_experts}", flush=True)
    print(f"Trace: {args.requests} requests per rate, prompt mix {args.prompt_mix}, output "
          f"{args.min_out}-{args.max_out} tokens, static batching max {args.max_batch}, "
          f"(prompts >= {args.long_prompt} at most {args.long_max_batch}), buckets {buckets}, "
          f"seed {args.seed}", flush=True)

    rows = []
    reference_tokens = {}
    spot_runs = []
    with torch.inference_mode():
        for name, use_graph, label, (execution, threshold) in implementations:
            originals = None
            if name in ("triton", "hybrid"):
                originals = patch_all_experts(
                    model, execution=execution or "adaptive-mix-fused", combine_mode="fp32",
                    packing=args.packing, block_m=32, block_n=128, block_k=64, num_warps=4,
                    adaptive_threshold=threshold or 16, validate_routes=False,
                )
                if name == "hybrid":
                    for experts, stock_forward in originals:
                        experts.forward = make_hybrid_forward(stock_forward, experts.forward, args.hybrid_max_rows)
            else:
                set_stock_experts(model, STOCK_IMPLEMENTATIONS[name] or default_experts)
            try:
                server = Server(model, tokenizer, use_graph, buckets, prompt_lens, args.max_out, cap)
                print(f"\n{label}: setup (cache allocation, warm-up, graph capture) "
                      f"{server.setup_s:.1f} s, excluded from latencies", flush=True)
                if args.spot_check:
                    trace = make_trace(args, rates[0], args.seed + int(rates[0] * 1000))
                    singles = {}
                    for r in trace[:args.spot_check]:
                        _, tokens, _ = server.run_batch([r])
                        singles[r["id"]] = tokens[0, :r["out_len"]].clone()
                    spot_runs.append((label, singles))
                    print(f"  spot check: first {len(singles)} requests run alone (batch 1) "
                          f"recorded", flush=True)
                for rate in ([] if args.spot_check_only else rates):
                    trace = make_trace(args, rate, args.seed + int(rate * 1000))
                    results, makespan, batches = simulate(server, trace, cap)
                    key = rate
                    mismatched = 0
                    if key not in reference_tokens:
                        reference_tokens[key] = {i: r["tokens"] for i, r in results.items()}
                    else:
                        mismatched = sum(
                            1 for i, r in results.items()
                            if not torch.equal(r["tokens"], reference_tokens[key][i])
                        )
                    ttft = [r["ttft"] for r in results.values()]
                    tpot = [r["tpot"] for r in results.values()]
                    e2e = [r["e2e"] for r in results.values()]
                    out_tokens = sum(r["out_len"] for r in results.values())
                    mean_batch = statistics.mean(b for b, _, _ in batches)
                    row = {
                        "implementation": label, "rate_rps": rate, "requests": len(results),
                        "batches": len(batches), "mean_batch": f"{mean_batch:.2f}",
                        "makespan_s": f"{makespan:.2f}",
                        "throughput_tok_s": f"{out_tokens / makespan:.1f}",
                        "requests_token_mismatch_vs_ref": mismatched,
                    }
                    for metric, values, scale in (("ttft_ms", ttft, 1000), ("tpot_ms", tpot, 1000),
                                                  ("e2e_s", e2e, 1)):
                        for q in (0.5, 0.95, 0.99):
                            row[f"{metric}_p{int(q * 100)}"] = f"{pct(values, q) * scale:.2f}"
                    rows.append(row)
                    print(
                        f"  rate {rate} req/s: batches {len(batches)} (mean size {mean_batch:.2f}); "
                        f"TTFT p50/p95/p99 {row['ttft_ms_p50']}/{row['ttft_ms_p95']}/{row['ttft_ms_p99']} ms; "
                        f"TPOT p50/p95/p99 {row['tpot_ms_p50']}/{row['tpot_ms_p95']}/{row['tpot_ms_p99']} ms; "
                        f"E2E p50/p95/p99 {row['e2e_s_p50']}/{row['e2e_s_p95']}/{row['e2e_s_p99']} s; "
                        f"throughput {row['throughput_tok_s']} tok/s; "
                        f"requests with tokens != reference: {mismatched}/{len(results)}",
                        flush=True,
                    )
            finally:
                for runner in getattr(locals().get("server"), "runners", {}).values():
                    runner.release()
                server = None
                if originals is not None:
                    restore_experts(originals)
                if default_experts != "unknown":
                    set_stock_experts(model, default_experts)
                torch.cuda.empty_cache()

    if spot_runs:
        trace = {r["id"]: r for r in make_trace(args, rates[0], args.seed + int(rates[0] * 1000))}
        print("\nSpot check (requests run alone at batch 1): pairwise identical requests", flush=True)
        for i, (label_a, a_runs) in enumerate(spot_runs):
            for label_b, b_runs in spot_runs[i + 1:]:
                diffs = []
                for rid, tokens in a_runs.items():
                    other = b_runs[rid]
                    if not torch.equal(tokens, other):
                        pos = int((tokens != other).nonzero()[0])
                        diffs.append(f"req {rid} (prompt {trace[rid]['prompt_len']}, "
                                     f"out {trace[rid]['out_len']}) first diff at token {pos}")
                print(f"  {label_a} vs {label_b}: {len(a_runs) - len(diffs)}/{len(a_runs)} identical"
                      + ("" if not diffs else "; " + "; ".join(diffs)), flush=True)
    if not rows:
        return
    with open(args.output_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
