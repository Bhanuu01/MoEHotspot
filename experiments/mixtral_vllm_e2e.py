"""End-to-end reference: the vLLM engine on the same Mixtral prompts as our benchmark.

A different serving engine (its own attention, KV-cache paging, scheduler, CUDA
graphs and fused MoE kernel), shown as context next to the Transformers-based
results; vLLM is not bit-exact with Transformers.

Same prompts as mixtral_cuda_graph_decode_benchmark.py: the prompt token ids are read
from its --save-tokens files when present (so they are identical), else rebuilt with
the same helper. Greedy decoding, ignore_eos, prefix caching off.
  TTFT  = wall time of generate() with max_tokens=1 for the whole batch
  total = wall time of generate() with max_tokens=new_tokens
  TPOT  = (total - TTFT) / (new_tokens - 1)
Medians over --repeats timed runs after one warm-up per batch. Token agreement with
the stock-default tokens of the saved files: sequences identical over all new tokens,
and the mean position of the first differing token.

Run in the vLLM venv:
  python mixtral_vllm_e2e.py --prompt-length 128 --batch-sizes 1,2,4 --tokens-dir DIR
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse
import csv
import os
import statistics
import time

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",
                        default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1")
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--batch-sizes", default="1,2,4,8,16")
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tokens-dir", default="")
    parser.add_argument("--reference-label", default="stock-default")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--output-csv", default="vllm_e2e.csv")
    parser.add_argument("--moe-backend", default="auto",
                        help="vLLM MoE kernel backend (auto = vLLM's own choice; e.g. triton)")
    args = parser.parse_args()

    import vllm
    from vllm import LLM, SamplingParams

    batches = [int(b) for b in args.batch_sizes.split(",")]
    llm = LLM(model=args.model, dtype="bfloat16", seed=0,
              max_model_len=args.prompt_length + args.new_tokens + 16,
              max_num_seqs=max(max(batches), 16),
              gpu_memory_utilization=args.gpu_memory_utilization,
              enable_prefix_caching=False,
              **({} if args.moe_backend == "auto" else {"moe_backend": args.moe_backend}))
    print(f"vllm {vllm.__version__}, torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}",
          flush=True)
    first = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    full = SamplingParams(temperature=0.0, max_tokens=args.new_tokens,
                          min_tokens=args.new_tokens, ignore_eos=True)

    rows = []
    for batch in batches:
        ref = None
        path = os.path.join(args.tokens_dir, f"tokens_p{args.prompt_length}_b{batch}.pt") \
            if args.tokens_dir else ""
        if path and not os.path.exists(path):
            # Rebuilding would silently swap the saved (e.g. real-text) prompts for filler ones.
            raise SystemExit(f"--tokens-dir given but {path} is missing")
        if path:
            saved = torch.load(path, weights_only=False)
            prompt_ids = saved["prompt_ids"].tolist()
            ref = saved["tokens"].get(args.reference_label)
            source = "saved"
        else:
            from transformers import AutoTokenizer
            from mixtral_batch_baseline import batch_prompts, exact_prompt_ids
            tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
            prompt_ids = [exact_prompt_ids(tokenizer, p, args.prompt_length) for p in batch_prompts(batch)]
            source = "rebuilt"
        prompts = [{"prompt_token_ids": ids} for ids in prompt_ids]

        def timed(params):
            torch.cuda.synchronize()
            start = time.perf_counter()
            outputs = llm.generate(prompts, params, use_tqdm=False)
            torch.cuda.synchronize()
            return time.perf_counter() - start, outputs

        try:
            timed(first)
            timed(full)  # warm-up
            ttfts, totals, outputs = [], [], None
            for _ in range(args.repeats):
                ttfts.append(timed(first)[0])
                total, outputs = timed(full)
                totals.append(total)
        except Exception as error:
            print(f"batch {batch}: FAILED {type(error).__name__}: {error}", flush=True)
            rows.append({"batch": batch, "prompt_length": args.prompt_length,
                         "implementation": "vllm", "status": f"failed: {error}"})
            continue
        ttft = statistics.median(ttfts)
        total = statistics.median(totals)
        tpot = statistics.median((t - f) / (args.new_tokens - 1) for t, f in zip(totals, ttfts))
        tokens = torch.tensor([list(o.outputs[0].token_ids) for o in outputs])
        agree = first_diff = ""
        if ref is not None and ref.shape == tokens.shape:
            same = (ref == tokens)
            agree = f"{int(same.all(dim=1).sum())}/{tokens.shape[0]}"
            diffs = [int((~row).nonzero()[0]) if (~row).any() else tokens.shape[1] for row in same]
            first_diff = f"{statistics.mean(diffs):.1f}"
        print(f"p{args.prompt_length} b{batch}: TTFT {ttft * 1e3:.2f} ms, TPOT {tpot * 1e3:.3f} ms, "
              f"total {total:.4f} s (prompts {source}); sequences identical to "
              f"{args.reference_label}: {agree or 'n/a'}, mean first differing position "
              f"{first_diff or 'n/a'} of {args.new_tokens}", flush=True)
        rows.append({"batch": batch, "prompt_length": args.prompt_length, "implementation": "vllm",
                     "status": "ok", "ttft_ms": f"{ttft * 1e3:.3f}", "tpot_ms": f"{tpot * 1e3:.4f}",
                     "total_s": f"{total:.5f}", "new_tokens": args.new_tokens,
                     "repeats": args.repeats, "prompts": source, "sequences_identical": agree,
                     "mean_first_diff": first_diff, "vllm": vllm.__version__,
                     "moe_backend": args.moe_backend,
                     "ttft_samples_ms": ";".join(f"{v * 1e3:.3f}" for v in ttfts),
                     "total_samples_s": ";".join(f"{v:.5f}" for v in totals)})
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "batch", k))
    with open(args.output_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
