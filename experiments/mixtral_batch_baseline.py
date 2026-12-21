"""Batch-size sweep for real Mixtral inference with Hugging Face Transformers.

This is a model-level reference benchmark, not a test of the MoEHotspot Triton
kernels. It uses the checkpoint's original weights/router, greedy decoding,
fixed-length non-padded prompts, one full-length warm-up per batch, and repeated
end-to-end `generate()` timings.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse
import csv
import json
import os
import statistics
import time
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPTS = [
    "Explain how a mixture-of-experts language model routes each token to selected experts.",
    "Summarize why GPU inference systems use different kernels for small and large batches.",
    "Describe how a scheduler can batch requests while keeping response latency low.",
    "Explain the difference between prompt processing and autoregressive token generation.",
    "Give a concise overview of how a transformer uses attention and feed-forward layers.",
    "Describe how memory bandwidth can limit large language model inference performance.",
    "Explain why expert routing can create uneven workloads across the experts in one layer.",
    "Summarize how a key-value cache reduces repeated work during autoregressive decoding.",
    "Describe one advantage and one limitation of using grouped matrix multiplication for MoE.",
    "Explain how BF16 arithmetic affects memory use and numerical precision in inference.",
    "Give a short explanation of time to first token and inter-token latency for language models.",
    "Describe why benchmarking should separate model loading from steady-state generation.",
    "Explain what changes in an MoE layer when several user requests are decoded together.",
    "Summarize how GPU dispatch overhead can matter for a very small expert workload.",
    "Describe how a language model turns a user prompt into generated text one token at a time.",
    "Explain why identical model weights and prompts are useful in a controlled performance comparison.",
]
PROMPT_FILLER = (
    " Include concise background, a concrete example, practical tradeoffs, "
    "important limitations, and implications for a new reader."
)


def batch_prompts(batch_size):
    """PROMPTS for batches up to 16 (unchanged); larger batches add labelled variants."""
    return [
        PROMPTS[i] if i < len(PROMPTS)
        else f"Variant {i // len(PROMPTS)}: {PROMPTS[i % len(PROMPTS)]}"
        for i in range(batch_size)
    ]


def exact_prompt_ids(tokenizer, prompt, target_length):
    """Create a varied prompt with exactly target_length non-padding tokens."""
    expanded = prompt
    while True:
        token_ids = tokenizer(expanded, add_special_tokens=True)["input_ids"]
        if len(token_ids) >= target_length:
            return token_ids[:target_length]
        expanded += PROMPT_FILLER


def real_text_prompts(tokenizer, path, batch_size, target_length):
    """Prompts of real, non-repeating text: disjoint windows of GSM8K questions and answers.

    ``exact_prompt_ids`` pads with one repeated sentence, and from 512 tokens on the model
    only copies it. ``path`` is the GSM8K test.jsonl saved by tools/make_gsm8k_prompts.py.
    """
    with open(path) as handle:
        rows = [json.loads(line) for line in handle]
    text = "\n\n".join(f"Question: {row['question']}\nAnswer: {row['answer']}" for row in rows)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    # Each prompt starts with BOS if the model has one (Mixtral does, Qwen3 does not)
    bos = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    window = target_length - len(bos)
    if window < 1 or batch_size * window > len(ids):
        raise ValueError(f"{path} has {len(ids)} tokens; {batch_size} prompts of {target_length} need more")
    return [bos + ids[i * window:(i + 1) * window] for i in range(batch_size)]


def make_prompts(tokenizer, batch_size, target_length, real_text=""):
    """Token ids of every prompt: real text if a file is given, else the original filler prompts."""
    if real_text:
        return real_text_prompts(tokenizer, real_text, batch_size, target_length)
    return [exact_prompt_ids(tokenizer, prompt, target_length) for prompt in batch_prompts(batch_size)]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1",
    )
    parser.add_argument("--batch-sizes", default="1,4,8,12,16")
    parser.add_argument("--prompt-length", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output-csv", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    batch_sizes = [int(value) for value in args.batch_sizes.split(",")]
    if not batch_sizes or min(batch_sizes) < 1 or max(batch_sizes) > len(PROMPTS):
        raise ValueError(f"Batch sizes must be in 1..{len(PROMPTS)}")
    if args.prompt_length < 1 or args.new_tokens < 1 or args.repeats < 1:
        raise ValueError("Prompt length, output length, and repeats must be positive")

    output_csv = args.output_csv or (
        "mixtral_batch_baseline_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".csv"
    )

    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Model:", args.model, flush=True)
    print("Precision: BF16; decoding: greedy; implementation: Transformers", flush=True)
    print(
        f"Workloads: batches={batch_sizes}, prompt_tokens={args.prompt_length}, "
        f"new_tokens={args.new_tokens}, timed_repeats={args.repeats}",
        flush=True,
    )
    print("Loading tokenizer and model (startup is not timed)...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()
    print("Model loaded.", flush=True)

    rows = []
    with torch.inference_mode():
        for batch_size in batch_sizes:
            prompts = batch_prompts(batch_size)
            prompt_ids = [
                exact_prompt_ids(tokenizer, prompt, args.prompt_length)
                for prompt in prompts
            ]
            input_ids = torch.tensor(prompt_ids, dtype=torch.long, device="cuda:0")
            attention_mask = torch.ones_like(input_ids)
            valid_prompt_tokens = int(attention_mask.sum().item())
            inputs = {"input_ids": input_ids, "attention_mask": attention_mask}

            print(
                f"\n=== batch={batch_size}; prompt length={args.prompt_length}; "
                f"valid prompt tokens total={valid_prompt_tokens} ===",
                flush=True,
            )

            # Warm up the same full output length before collecting timings.
            model.generate(
                **inputs,
                max_new_tokens=args.new_tokens,
                min_new_tokens=args.new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            samples = []
            for repeat in range(1, args.repeats + 1):
                start = time.perf_counter()
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.new_tokens,
                    min_new_tokens=args.new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                samples.append(elapsed)
                print(f"Run {repeat}: {elapsed:.3f} s", flush=True)

            median_seconds = statistics.median(samples)
            output_token_count = batch_size * args.new_tokens
            throughput = output_token_count / median_seconds
            peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
            print(f"Median batch latency: {median_seconds:.3f} s", flush=True)
            print(f"Aggregate output throughput: {throughput:.2f} tokens/second", flush=True)
            print(f"Peak PyTorch GPU memory: {peak_gib:.2f} GiB", flush=True)

            rows.append(
                {
                    "batch_size": batch_size,
                    "prompt_tokens_per_request": args.prompt_length,
                    "valid_prompt_tokens_total": valid_prompt_tokens,
                    "new_tokens_per_request": args.new_tokens,
                    "repeats": args.repeats,
                    "run_seconds": ";".join(f"{sample:.6f}" for sample in samples),
                    "median_batch_latency_seconds": f"{median_seconds:.6f}",
                    "aggregate_output_tokens_per_second": f"{throughput:.6f}",
                    "peak_pytorch_gpu_memory_gib": f"{peak_gib:.6f}",
                }
            )

    with open(output_csv, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved CSV results to: {os.path.abspath(output_csv)}", flush=True)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires an allocated CUDA GPU.")
    main()
