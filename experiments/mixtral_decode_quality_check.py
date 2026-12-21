"""Teacher-forced quality check of the hybrid Triton decode path against stock.

For each of the 16 fixed prompts (PROMPTS plus filler, --total-length tokens),
the first ``total_length - decode_tokens`` tokens are prefilled and the rest are
fed one token at a time through the KV cache (teacher forcing), so every
decode step runs the expert path being tested on exactly the same text.

Three passes over identical inputs:
  A  stock (reference)
  B  stock again (noise floor: BF16 nondeterminism of the reference itself)
  C  hybrid: stock experts for prefill, Triton experts for decode calls

Reported per pass: mean next-token NLL and perplexity over the decode
positions; versus A: top-1 agreement, mean and max KL(A || X) of the
next-token distributions, and max absolute logit difference.

Run on a CUDA GPU:  python mixtral_decode_quality_check.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse
import math
import os

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from mixtral_batch_baseline import PROMPTS, exact_prompt_ids
from mixtral_cuda_graph_decode_benchmark import make_hybrid_forward
from mixtral_triton_generation_benchmark import patch_all_experts, restore_experts


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1",
    )
    parser.add_argument("--total-length", type=int, default=512)
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--execution", default="adaptive-gs")
    parser.add_argument("--adaptive-threshold", type=int, default=16)
    parser.add_argument("--packing", default="padded-vectorized")
    parser.add_argument("--block-m", type=int, default=32)
    parser.add_argument("--block-n", type=int, default=128)
    parser.add_argument("--block-k", type=int, default=64)
    parser.add_argument("--num-warps", type=int, default=4)
    parser.add_argument("--hybrid-max-rows", type=int, default=128)  # 64 before section 102
    parser.add_argument("--hybrid-prefill-max-rows", type=int, default=64)
    return parser.parse_args()


def teacher_forced_logits(model, ids, decode_tokens):
    """Return FP32 logits [batch, decode_tokens, vocab] predicting ids[:, -decode_tokens:]."""
    prefix = ids.shape[1] - decode_tokens
    out = model(input_ids=ids[:, :prefix], use_cache=True)
    cache = out.past_key_values
    steps = [out.logits[:, -1, :].float()]
    for position in range(prefix, ids.shape[1] - 1):
        out = model(
            input_ids=ids[:, position:position + 1],
            past_key_values=cache,
            use_cache=True,
        )
        cache = out.past_key_values
        steps.append(out.logits[:, -1, :].float())
    return torch.stack(steps, dim=1)


def main():
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0},
        low_cpu_mem_usage=True, local_files_only=True,
    )
    model.eval()
    print(f"Prompts: {len(PROMPTS)}, length {args.total_length}, teacher-forced decode "
          f"tokens {args.decode_tokens}, batch {args.batch_size}; Triton execution "
          f"{args.execution} (threshold {args.adaptive_threshold}), hybrid max rows "
          f"{args.hybrid_max_rows}", flush=True)

    all_ids = torch.tensor(
        [exact_prompt_ids(tokenizer, p, args.total_length) for p in PROMPTS],
        dtype=torch.long, device="cuda:0",
    )
    targets = all_ids[:, -args.decode_tokens:]

    def run_pass(hybrid):
        originals = None
        if hybrid:
            originals = patch_all_experts(
                model, execution=args.execution, combine_mode="fp32",
                packing=args.packing, block_m=args.block_m, block_n=args.block_n,
                block_k=args.block_k, num_warps=args.num_warps,
                adaptive_threshold=args.adaptive_threshold, validate_routes=False,
            )
            for experts, stock_forward in originals:
                experts.forward = make_hybrid_forward(
                    stock_forward, experts.forward, args.hybrid_max_rows,
                    args.hybrid_prefill_max_rows or None, args.batch_size,
                )
        try:
            chunks = []
            with torch.inference_mode():
                for start in range(0, all_ids.shape[0], args.batch_size):
                    chunks.append(teacher_forced_logits(
                        model, all_ids[start:start + args.batch_size], args.decode_tokens
                    ))
            return torch.cat(chunks)
        finally:
            if originals is not None:
                restore_experts(originals)

    logits = {"A stock": run_pass(False), "B stock repeat": run_pass(False),
              "C hybrid": run_pass(True)}
    reference = logits["A stock"]
    ref_logp = F.log_softmax(reference, dim=-1)
    for name, value in logits.items():
        logp = F.log_softmax(value, dim=-1)
        nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        mean_nll = float(nll.mean())
        line = f"{name}: mean NLL {mean_nll:.6f}, perplexity {math.exp(mean_nll):.4f}"
        if value is not reference:
            kl = (ref_logp.exp() * (ref_logp - logp)).sum(-1)
            top1 = float((value.argmax(-1) == reference.argmax(-1)).float().mean())
            line += (
                f"; vs A: top-1 agreement {top1 * 100:.2f}%, mean KL {float(kl.mean()):.3e}, "
                f"max KL {float(kl.max()):.3e}, max |logit diff| "
                f"{float((value - reference).abs().max()):.4f}, NLL diff "
                f"{float((nll - (-ref_logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1))).mean()):+.3e}"
            )
        print(line, flush=True)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("Requires a CUDA GPU.")
    main()
