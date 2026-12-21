"""Bitwise gate for the KV caches of moehotspot/kv_cache.py: whole-model logits vs stock.

Real Mixtral (or any model with --ours package), greedy generation, one pinned SDPA backend (the default choice is not
repeatable in decode, section 127). For every batch size, each configuration generates
the same prompts; the raw BF16 logits of every step (prefill and decode, whole
vocabulary) and the tokens are compared bit for bit with stock Transformers on its own
static cache, run eagerly:

  stock            repeated, the noise control: must match itself
  stock+xkv        only the cache changes
  stock+graph+xkv  the same, replayed from a CUDA graph
  ours+graph       our MoE kernels, stock cache
  ours+graph+xkv   our kernels and the expanded cache
  stock+fkv, ours+graph+fkv   the folded cache (same maths, other tensor shapes in SDPA, so
                   it may differ in the last bit; run it as its own gate with --configs)

Exit code 0 only if every configuration matches in every bit.

Run on a CUDA GPU:
  python moe_kv_exact_check.py --attn-backend efficient --batch-sizes 1,4,16,64 --json out.json
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import json
import os

import torch

from mixtral_batch_baseline import batch_prompts, exact_prompt_ids
from mixtral_cuda_graph_decode_benchmark import (
    GreedyStaticRunner, attention_backend, cache_kind, set_stock_experts,
)

CONFIGS = ("stock", "stock+xkv", "stock+graph+xkv", "ours+graph", "ours+graph+xkv")
FOLDED_CONFIGS = ("stock", "stock+fkv", "ours+graph+fkv")


class LogitRunner(GreedyStaticRunner):
    """GreedyStaticRunner that also keeps the raw lm_head output of every step."""

    def __init__(self, model, input_ids, new_tokens, cache):
        super().__init__(model, input_ids, new_tokens, None, cache=cache)
        head = model.lm_head
        self.logits = torch.zeros((new_tokens, input_ids.shape[0], head.out_features),
                                  dtype=head.weight.dtype, device=input_ids.device)
        self.hook = head.register_forward_hook(self._record)

    def _record(self, module, args, output):
        self.logits.index_copy_(0, self.step, output[:, -1:, :].transpose(0, 1))

    def reset(self):
        super().reset()
        self.step.zero_()
        self.logits.zero_()

    def release(self):
        self.hook.remove()
        super().release()


def generate(model, ids, new_tokens, config):
    """Returns (logits [steps, batch, vocab], tokens [batch, steps]) on the CPU."""
    runner = LogitRunner(model, ids, new_tokens, cache_kind(config))
    try:
        if "graph" in config.split("+"):
            runner.run()  # warm-up: Triton compilation must not happen during capture
            runner.capture()
        tokens = runner.run()[2]
        return runner.logits.cpu().clone(), tokens
    finally:
        runner.release()


def compare(reference, candidate):
    ref_logits, ref_tokens = reference
    logits, tokens = candidate
    bits = torch.int16 if logits.element_size() == 2 else torch.int32
    differs = ref_logits.view(bits) != logits.view(bits)
    steps = differs.flatten(1).any(1).nonzero().flatten()
    return {
        "exact": not bool(differs.any()) and torch.equal(ref_tokens, tokens),
        "logits_compared": differs.numel(),
        "logits_differ": int(differs.sum()),
        "first_step": int(steps[0]) if len(steps) else None,
        "max_abs": float((ref_logits.float() - logits.float()).abs().max()),
        "tokens_differ": int((ref_tokens != tokens).sum()),
    }


def check_batch(model, ids, new_tokens, patch_ours, restore, configs=CONFIGS):
    reference = generate(model, ids, new_tokens, "stock")
    assert bool(reference[0].any()), "the logit recorder saw nothing"
    results = {}
    for config in configs:
        patched = patch_ours(model, ids.shape[0]) if config.startswith("ours") else None
        try:
            results[config] = compare(reference, generate(model, ids, new_tokens, config))
        finally:
            if patched is not None:
                restore(patched)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1")
    parser.add_argument("--batch-sizes", default="1,4,16,64")
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--attn-backend", choices=("default", "efficient", "math"), default="efficient")
    parser.add_argument("--configs", default=",".join(CONFIGS),
                        help=f"for the folded cache: {','.join(FOLDED_CONFIGS)}")
    parser.add_argument("--ours", choices=("hybrid", "package"), default="hybrid",
                        help="how 'ours' is applied: Mixtral's hybrid@adaptive-all-fused/128 (section 107) "
                             "or moehotspot.patch(model), which works for any supported model")
    parser.add_argument("--json", required=True)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    if args.ours == "package":
        import moehotspot
        patch_ours, restore = (lambda model, batch: moehotspot.patch(model)), moehotspot.unpatch
    else:
        from moe_rl_study import patch_ours, restore
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True,
        local_files_only=True).eval()
    set_stock_experts(model, "grouped_mm")  # graph-safe stock experts for every configuration
    print(f"SDPA backend {args.attn_backend}, prompt {args.prompt_length}, "
          f"{args.new_tokens} new tokens", flush=True)

    output = {"args": vars(args), "results": {}}
    ok = True
    with torch.inference_mode(), attention_backend(args.attn_backend):
        for batch in (int(value) for value in args.batch_sizes.split(",")):
            ids = torch.tensor([exact_prompt_ids(tokenizer, prompt, args.prompt_length)
                                for prompt in batch_prompts(batch)], device="cuda")
            results = check_batch(model, ids, args.new_tokens, patch_ours, restore,
                                  args.configs.split(","))
            output["results"][batch] = results
            for config, r in results.items():
                ok &= r["exact"]
                print(f"batch {batch:4d}  {config:16s} exact={r['exact']}  "
                      f"{r['logits_differ']}/{r['logits_compared']} logits differ "
                      f"(max {r['max_abs']:.3g}, first step {r['first_step']}), "
                      f"{r['tokens_differ']} tokens differ", flush=True)
            with open(args.json, "w") as handle:
                json.dump(output, handle, indent=1)
    print(f"exact for all configurations: {ok}", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
