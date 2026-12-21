"""The vLLM side of moe_sample_bench.py: the same prompts and measurements, in vLLM's own environment.

Run once as is and once with VLLM_BATCH_INVARIANT=1 (vLLM's batch-invariant mode, read when vllm is imported). Fixed runs are
timed with the sampled tokens' log-probs, as RL needs them, and without. The rollouts are then scored again by vLLM itself in
one pass (prompt_logprobs), which shows whether vLLM agrees with itself. --more-samples N adds one timed call with N samples
per prompt, the counterpart of moe_sample_bench.py --refill.

  python moe_sample_vllm.py --model ... --prompts logs/gsm8k_prompts.pt --out vllm_r1
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import csv
import itertools
import statistics
import time

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True, help="prefix of the files written")
    ap.add_argument("--batches", type=lambda s: [int(b) for b in s.split(",") if b], default=[1, 16, 64, 128], help="may be empty")
    ap.add_argument("--new-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--more-samples", type=int, default=0)
    ap.add_argument("--slots", type=int, default=128)
    ap.add_argument("--rollout-tokens", type=int, default=512)
    args = ap.parse_args()
    import vllm
    import vllm.envs as envs
    from vllm import LLM, SamplingParams
    name = "vllm-batch-invariant" if envs.VLLM_BATCH_INVARIANT else "vllm"
    prompts = [list(p) for p in torch.load(args.prompts, weights_only=False)["prompt_ids"]][:max([args.slots, *args.batches])]
    llm = LLM(model=args.model, dtype="bfloat16", seed=0, max_model_len=max(map(len, prompts)) + args.rollout_tokens + 16,
              max_num_seqs=args.slots, gpu_memory_utilization=0.85, enable_prefix_caching=False)
    print(f"vllm {vllm.__version__}, {name}, logprobs mode {getattr(llm.llm_engine.model_config, 'logprobs_mode', 'unknown')}", flush=True)
    seeds, rows = itertools.count(), []

    def generate(which, **params):
        requests = [{"prompt_token_ids": list(p)} for p in which]
        return llm.generate(requests, [SamplingParams(temperature=1.0, seed=next(seeds), **params) for _ in which], use_tqdm=False)

    def record(what, batch, run, once=False):
        if not once:
            run()
        seconds, rates = [], []
        for _ in range(1 if once else args.repeats):
            start = time.perf_counter()
            made = run()
            seconds.append(time.perf_counter() - start)
            rates.append(sum(len(o.outputs[0].token_ids) for o in made) / seconds[-1])
        rows.append({"sampler": name, "what": what, "batch": batch, "tokens_per_s": f"{statistics.median(rates):.2f}",
                     "seconds": f"{statistics.median(seconds):.4f}", "samples_s": ";".join(f"{s:.4f}" for s in seconds)})
        print(rows[-1], flush=True)
        return made

    fixed = dict(max_tokens=args.new_tokens, min_tokens=args.new_tokens, ignore_eos=True)
    for batch in args.batches:
        record("fixed", batch, lambda: generate(prompts[:batch], logprobs=0, **fixed))
        record("fixed, tokens only", batch, lambda: generate(prompts[:batch], **fixed))
    everything = prompts * args.samples
    made = record("rollouts", args.slots, lambda: generate(everything, logprobs=0, max_tokens=args.rollout_tokens))
    if args.more_samples:
        record("more rollouts", args.slots, lambda: generate(prompts * args.more_samples, logprobs=0, max_tokens=args.rollout_tokens), once=True)
    tokens = [list(o.outputs[0].token_ids) for o in made]
    logprobs = [torch.tensor([o.outputs[0].logprobs[i][t].logprob for i, t in enumerate(ts)]) for o, ts in zip(made, tokens)]
    # vLLM's own one pass over prompt and answer; the last token is in it only as a target
    again = []
    for at in range(0, len(everything), 16):
        whole = [list(p) + t for p, t in zip(everything[at:at + 16], tokens[at:at + 16])]
        for o, p, t in zip(generate(whole, max_tokens=1, prompt_logprobs=0), everything[at:at + 16], tokens[at:at + 16]):
            again.append(torch.tensor([o.prompt_logprobs[len(p) + i][token].logprob for i, token in enumerate(t)]))
    gap = (torch.cat(logprobs) - torch.cat(again)).abs()
    print(f"{name} against its own one pass: {int((gap != 0).sum())} of {len(gap)} tokens differ, mean {float(gap.double().mean()):.3g}, "
          f"largest {float(gap.max()):.3g}", flush=True)
    torch.save({"prompts": everything, "tokens": [torch.tensor(t) for t in tokens], "logprobs": logprobs, "one_pass_own": again,
                "sampler": name, "vllm": vllm.__version__}, f"{args.out}_rollouts.pt")
    with open(f"{args.out}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.out}.csv")


if __name__ == "__main__":
    main()
