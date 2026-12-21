"""Sampling with log-probs: speed of moehotspot.sample, and how well one forward pass reproduces each sampler's log-probs.

  time   `moehotspot.sample` with stock's arithmetic and with the invariant one (expert kernels on). Fixed: --new-tokens for
         every prompt of a batch, ends ignored. Rollouts: every prompt --samples times, up to --rollout-tokens, until its
         end-of-sequence id, --slots at a time. The time covers a whole call, recording the CUDA graph included.
         --refill also times rollouts where the next prompt takes the place of a finished sequence, as vLLM does it, and the
         same with --more-samples per prompt, where the last sequences matter less.
  agree  A trainer's one pass over the saved rollouts of any sampler (ours or moe_sample_vllm.py's), with stock's
         arithmetic and with the invariant one; adds both to the file.

Run on a CUDA GPU:
  python moe_sample_bench.py time --model ... --prompts logs/gsm8k_prompts.pt --out ours_r1 [--refill]
  python moe_sample_bench.py agree --model ... --files ours_r1_rollouts_invariant.pt vllm_r1_rollouts.pt
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import csv
import statistics
import time

import torch

import moehotspot
from moehotspot.generation import eos_ids

ARITHMETIC = ("stock", "invariant")


def load(args):
    from moe_invariant_check import load
    return load(args)


def use(model, arithmetic):
    """Stock, or the invariant forward together with the expert kernels."""
    moehotspot.unpatch(model)
    moehotspot.unpatch_invariant(model)
    if arithmetic == "invariant":
        moehotspot.patch_invariant(model)
        moehotspot.patch(model)


def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def batch_list(text):
    return [int(b) for b in text.split(",") if b]


def load_prompts(path, n):
    return [list(p) for p in torch.load(path, weights_only=False)["prompt_ids"]][:n]


def rollouts(model, prompts, slots, new_tokens, eos, generator, refill=False):
    """All prompts, `slots` at a time; tokens and log-probs of each up to its end. `refill`: the next prompt takes the place
    of a finished sequence; else every group of `slots` waits for its longest one."""
    tokens, logprobs, size = [], [], len(prompts) if refill else slots
    for at in range(0, len(prompts), size):
        batch = moehotspot.sample(model, prompts[at:at + size], new_tokens, eos, generator=generator, slots=slots if refill else None)
        for t, p, v in zip(batch["tokens"].cpu(), batch["logprobs"].cpu(), batch["valid"].cpu()):
            tokens.append(t[v])
            logprobs.append(p[v])
    return {"prompts": prompts, "tokens": tokens, "logprobs": logprobs}


def cmd_time(args):
    model = load(args)
    prompts, rows = load_prompts(args.prompts, max([args.slots, *args.batches])), []
    for arithmetic in args.arithmetic:
        use(model, arithmetic)
        generator = torch.Generator(device=model.device).manual_seed(0)

        def record(what, batch, run, name=f"ours-{arithmetic}", once=False):
            """One warm-up, then --repeats timed calls, or just one call; run() returns the number of sampled tokens."""
            if not once:
                run()
            seconds, rates = [], []
            for _ in range(1 if once else args.repeats):
                start = clock()
                count = run()
                seconds.append(clock() - start)
                rates.append(count / seconds[-1])
            rows.append({"sampler": name, "what": what, "batch": batch, "tokens_per_s": f"{statistics.median(rates):.2f}",
                         "seconds": f"{statistics.median(seconds):.4f}", "samples_s": ";".join(f"{s:.4f}" for s in seconds)})
            print(rows[-1], flush=True)

        for batch in args.batches:
            record("fixed", batch, lambda: moehotspot.sample(model, prompts[:batch], args.new_tokens, generator=generator)["tokens"].numel())
        kept = {}

        def all_rollouts(samples=args.samples, refill=False):
            kept.update(rollouts(model, prompts * samples, args.slots, args.rollout_tokens, eos_ids(model), generator, refill))
            return sum(map(len, kept["tokens"]))
        record("rollouts", args.slots, all_rollouts)
        torch.save({**kept, "sampler": f"ours-{arithmetic}"}, f"{args.out}_rollouts_{arithmetic}.pt")
        if args.refill:
            name = f"ours-{arithmetic}-refill"
            record("rollouts", args.slots, lambda: all_rollouts(refill=True), name)
            record("more rollouts", args.slots, lambda: all_rollouts(args.more_samples, refill=True), name, once=True)
            torch.save({**kept, "sampler": name}, f"{args.out}_rollouts_{arithmetic}_refill.pt")
    with open(f"{args.out}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.out}.csv")


@torch.no_grad()
def one_pass(model, saved, size):
    """Log-probs of saved rollouts from one forward pass per `size` sequences, in the form of `saved["logprobs"]`."""
    made = []
    for at in range(0, len(saved["tokens"]), size):
        prompts, tokens = saved["prompts"][at:at + size], saved["tokens"][at:at + size]
        width, longest = max(map(len, prompts)), max(map(len, tokens))
        batch = {"prompt_ids": torch.zeros(len(prompts), width, dtype=torch.long), "prompt_mask": torch.zeros(len(prompts), width, dtype=torch.long),
                 "tokens": torch.zeros(len(prompts), longest, dtype=torch.long), "valid": torch.zeros(len(prompts), longest, dtype=torch.bool)}
        for row, (p, t) in enumerate(zip(prompts, tokens)):
            batch["prompt_ids"][row, width - len(p):], batch["prompt_mask"][row, width - len(p):] = torch.tensor(p), 1
            batch["tokens"][row, :len(t)], batch["valid"][row, :len(t)] = t, True
        batch = {**{k: v.to(model.device) for k, v in batch.items()}, "temperature": 1.0}
        for row, t in zip(moehotspot.score(model, batch).cpu(), tokens):
            made.append(row[:len(t)].clone())
    return made


def cmd_agree(args):
    model = load(args)
    for arithmetic in ARITHMETIC:
        use(model, arithmetic)
        for path in args.files:
            saved = torch.load(path, weights_only=False)
            saved[f"one_pass_{arithmetic}"] = one_pass(model, saved, args.micro_batch)
            torch.save(saved, path)
            gap = (torch.cat(saved["logprobs"]) - torch.cat(saved[f"one_pass_{arithmetic}"])).abs()
            print(f"{path}: {saved['sampler']} against one pass, {arithmetic}: {int((gap != 0).sum())} of {len(gap)} tokens differ, "
                  f"mean {float(gap.double().mean()):.3g}, largest {float(gap.max()):.3g}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("time")
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True, help="prefix of the files written")
    p.add_argument("--batches", type=batch_list, default=[1, 16, 64, 128], help="of the fixed runs; may be empty")
    p.add_argument("--arithmetic", nargs="+", choices=ARITHMETIC, default=list(ARITHMETIC))
    p.add_argument("--new-tokens", type=int, default=256)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--refill", action="store_true")
    p.add_argument("--more-samples", type=int, default=8)
    p.add_argument("--slots", type=int, default=128)
    p.add_argument("--rollout-tokens", type=int, default=512)
    p = sub.add_parser("agree")
    p.add_argument("--model", required=True)
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--micro-batch", type=int, default=16)
    args = ap.parse_args()
    {"time": cmd_time, "agree": cmd_agree}[args.command](args)


if __name__ == "__main__":
    main()
