"""Before step 17 of docs/results_checklist.md (training with longer answers): which instruction, and what fits in memory?

With the instruction of the earlier runs an answer to a GSM8K question has about 115 tokens and almost every answer ends
before 256, so a higher limit alone changes nothing.

  lengths   one answer to each of --questions training questions with every instruction below, up to --new-tokens tokens.
            The rule, fixed before the run: among the instructions with which at least 80% of the answers end and at least half
            as many are right as with the first one, the one with the longest mean answer, if that is at least twice the first
            one's. Writes lengths.json, lengths.md and instruction.txt; exit code 1 if no instruction qualifies.
  memory    two whole training steps of one arm on the 16 longest prompts, without an end of sequence, so that every answer
            has --new-tokens tokens. Exit code 1 if the GPU's memory is not enough.

Usage: python moe_answer_length.py lengths --model DIR --train train.jsonl --out DIR
       python moe_answer_length.py memory --model DIR --train train.jsonl --arm invariant --micro-batch 4 --instruction "$(cat instruction.txt)"
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import json
import os
import sys

import torch

import moe_grpo as grpo

END = " End your answer with one line: #### <number>"
INSTRUCTIONS = (
    grpo.INSTRUCTION,
    "\nExplain the solution in detail to a beginner: first list what is given and what is asked, then do every calculation in its own step "
    "and say in full sentences why it is done." + END,
    "\nSolve the problem step by step with full explanations. Then solve it a second time in a different way and compare the two results." + END,
    "\nWrite a long and detailed solution of at least 400 words: restate the problem in your own words, plan the solution, carry out every step "
    "with an explanation, and check the result by working backwards." + END,
    "\nThink aloud and at length before you answer. Go through the problem sentence by sentence and write down what each one means, compute "
    "step by step, then check every step again and correct any mistake." + END,
)


def choose(rows):
    """Index of the instruction the rule takes, or None. ``rows``: one {"length", "ended", "right"} per instruction, the current first."""
    first = rows[0]
    allowed = [i for i, r in enumerate(rows) if r["ended"] >= 0.8 and r["right"] >= first["right"] / 2 and r["length"] >= 2 * first["length"]]
    return max(allowed, key=lambda i: rows[i]["length"], default=None)


@torch.no_grad()
def lengths(args, tokenizer, model):
    from moehotspot.generation import eos_ids
    grpo.prepare(model, "stock")
    routes, eos, problems, rows = grpo.Routes(model), set(eos_ids(model)), grpo.load_problems(args.train), []
    which = grpo.questions(len(problems), 0, args.questions, seed=1)
    for instruction in INSTRUCTIONS:
        task, made, right, ended = grpo.Gsm8k(tokenizer, problems, instruction), [], [], []
        for part in grpo.slices(0, len(which), 128):
            noise = torch.Generator(device=model.device).manual_seed(part.start)
            batch = grpo.sample(model, routes, [task.prompt(q) for q in which[part]], args.new_tokens, eos, noise)
            made += batch["valid"].sum(1).tolist()
            ended += batch["ended"].tolist()
            right += grpo.rewards_of(task, which[part], batch)
        longest = max(len(task.prompt(q)) for q in which)
        rows.append({"instruction": instruction, "length": sum(made) / len(made), "ended": sum(ended) / len(ended), "right": sum(right) / len(right),
                     "above_256": sum(n > 256 for n in made) / len(made), "longest_prompt": longest})
        print(json.dumps(rows[-1]), flush=True)
    chosen = choose(rows)
    json.dump({"questions": len(which), "new_tokens": args.new_tokens, "chosen": chosen, "rows": rows}, open(os.path.join(args.out, "lengths.json"), "w"), indent=1)
    table = ["| instruction | mean tokens | above 256 | ended | right | taken |", "|---|---|---|---|---|---|"]
    table += [f"| {r['instruction'].strip()} | {r['length']:.0f} | {r['above_256']:.1%} | {r['ended']:.1%} | {r['right']:.1%} | {'yes' if i == chosen else ''} |"
              for i, r in enumerate(rows)]
    open(os.path.join(args.out, "lengths.md"), "w").write("\n".join(table) + "\n")
    print("\n".join(table))
    if chosen is None:
        sys.exit("no instruction gives answers twice as long that still end and are right often enough")
    open(os.path.join(args.out, "instruction.txt"), "w").write(INSTRUCTIONS[chosen])


def memory(args, tokenizer, model):
    given = ["--model", args.model, "--train", args.train, "--test", "-", "--out", "-", "--arm", args.arm, "--instruction", args.instruction,
             "--new-tokens", str(args.new_tokens), "--micro-batch", str(args.micro_batch)]
    settings, problems = grpo.arguments(given), grpo.load_problems(args.train)
    task = grpo.Gsm8k(tokenizer, problems, args.instruction)
    task.problems = [problems[i] for i in sorted(range(len(problems)), key=lambda i: len(task.prompt(i)))[-settings.questions:]]
    grpo.prepare(model, args.arm)
    routes, optimiser = grpo.Routes(model), grpo.MasterAdamW(model, settings.lr)
    try:
        for step in range(2):
            line, _ = grpo.train_step(model, routes, optimiser, task, settings, step, set())
            assert line["length"] == args.new_tokens, "an answer ended"
    except torch.cuda.OutOfMemoryError as error:
        sys.exit(f"{args.arm}, {args.micro_batch} sequences per backward pass: not enough memory. {str(error)[:200]}")
    print(f"{args.arm}, {args.micro_batch} sequences per backward pass: fits, peak {line['peak_gib']:.1f} GiB, longest prompt "
          f"{max(len(task.prompt(i)) for i in range(len(task)))}, sampling {line['sample_s']:.1f} s, training {line['train_s']:.1f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("lengths", "memory"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--train", required=True)
        p.add_argument("--new-tokens", type=int, default=1024)
    sub.choices["lengths"].add_argument("--questions", type=int, default=512)
    sub.choices["lengths"].add_argument("--out", required=True)
    sub.choices["memory"].add_argument("--arm", choices=("stock", "invariant"), required=True)
    sub.choices["memory"].add_argument("--micro-batch", type=int, required=True)
    sub.choices["memory"].add_argument("--instruction", required=True)
    args = ap.parse_args()
    {"lengths": lengths, "memory": memory}[args.command](args, *grpo.load(args.model))


if __name__ == "__main__":
    main()
