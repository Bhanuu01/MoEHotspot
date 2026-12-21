"""Does choosing the experts from FP32 router logits remove routing flips, and what does it cost in accuracy?

Qwen3's router logits are BF16, and in 11.8% of its decisions the last chosen and the first rejected expert
have the same logit (log section 137): the order of the experts then decides. This script compares stock's router with
moe_mismatch_components.fp32_router.

  accuracy  Greedy answers to the GSM8K test questions: stock, fp32, and stock in batches of another size, which
            changes nothing but rounding and so shows how many answers flip for no reason. Attention pinned.
  report    The two routers' breakdowns (moe_mismatch_components.py components, the same tokens) side by side,
            paired by sequence, and the accuracies.

Usage: python moe_router_ties.py accuracy --model DIR --test test.jsonl --out accuracy.json
       python moe_router_ties.py report --stock stock.pt --fp32 fp32.pt --accuracy accuracy.json --out ties.md
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import json
import os
import sys
import time

import torch


def ties(logits, k):
    """Where the k-th and the next largest router logit are equal: the choice is left to the order of the experts."""
    top = logits.float().topk(k + 1, dim=-1).values
    return top[..., k - 1] == top[..., k]


@torch.no_grad()
def cmd_accuracy(args):
    import moe_grpo as grpo
    import moe_mismatch_components as mismatch
    from moehotspot.generation import eos_ids
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True).eval()
    grpo.prepare(model, "stock")  # pins the attention
    task, eos, result = grpo.Gsm8k(tokenizer, grpo.load_problems(args.test)), set(eos_ids(model)), {}
    count = min(args.questions, len(task))
    for name, size in (("stock", args.batch), ("stock, other batches", args.batch * 3 // 4), ("fp32", args.batch)):
        if name == "fp32":
            mismatch.fp32_router(model)
        routes, right, answers, start = grpo.Routes(model), [], [], time.time()
        for first in range(0, count, size):
            which = list(range(first, min(first + size, count)))
            batch = grpo.sample(model, routes, [task.prompt(q) for q in which], args.new_tokens, eos)
            right += [int(r) for r in grpo.rewards_of(task, which, batch)]
            answers += [t[v].tolist() for t, v in zip(batch["tokens"].cpu(), batch["valid"].cpu())]
        for handle in routes.handles:
            handle.remove()
        result[name] = {"batch": size, "right": right, "answers": answers}
        print(f"{name}: {sum(right)} of {count} right, {time.time() - start:.0f} s", flush=True)
        json.dump({"model": args.model, "new_tokens": args.new_tokens, "runs": result}, open(args.out, "w"))


def compare(stock, fp32, k):
    """The numbers of the report. ``stock``, ``fp32``: Study objects of tools/mismatch_report.py on the same tokens."""
    assert torch.equal(stock.data["tokens"], fp32.data["tokens"]), "the two breakdowns are of other tokens"
    out = {"routers": {}, "mismatch_ratio": stock.ratio(fp32.difference("none").sum(1), stock.difference("none").sum(1))}
    rows = stock.mask[:, None, :-1]
    for name, study in (("stock", stock), ("fp32", fp32)):
        s, data = study.summary("none"), study.data
        flips = data["results"]["none"]["flips"] & rows
        tied = {p: ties(data["router_logits"][p], k) & rows for p in ("T1", "T2")}
        total = int(rows.sum()) * flips.shape[1]
        signed = study.signed("none")[study.mask]
        out["routers"][name] = {
            "flips": s["flips"], "mean": s["mean"], "equal": s["equal"], "ties": int(tied["T2"].sum()) / total,
            "flips_with_a_tie": int((flips & (tied["T1"] | tied["T2"])).sum()) / max(int(flips.sum()), 1),
            "outside": float(((signed.exp() - 1).abs() > 0.2).double().mean()),
            "replay_ratio": study.relative("T1-replay"), "dense_norm_closed": study.summary("dense+norm")["closed"],
            "everything_closed": study.summary("attn+dense+router+experts+norm")["closed"], "prompts": s["prompts"]}
    moved = ((fp32.t2 - stock.t2).abs() * stock.mask).sum(1)
    out["fp32_decode_against_stock_decode"] = stock.ratio(moved, stock.mask.double().sum(1))
    return out


def accuracy_rows(runs):
    """Each run against stock: accuracy, answers with other tokens, questions won and lost."""
    base = runs["stock"]
    for name, run in runs.items():
        pairs = list(zip(run["right"], base["right"]))
        yield name, {"batch": run["batch"], "right": sum(run["right"]), "questions": len(run["right"]),
                     "other_tokens": sum(a != b for a, b in zip(run["answers"], base["answers"])),
                     "won": sum(a > b for a, b in pairs), "lost": sum(a < b for a, b in pairs)}


def cmd_report(args):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
    from mismatch_report import Study, interval
    data = compare(Study(args.stock), Study(args.fp32), args.k)
    data["accuracy"] = dict(accuracy_rows(json.load(open(args.accuracy))["runs"])) if args.accuracy else {}
    out = ["### Experts chosen from BF16 or FP32 router logits", "",
           "One pass against decoding on the same tokens, up to the first EOS. Intervals: 95% bootstrap over prompts.", "",
           "| router | expert choices that differ % | mean abs log-prob difference | ratio outside 0.8-1.2 % | decisions with a tie % | "
           "flips with a tie % | gap left with replayed choices | equal with dense layers and norms switched | with everything switched |",
           "|---|---|---|---|---|---|---|---|---|"]
    for name, r in data["routers"].items():
        out.append(f"| {name} | {interval(r['flips'], 100)} | {interval(r['mean'], kind='e')} | {100 * r['outside']:.2f} | "
                   f"{100 * r['ties']:.2f} | {100 * r['flips_with_a_tie']:.1f} | {interval(r['replay_ratio'])}x | "
                   f"{r['dense_norm_closed']}/{r['prompts']} | {r['everything_closed']}/{r['prompts']} |")
    out += ["", f"Log-prob difference with the FP32 router, relative to stock's: {interval(data['mismatch_ratio'])}x.",
            f"Decoding with the FP32 router against stock's decoding: {interval(data['fp32_decode_against_stock_decode'], kind='e')}.", ""]
    if data["accuracy"]:
        out += ["| greedy answers | batch | right | answers with other tokens than stock | questions won / lost against stock |", "|---|---|---|---|---|"]
        out += [f"| {n} | {a['batch']} | {a['right']} of {a['questions']} ({100 * a['right'] / a['questions']:.2f}%) | {a['other_tokens']} | "
                f"{a['won']} / {a['lost']} |" for n, a in data["accuracy"].items()]
    open(args.out, "w").write("\n".join(out) + "\n")
    json.dump(data, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1)
    print("\n".join(out))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("accuracy")
    a.add_argument("--model", required=True)
    a.add_argument("--test", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--questions", type=int, default=10**9)
    a.add_argument("--batch", type=int, default=128)
    a.add_argument("--new-tokens", type=int, default=512)
    r = sub.add_parser("report")
    r.add_argument("--stock", required=True)
    r.add_argument("--fp32", required=True)
    r.add_argument("--accuracy")
    r.add_argument("--k", type=int, default=8, help="experts per token")
    r.add_argument("--out", required=True)
    args = p.parse_args()
    {"accuracy": cmd_accuracy, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
