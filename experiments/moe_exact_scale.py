"""Do sampler and trainer agree in every bit at scale? Continuous batching against one pass, about a million tokens.

Sampler: token by token at temperature 1, up to --slots sequences at a time. A finished sequence leaves and a waiting one
joins, so a sequence's company, its row and its left padding change while it is being written. Trainer: the finished
sequences in shuffled, padded batches, one forward pass. Compared for every sampled token: its FP32 log-prob, a 64-bit
hash of all output logits it was drawn from, and for every position, prompt included, a 64-bit hash of the router logits
of all layers. A difference of one bit changes a hash except with probability of about 2^-63.

Both sides use `patch_invariant`; the sampler also has the moehotspot expert kernels and the trainer stock's experts, so
the two are compared as well. --control runs the same on stock, where differences must be found.

Work is done in rounds of (text, seed). A finished round is a line of --out, and is skipped when the job runs again.

Run on a CUDA GPU:
  python moe_exact_scale.py --model ... --text gsm8k=logs/gsm8k_test.jsonl --text humaneval=... --tokens 350000 --out scale.jsonl
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import collections
import contextlib
import json
import os
import random
import time

import torch
import torch.nn.functional as F

import moehotspot
from moehotspot import invariant
from moehotspot.generation import eos_ids

INSTRUCTIONS = {"gsm8k": "{}\nSolve the problem step by step.", "humaneval": "Complete this Python function.\n\n{}",
                "cnndm": "Summarize this article in a few sentences.\n\n{}"}
ADMIT_EVERY = 8  # steps between two admissions, as joining copies the KV cache


# ---------------------------------------------------------------- fingerprints
class Hasher:
    """64-bit hashes of rows: the bits of each element times a fixed odd number, added up modulo 2^64."""

    def __init__(self, device, width=1 << 18, seed=0):
        rng = torch.Generator().manual_seed(seed)
        self.factors = (torch.randint(-(1 << 62), 1 << 62, (width,), generator=rng) * 2 + 1).to(device)

    def rows(self, x, salt=0):
        integer = {2: torch.int16, 4: torch.int32}[x.element_size()]
        return (x.contiguous().view(integer).long() * self.factors[salt:salt + x.shape[-1]]).sum(-1)


class Routers:
    """One hash per position over the router logits of every layer, in the order of the rows of a forward."""

    def __init__(self, model, hasher):
        gates = [m for m in model.modules() if hasattr(m, "top_k") and hasattr(m, "weight")]
        if not gates:
            raise ValueError(f"{type(model).__name__} has no routers")
        self.total = None
        self.handles = [g.register_forward_hook(self._hook(i, hasher)) for i, g in enumerate(gates)]

    def _hook(self, layer, hasher):
        def hook(module, args, out):
            mine = hasher.rows(out[0], salt=layer * 256)
            self.total = mine if self.total is None else self.total + mine
        return hook

    def take(self):
        total, self.total = self.total, None
        return total

    def remove(self):
        for handle in self.handles:
            handle.remove()


# ---------------------------------------------------------------- sampler
def left_pad(sequences, device):
    width = max(len(s) for s in sequences)
    ids, mask = torch.zeros(len(sequences), width, dtype=torch.long), torch.zeros(len(sequences), width, dtype=torch.long)
    for row, s in enumerate(sequences):
        ids[row, width - len(s):], mask[row, width - len(s):] = s, 1
    return ids.to(device), mask.to(device)


def positions_of(mask):
    return (mask.cumsum(1) - 1).clamp_min(0)


def join(config, old, keep, new, width):
    """A cache with rows `keep` of `old` (or None), then all rows of `new` (or None), right-aligned to `width` columns."""
    from transformers import DynamicCache
    made = DynamicCache(config=config)
    for i in range(len((old or new).layers)):
        parts = []
        for cache, rows in ((old, keep), (new, None)):
            if cache is None or rows is not None and not len(rows):
                continue
            pair = []
            for x in (cache.layers[i].keys, cache.layers[i].values):
                x = x if rows is None else x[rows]
                x = x[:, :, max(0, x.shape[2] - width):]
                pair.append(F.pad(x, (0, 0, width - x.shape[2], 0)))
            parts.append(pair)
            cache.layers[i].keys = cache.layers[i].values = None  # one layer at a time, not two whole caches
        made.update(torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]), i)
    return made


@torch.inference_mode()
def sample(model, routers, hasher, prompts, slots, new_tokens, eos, generator, budget=16384):
    """Continuous batching. Returns one dict per prompt (tokens, logp, logits, router) and statistics of the company.

    At most `budget` positions, padding included, join at a time, and at least one sequence.
    """
    device = model.device
    stop = torch.tensor(sorted(eos), dtype=torch.long, device=device)
    waiting = collections.deque(range(len(prompts)))
    found = [None] * len(prompts)
    rows, cache, mask, last = [], None, None, None  # rows: the state of each running sequence
    stats = collections.Counter()

    def take(logits, batch):
        """Draw one token per row of `batch` and note what it was drawn from."""
        wide = logits.float()
        noise = torch.empty_like(wide).uniform_(generator=generator).clamp(1e-20, 1 - 1e-7)
        token = (F.log_softmax(wide, -1) - torch.log(-torch.log(noise))).argmax(-1)
        logp = F.log_softmax(wide, -1).gather(-1, token[:, None])[:, 0]
        notes = torch.stack([token, hasher.rows(logits), torch.isin(token, stop).long()]).cpu()
        for r, t, h, e, p in zip(batch, *notes.tolist(), logp.cpu()):
            if not r["done"]:
                r["tokens"].append(t)
                r["logits"].append(h)
                r["logp"].append(p)
                r["done"] = bool(e) or len(r["tokens"]) == new_tokens
        return token

    step = 0
    while waiting or rows:
        if step % ADMIT_EVERY == 0 or not rows or all(r["done"] for r in rows):
            keep = [i for i, r in enumerate(rows) if not r["done"]]
            for r in rows:
                if r["done"]:
                    found[r["prompt"]] = {"tokens": torch.tensor(r["tokens"]), "logp": torch.stack(r["logp"]),
                                          "logits": torch.tensor(r["logits"]), "router": torch.cat(r["router"])[:r["size"] + len(r["tokens"]) - 1]}
            joined, widest = [], 0
            while waiting and len(keep) + len(joined) < slots:
                widest = max(widest, len(prompts[waiting[0]]))
                if joined and widest * (len(joined) + 1) > budget:
                    break
                joined.append(waiting.popleft())
            stats["leaves"] += len(rows) - len(keep)
            stats["joins"] += len(joined)
            new_cache = None
            if joined:
                ids, new_mask = left_pad([prompts[p] for p in joined], device)
                new_rows = [{"prompt": p, "size": len(prompts[p]), "tokens": [], "logp": [], "logits": [], "router": [], "done": False}
                            for p in joined]
                out = model(input_ids=ids, attention_mask=new_mask, position_ids=positions_of(new_mask), use_cache=True, logits_to_keep=1)
                new_cache = out.past_key_values
                seen = routers.take().view(ids.shape).cpu()
                for r, line in zip(new_rows, seen):
                    r["router"].append(line[len(line) - r["size"]:])
                first = take(out.logits[:, -1], new_rows)
                del out
            if not keep and not joined:
                break
            if joined or len(keep) < len(rows):
                masks = ([mask[keep]] if keep else []) + ([new_mask] if joined else [])
                width = max(int(m.sum(1).max()) for m in masks)  # drops columns that are padding in every row
                mask = torch.cat([F.pad(m[:, max(0, m.shape[1] - width):], (max(0, width - m.shape[1]), 0)) for m in masks])
                cache = join(model.config, cache if keep else None, torch.tensor(keep, device=device), new_cache, width)
                last = torch.cat(([last[keep]] if keep else []) + ([first] if joined else []))
                rows = [rows[i] for i in keep] + (new_rows if joined else [])
        stats["steps"] += 1
        stats["company"] += len(rows)
        mask = F.pad(mask, (0, 1), value=1)
        out = model(input_ids=last[:, None], attention_mask=mask, position_ids=mask.sum(1, keepdim=True) - 1,
                    past_key_values=cache, use_cache=True, logits_to_keep=1)
        seen = routers.take().cpu()
        for r, h in zip(rows, seen):
            r["router"].append(h[None])
        last = take(out.logits[:, -1], rows)
        step += 1
    return found, stats


# ---------------------------------------------------------------- trainer
def batches(lengths, budget, order):
    """Consecutive sequences of `order` whose padded batch stays within `budget` positions."""
    batch, widest = [], 0
    for i in order:
        if batch and max(widest, lengths[i]) * (len(batch) + 1) > budget:
            yield batch
            batch, widest = [], 0
        batch.append(i)
        widest = max(widest, lengths[i])
    if batch:
        yield batch


@torch.inference_mode()
def score(model, routers, hasher, prompts, found, budget, order):
    """The same records as `sample`, from one forward pass over padded batches."""
    device, result = model.device, [None] * len(prompts)
    whole = [torch.cat([p, f["tokens"]])[:-1] for p, f in zip(prompts, found)]  # the last token is never an input
    for batch in batches([len(w) for w in whole], budget, order):
        ids, mask = left_pad([whole[i] for i in batch], device)
        longest = max(len(found[i]["tokens"]) for i in batch)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=positions_of(mask), use_cache=False,
                       logits_to_keep=longest).logits
        seen = routers.take().view(ids.shape).cpu()
        for row, i in enumerate(batch):
            n = len(found[i]["tokens"])
            mine = logits[row, -n:]
            logp = torch.cat([F.log_softmax(part.float(), -1).gather(-1, token[:, None])[:, 0]
                              for part, token in zip(mine.split(256), found[i]["tokens"].to(device).split(256))])
            result[i] = {"logp": logp.cpu(), "logits": torch.cat([hasher.rows(part) for part in mine.split(256)]).cpu(),
                         "router": seen[row, seen.shape[1] - len(whole[i]):]}
        del logits
    return result


def compare(found, scored):
    """Counts of compared and differing tokens and positions, and the log-prob difference."""
    a, b = torch.cat([f["logp"] for f in found]), torch.cat([s["logp"] for s in scored])
    gap = (a.double() - b.double()).abs()
    ratio = (b.double() - a.double()).exp()
    hashes = torch.cat([f["logits"] != s["logits"] for f, s in zip(found, scored, strict=True)])
    routes = torch.cat([f["router"] != s["router"] for f, s in zip(found, scored)])
    return {"sequences": len(found), "tokens": len(a), "logp_differ": int((a.view(torch.int32) != b.view(torch.int32)).sum()),
            "logits_differ": int(hashes.sum()), "positions": len(routes), "router_differ": int(routes.sum()),
            "gap_mean": float(gap.mean()), "gap_max": float(gap.max()), "outside": float(((ratio - 1).abs() > 0.2).double().mean())}


# ---------------------------------------------------------------- texts
def load_texts(path, kind):
    """The questions, functions or articles of a JSONL file (`question` or `prompt`)."""
    lines = [json.loads(line) for line in open(path)]
    return [INSTRUCTIONS.get(kind, "{}").format((x.get("question") or x["prompt"]).strip()) for x in lines]


def encode(tokenizer, texts, limit):
    """Chat prompts of at most `limit` tokens; a longer text is cut before the chat template is applied."""
    prompts = []
    for text in texts:
        body = tokenizer(text, add_special_tokens=False).input_ids
        if len(body) > limit - 32:
            text = tokenizer.decode(body[:limit - 32])
        chat = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        prompts.append(torch.tensor(tokenizer(chat, add_special_tokens=False).input_ids))
    return prompts


def long_texts(texts, tokenizer, size, count):
    """Texts of about `size` tokens: several articles one after the other, each text starting at another article."""
    sizes = [len(tokenizer(t, add_special_tokens=False).input_ids) for t in texts]
    made = []
    for n in range(count):
        at, total, parts = n * 7 % len(texts), 0, []
        while total < size:
            parts.append(texts[at % len(texts)])
            total += sizes[at % len(texts)]
            at += 1
        made.append("\n\n".join(parts))
    return made


@contextlib.contextmanager
def arithmetic(model, control, sampler):
    """The sampler's or the trainer's kernels; stock for both with `control`."""
    from moe_invariant_check import pinned_attention
    with pinned_attention():
        if not control:
            invariant.patch_invariant(model)
            if sampler:
                moehotspot.patch(model)
        try:
            yield
        finally:
            if not control:
                if sampler:
                    moehotspot.unpatch(model)
                invariant.unpatch_invariant(model)


def one_round(model, hasher, prompts, args, seed, slots, new_tokens):
    routers = Routers(model, hasher)
    try:
        generator = torch.Generator(device=model.device).manual_seed(seed)
        start = time.time()
        with arithmetic(model, args.control, True):
            found, stats = sample(model, routers, hasher, prompts, slots, new_tokens, eos_ids(model) or [], generator, args.budget)
        middle = time.time()
        if model.device.type == "cuda":
            torch.cuda.empty_cache()
        order = torch.randperm(len(prompts), generator=torch.Generator().manual_seed(seed + 1)).tolist()
        with arithmetic(model, args.control, False):
            scored = score(model, routers, hasher, prompts, found, args.budget, order)
    finally:
        routers.remove()
    return {**compare(found, scored), "steps": stats["steps"], "joins": stats["joins"], "leaves": stats["leaves"],
            "mean_company": stats["company"] / max(1, stats["steps"]), "longest": max(len(p) + len(f["tokens"]) for p, f in zip(prompts, found)),
            "sample_s": middle - start, "score_s": time.time() - middle}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", action="append", required=True, help="name=file[,file...]; gsm8k, humaneval or cnndm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=350_000, help="sampled tokens wanted per text")
    ap.add_argument("--round", type=int, default=512, help="sequences per round")
    ap.add_argument("--slots", type=int, default=128)
    ap.add_argument("--new-tokens", type=int, default=512)
    ap.add_argument("--prompt-limit", type=int, default=1024)
    ap.add_argument("--long", type=int, default=0, help="also one round of 32 prompts of about this many tokens, 8 at a time")
    ap.add_argument("--budget", type=int, default=16384, help="positions per trainer batch and per admission, padding included")
    ap.add_argument("--control", action="store_true", help="stock on both sides: differences must be found")
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from moe_invariant_check import environment
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True,
                                                 local_files_only=True).eval()
    model.set_experts_implementation("grouped_mm")
    hasher = Hasher(model.device)
    done = [json.loads(line) for line in open(args.out)] if os.path.exists(args.out) else []
    texts = {}
    for item in args.text:
        kind, paths = item.split("=", 1)
        texts[kind] = [t for path in paths.split(",") for t in load_texts(path, kind)]

    def record(name, seed, prompts, slots, new_tokens):
        result = {"text": name, "seed": seed, "control": args.control, "slots": slots, **one_round(model, hasher, prompts, args, seed, slots, new_tokens),
                  "env": environment(), "model": args.model}
        done.append(result)
        with open(args.out, "a") as handle:
            handle.write(json.dumps(result) + "\n")
        print({k: v for k, v in result.items() if k not in ("env", "model")}, flush=True)

    if args.long and not any(r["text"] == "long" for r in done):
        source = texts.get("cnndm") or next(iter(texts.values()))
        record("long", 0, encode(tokenizer, long_texts(source, tokenizer, args.long, 32), args.long), 8, 128)
    for kind, all_texts in texts.items():
        seed = 0
        while sum(r["tokens"] for r in done if r["text"] == kind) < args.tokens:
            if not any(r["text"] == kind and r["seed"] == seed for r in done):
                order = random.Random(seed).choices(range(len(all_texts)), k=args.round) if len(all_texts) < args.round else \
                    random.Random(seed).sample(range(len(all_texts)), args.round)
                record(kind, seed, encode(tokenizer, [all_texts[i] for i in order], args.prompt_limit), args.slots, args.new_tokens)
            seed += 1
    total = {k: sum(r[k] for r in done) for k in ("sequences", "tokens", "positions", "logp_differ", "logits_differ", "router_differ", "joins")}
    differ = total["logp_differ"] + total["logits_differ"] + total["router_differ"]
    print("TOTAL", json.dumps(total), flush=True)
    if args.control:
        print("CONTROL (stock):", "differences found, as it must" if differ else "NO DIFFERENCE: the comparison detects nothing")
        raise SystemExit(int(not differ))
    print("SCALE: every bit equal:", differ == 0)
    raise SystemExit(0 if differ == 0 else 3)


if __name__ == "__main__":
    main()
