"""Does the sampler/trainer mismatch of an MoE model matter in training? GRPO on GSM8K, two objectives.

The sampler decodes token by token, the trainer scores the same tokens in one pass, and stock's two
paths give different log-probs and expert choices (log sections 127, 137).

--objective likelihood: one update per batch, the advantage-weighted log-likelihood. Arms, equal in all else:

  stock       stock in both; the trainer's own log-probs, as if the samples came from its forward
  corrected   stock, each token's gradient weighted by p_trainer / p_sampler, capped (--cap)
  invariant   moehotspot.patch_invariant in both, so the two log-probs must have the same bits;
              the run stops with exit code 4 at the first step where they do not
  replay      stock, the trainer uses the expert choices the sampler made

--objective clipped: the standard one. The batch is split by question into --parts, with one update on each
part in turn; the ratio p_now / p_old is clipped to 1 +- --clip. The arms differ in where p_old comes from:

  stock       the trainer scores the whole batch once more before the first update (the usual pipeline)
  direct      stock, but the sampler's own log-probs, which saves that pass and lets the mismatch in
  invariant   the sampler's log-probs with moehotspot.patch_invariant in both, so they are the trainer's too
  replay      as stock, with the sampler's expert choices in that pass and in the updates (R3)

The weights are the sampler's only until the first update. So the two log-probs are compared on the first
part, in every arm, and the invariant arm also scores the whole batch every --check-every steps.

Advantage: the reward minus its mean over the samples of the same
question, divided by their standard deviation. Reward: 1 if the final number is the right one and the
answer ended, else 0. Attention is pinned to one SDPA backend in the stock arms, because PyTorch's own
choice does not repeat itself. Questions and sampling noise depend only on --seed and the step, so the
arms see the same ones. The working weights are BF16; AdamW keeps FP32 weights, moments and gradients.

Output folder: log.jsonl (one line per step and per evaluation), steps/NNNNN.pt (tokens, the
log-probs, rewards), evals/NNNNN.pt (the answers), latest.pt (to resume; the same command continues the run), config.json.

Usage: python moe_grpo.py --model DIR --train train.jsonl --test test.jsonl --arm invariant --out DIR
"""
import argparse
import contextlib
import json
import os
import re
import time

import torch
import torch.nn.functional as F

ARMS = {"likelihood": ("stock", "corrected", "invariant", "replay"), "clipped": ("stock", "direct", "invariant", "replay")}
INSTRUCTION = "\nThink step by step. End your answer with one line: #### <number>"


# ---------------------------------------------------------------- task
def final_number(text):
    """The number after the last '####', or the last number of the text, as a canonical string."""
    marked = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    found = marked or re.findall(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+", text)
    if not found:
        return None
    value = float(found[-1].replace(",", ""))
    return str(int(value)) if value == int(value) else str(value)


def load_problems(path):
    rows = [json.loads(line) for line in open(path)]
    return [(r["question"], final_number(r["answer"])) for r in rows]


class Gsm8k:
    """Encodes questions and scores completions with the model's own tokenizer."""

    def __init__(self, tokenizer, problems):
        self.tokenizer, self.problems = tokenizer, problems

    def __len__(self):
        return len(self.problems)

    def prompt(self, i):
        chat = [{"role": "user", "content": self.problems[i][0] + INSTRUCTION}]
        text = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        return torch.tensor(self.tokenizer(text, add_special_tokens=False).input_ids)

    def reward(self, i, tokens, ended):
        return float(ended and final_number(self.tokenizer.decode(tokens, skip_special_tokens=True)) == self.problems[i][1])


# ---------------------------------------------------------------- expert choices
class Routes:
    """Records the routers' expert choices and, if asked, replaces them with given ones."""

    def __init__(self, model):
        self.gates = [m for m in model.modules() if hasattr(m, "top_k") and hasattr(m, "weight")]
        if not self.gates:
            raise ValueError(f"{type(model).__name__} has no routers")
        self.seen, self.forced = None, None
        self.handles = [g.register_forward_hook(self._hook(i)) for i, g in enumerate(self.gates)]

    def _hook(self, layer):
        def hook(gate, args, output):
            logits, weights, chosen = output
            if self.seen is not None:
                self.seen[layer].append(chosen)
            if self.forced is None:
                return None
            chosen = self.forced[layer]
            weights = logits.softmax(-1, dtype=torch.float32).gather(-1, chosen)
            if getattr(gate, "norm_topk_prob", True):  # Mixtral always normalises
                weights = weights / weights.sum(-1, keepdim=True)
            return logits, weights.to(logits.dtype), chosen
        return hook

    @contextlib.contextmanager
    def record(self, forced=None):
        self.seen, self.forced = [[] for _ in self.gates], forced
        try:
            yield self.seen
        finally:
            self.seen = self.forced = None


# ---------------------------------------------------------------- sampler and trainer
def token_logps(logits, tokens):
    """The one definition of a token's log-prob, for the sampler and the trainer."""
    return F.log_softmax(logits.float(), -1).gather(-1, tokens[..., None])[..., 0]


WARMUP, CHECK_EVERY = 2, 16  # steps before the CUDA graph is captured; steps between checks for the end


@torch.no_grad()
def sample(model, routes, prompts, steps, eos, generator=None, use_graph=None):
    """Decode token by token from left-padded prompts: temperature 1, or greedy without a generator.

    On a GPU the decode step is replayed from a CUDA graph (``use_graph``), so the GPU does not wait for
    the CPU; the arithmetic is the same. Returns tensors on the model's device: ids and mask [B, P], tokens, logp and
    valid [B, T] (valid: up to and including the first EOS) and routes, one [B, P + T - 1, k] per layer.
    """
    from transformers import StaticCache
    device, batch = model.device, len(prompts)
    use_graph = device.type == "cuda" if use_graph is None else use_graph
    width = max(len(p) for p in prompts)
    ids = torch.zeros(batch, width, dtype=torch.long)
    mask = torch.zeros(batch, width, dtype=torch.long)
    for row, p in enumerate(prompts):
        ids[row, width - len(p):], mask[row, width - len(p):] = p, 1
    ids, mask = ids.to(device), mask.to(device)
    eos = torch.tensor(sorted(eos), device=device)
    cache = StaticCache(config=model.config, max_cache_len=width + steps)
    # Everything a decode step reads or writes keeps its place in memory, as a CUDA graph needs.
    tokens = torch.zeros(batch, steps, dtype=torch.long, device=device)
    logps = torch.zeros(batch, steps, device=device)
    valid = torch.zeros(batch, steps, dtype=torch.bool, device=device)
    done = torch.zeros(batch, dtype=torch.bool, device=device)
    feed, positions = torch.zeros(batch, 1, dtype=torch.long, device=device), mask.sum(1, keepdim=True)
    column, place = (torch.tensor([i], device=device) for i in (0, width))
    seen = torch.zeros(batch, 1, 1, width + steps, dtype=torch.bool, device=device)
    seen[:, 0, 0, :width] = mask.bool()

    with routes.record() as chosen:
        logits = model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0),
                       past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
    k = chosen[0][0].shape[-1]
    used = [torch.zeros(batch, width + steps, k, dtype=torch.long, device=device) for _ in chosen]
    for mine, theirs in zip(used, chosen):
        mine[:, :width] = theirs[0].view(batch, width, k)
    noise = None if generator is None else torch.empty(logits.shape, device=device)

    def take(logits):
        """Choose the token of this column and write it down."""
        score = F.log_softmax(logits.float(), -1)
        if noise is not None:
            score = score - torch.log(-torch.log(noise.clamp(1e-20, 1 - 1e-7)))
        token = torch.where(done, 0, score.argmax(-1))
        for all_steps, now in ((tokens, token), (logps, token_logps(logits, token)), (valid, ~done)):
            all_steps.index_copy_(1, column, now[:, None])
        done.logical_or_((token[:, None] == eos).any(1))  # isin may sort, which a graph cannot record
        feed.copy_(token[:, None])
        column.add_(1)

    def decode():
        seen.index_fill_(3, place, True)
        with routes.record() as chosen:
            # A new view of the mask each time: the invariant attention keeps what it derives from a mask on it.
            logits = model(input_ids=feed, attention_mask=seen.view(seen.shape), position_ids=positions,
                           past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
        for mine, theirs in zip(used, chosen):
            mine.index_copy_(1, place, theirs[0].view(batch, 1, k))
        positions.add_(1)
        place.add_(1)
        take(logits)

    def draw():
        if noise is not None:
            noise.uniform_(generator=generator)

    draw()
    take(logits)
    graph, side = None, torch.cuda.Stream() if use_graph else None
    for t in range(1, steps):
        if t % CHECK_EVERY == 0 and bool(done.all()):
            break
        draw()
        if not use_graph:
            decode()
        elif t <= WARMUP:
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                decode()
            torch.cuda.current_stream().wait_stream(side)
        else:
            if graph is None:  # capturing runs nothing
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    decode()
            graph.replay()
    count = int(valid.sum(1).max())
    if graph is not None:  # the trainer needs the graph's and the cache's memory
        torch.cuda.synchronize()
        del graph, cache
        torch.cuda.empty_cache()
    return {"ids": ids, "mask": mask, "tokens": tokens[:, :count], "logp": logps[:, :count], "valid": valid[:, :count],
            "ended": done, "routes": [layer[:, :width + count - 1] for layer in used]}


def score(model, routes, batch, rows, replay=False):
    """The trainer's log-probs [rows, T] in one pass, and the share of expert choices unlike the sampler's.

    Columns nobody in ``rows`` uses are cut off, as trainers do; the last token is never an input.
    """
    ids, mask, tokens, valid = (batch[name][rows] for name in ("ids", "mask", "tokens", "valid"))
    skip = int((mask.sum(0) == 0).sum())
    count = int(valid.sum(1).max())
    tokens, valid = tokens[:, :count], valid[:, :count]
    inputs = torch.cat([ids[:, skip:], tokens[:, :-1]], 1)
    attention = torch.cat([mask[:, skip:], torch.ones_like(tokens[:, :-1])], 1)
    theirs = [layer[rows, skip:skip + inputs.shape[1]].flatten(0, 1) for layer in batch["routes"]]
    with routes.record(forced=theirs if replay else None) as chosen:
        logits = model(input_ids=inputs, attention_mask=attention, use_cache=False, logits_to_keep=count,
                       position_ids=(attention.cumsum(1) - 1).clamp_min(0)).logits
    real = torch.cat([mask[:, skip:].bool(), valid[:, 1:]], 1).flatten()
    differ = [(a[0].sort(-1).values != b.sort(-1).values).any(-1)[real].float().mean() for a, b in zip(chosen, theirs)]
    return token_logps(logits, tokens), valid, float(torch.stack(differ).mean())


def advantages(rewards, group):
    """GRPO: standardised within the samples of each question; zero where they all got the same reward."""
    r = rewards.view(-1, group)
    return ((r - r.mean(1, keepdim=True)) / (r.std(1, unbiased=False, keepdim=True) + 1e-6)).flatten()


def loss_of(arm, logp, sampler_logp, advantage, valid, total, cap):
    """Minus the advantage-weighted log-likelihood per token; ``total``: tokens of the whole batch."""
    weight = 1.0
    if arm == "corrected":
        weight = (logp.detach() - sampler_logp).exp().clamp(max=cap)
    return -(advantage[:, None] * weight * logp * valid).sum() / total


def clipped_loss(logp, old_logp, advantage, valid, total, clip):
    """Minus the clipped surrogate of PPO and GRPO per token; ``total``: tokens of the whole part."""
    ratio = (logp - old_logp).exp()
    gain = torch.minimum(advantage[:, None] * ratio, advantage[:, None] * ratio.clamp(1 - clip, 1 + clip))
    return -(gain * valid).sum() / total


# ---------------------------------------------------------------- optimiser
class MasterAdamW:
    """AdamW on FP32 copies of the weights; the model keeps its own type (BF16) for both passes.

    Gradients move into FP32 buffers as soon as autograd has made them, so micro-batches add up in FP32
    and the model never holds a full set of its own.
    """

    def __init__(self, model, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, max_norm=1.0):
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.lr, self.betas, self.eps, self.weight_decay, self.max_norm = lr, betas, eps, weight_decay, max_norm
        self.count = 0
        self.master = [p.detach().float().clone() for p in self.params]
        self.grad, self.mean, self.square = ([torch.zeros_like(m) for m in self.master] for _ in range(3))
        self.handles = [p.register_post_accumulate_grad_hook(self._collect(g)) for p, g in zip(self.params, self.grad)]

    @staticmethod
    def _collect(total):
        def hook(p):
            total.add_(p.grad)
            p.grad = None
        return hook

    @torch.no_grad()
    def step(self):
        """One update; returns the gradient norm before clipping."""
        norm = torch.stack([torch.linalg.vector_norm(g, dtype=torch.float64) for g in self.grad]).norm()
        if not torch.isfinite(norm):
            raise FloatingPointError("the gradient is not finite")
        scale = min(1.0, self.max_norm / (float(norm) + 1e-6))
        self.count += 1
        b1, b2 = self.betas
        for p, w, g, m, v in zip(self.params, self.master, self.grad, self.mean, self.square):
            g.mul_(scale)
            m.lerp_(g, 1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            w.mul_(1 - self.lr * self.weight_decay)
            denominator = v.sqrt().div_((1 - b2 ** self.count) ** 0.5).add_(self.eps)
            w.addcdiv_(m, denominator, value=-self.lr / (1 - b1 ** self.count))
            p.copy_(w)
            g.zero_()
        return float(norm)

    def state(self):
        return {"count": self.count, "master": self.master, "mean": self.mean, "square": self.square}

    @torch.no_grad()
    def load(self, state):
        self.count = state["count"]
        for name in ("master", "mean", "square"):
            for mine, saved in zip(getattr(self, name), state[name], strict=True):
                mine.copy_(saved)
        for p, w in zip(self.params, self.master):
            p.copy_(w)


# ---------------------------------------------------------------- run
def prepare(model, arm):
    """The arm's arithmetic, the same for sampling, scoring and evaluation."""
    from moehotspot import invariant
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if arm == "invariant":
        return invariant.patch_invariant(model)
    ALL_ATTENTION_FUNCTIONS.register("pinned-sdpa", invariant.pinned_attention)
    invariant.ALL_MASK_ATTENTION_FUNCTIONS.register("pinned-sdpa", invariant.sdpa_mask)
    model.set_attn_implementation("pinned-sdpa")
    return model


def _clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def questions(count, step, per_step, seed):
    """The questions of one step: the data in a seeded order, a new order for every pass over it."""
    order, first = [], step * per_step
    for epoch in range(first // count, (first + per_step - 1) // count + 1):
        g = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
        order += [(epoch * count + i, q) for i, q in enumerate(torch.randperm(count, generator=g).tolist())]
    return [q for i, q in order if first <= i < first + per_step]


def rewards_of(task, which, batch):
    tokens, valid, ended = (batch[n].cpu() for n in ("tokens", "valid", "ended"))
    return [task.reward(q, tokens[r][valid[r]].tolist(), bool(ended[r])) for r, q in enumerate(which)]


def slices(first, last, size):
    return [slice(a, min(a + size, last)) for a in range(first, last, size)]


@torch.no_grad()
def score_all(model, routes, batch, parts, args):
    """The trainer's log-probs of the whole batch, in the same micro-batches as the updates."""
    result = torch.zeros_like(batch["logp"])
    for part in parts:
        for rows in slices(part.start, part.stop, args.micro_batch):
            logp, _, _ = score(model, routes, batch, rows, replay=args.arm == "replay")
            result[rows, :logp.shape[1]] = logp
    return result


def gate(step, what, trainer, sampler, valid):
    """The invariant arm's promise: the same bits. Returns the number of tokens compared."""
    differ = (trainer != sampler) & valid
    if differ.any():
        largest = float((trainer - sampler)[valid].abs().max())
        print(f"GATE: step {step}, {what}: the invariant arm's log-probs differ, largest {largest}", flush=True)
        raise SystemExit(4)
    return int(valid.sum())


def train_step(model, routes, optimiser, task, args, step, eos):
    """Sample, score, update. Returns the log line and the raw tensors."""
    which = [q for q in questions(len(task), step, args.questions, args.seed) for _ in range(args.group)]
    noise = torch.Generator(device=model.device).manual_seed(args.seed * 1_000_003 + step)
    t0 = _clock()
    batch = sample(model, routes, [task.prompt(q) for q in which], args.new_tokens, eos, noise)
    t1 = _clock()
    rewards = torch.tensor(rewards_of(task, which, batch))
    advantage = advantages(rewards, args.group).to(model.device)
    sampler, valid = batch["logp"], batch["valid"]
    parts = slices(0, len(which), len(which) // args.parts)
    clipped, checked = args.objective == "clipped", 0
    if clipped and args.arm == "invariant" and step % args.check_every == 0:
        checked = gate(step, "whole batch", score_all(model, routes, batch, parts, args), sampler, valid)
    t2 = _clock()
    old = score_all(model, routes, batch, parts, args) if clipped and args.arm in ("stock", "replay") else sampler
    t3 = _clock()
    trainer, line, updates, update_s = torch.zeros_like(sampler), {}, [], 0.0
    for part in parts:
        total, flips = int(valid[part].sum()), 0.0
        for rows in slices(part.start, part.stop, args.micro_batch):
            logp, real, differ = score(model, routes, batch, rows, replay=args.arm == "replay")
            width = logp.shape[1]
            if clipped:
                loss = clipped_loss(logp, old[rows, :width], advantage[rows], real, total, args.clip)
            else:
                loss = loss_of(args.arm, logp, sampler[rows, :width], advantage[rows], real, total, args.cap)
            loss.backward()
            trainer[rows, :width] = logp.detach()
            flips += differ * logp.shape[0]
        if part.start == 0:  # the weights are still the sampler's
            gap = (trainer[part] - sampler[part])[valid[part]]
            ratio = gap.double().exp()
            line = {"gap_mean": float(gap.abs().mean()), "gap_max": float(gap.abs().max()),
                    "equal": float((gap == 0).double().mean()), "kl": float(-gap.mean()), "ratio_max": float(ratio.max()),
                    "ratio_min": float(ratio.min()), "outside": float(((ratio - 1).abs() > args.clip).double().mean()),
                    "flips": flips / (part.stop - part.start), "compared": len(gap)}
            if args.arm == "invariant":
                checked = max(checked, gate(step, "first part", trainer[part], sampler[part], valid[part]))
        since = (trainer[part] - old[part])[valid[part]].double()
        t4 = _clock()
        norm = optimiser.step()
        update_s += _clock() - t4
        updates.append({"grad_norm": norm, "signal": bool(advantage[part].any()), "kl": float(-since.mean()),
                        "same": float((since == 0).double().mean()),  # tokens whose ratio is exactly 1
                        "clipped": float(((since.exp() - 1).abs() > args.clip).double().mean())})
    t5 = _clock()
    line = {"step": step, "reward": float(rewards.mean()), "ended": float(batch["ended"].float().mean()),
            "tokens": int(valid.sum()), "length": int(valid.sum()) / len(which), **line, "checked": checked,
            "useful_groups": float((rewards.view(-1, args.group).std(1) > 0).float().mean()),
            "grad_norm": sum(u["grad_norm"] for u in updates) / len(updates), "updates": updates,
            "sample_s": t1 - t0, "recompute_s": t3 - t2 if old is not sampler else 0.0,
            "train_s": t5 - t3 - update_s, "update_s": update_s}
    if torch.cuda.is_available():
        line["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    raw = {"questions": which, "rewards": rewards, "trainer_logp": trainer.cpu(), "sampler_logp": sampler.cpu(),
           "tokens": batch["tokens"].to(torch.int32).cpu(), "valid": valid.cpu()}
    if old is not sampler:
        raw["old_logp"] = old.cpu()
    return line, raw


def evaluate(model, routes, task, args, eos, step):
    """Greedy accuracy on the first --eval-questions test questions; keeps the answers."""
    count, right, answers = min(args.eval_questions, len(task)), [], []
    for first in range(0, count, args.eval_batch):
        which = list(range(first, min(first + args.eval_batch, count)))
        batch = sample(model, routes, [task.prompt(q) for q in which], args.new_tokens, eos)
        right += rewards_of(task, which, batch)
        answers += [tokens[valid].to(torch.int32) for tokens, valid in zip(batch["tokens"].cpu(), batch["valid"].cpu())]
    torch.save(answers, os.path.join(args.out, "evals", f"{step:05d}.pt"))
    return {"accuracy": sum(right) / count, "questions": count, "right": [int(r) for r in right]}


# What may differ between the two commands of one interrupted run.
FREE = {"steps", "out", "checkpoint_every", "stop_after"}


def train(model, task, test, args, eos):
    """The whole run; continues from latest.pt if there is one, and does nothing if the run is complete."""
    for folder in ("steps", "evals"):
        os.makedirs(os.path.join(args.out, folder), exist_ok=True)
    config = {k: v for k, v in vars(args).items() if k not in FREE}
    path = os.path.join(args.out, "config.json")
    if os.path.exists(path):
        assert json.load(open(path)) == json.loads(json.dumps(config)), f"{args.out} holds a run with other settings"
    json.dump(config, open(path, "w"), indent=1)
    latest, log, finished = (os.path.join(args.out, name) for name in ("latest.pt", "log.jsonl", "finished"))
    if os.path.exists(finished):
        print(f"{args.out} is complete", flush=True)
        return model
    prepare(model, args.arm)
    routes, optimiser, start = Routes(model), MasterAdamW(model, args.lr), 0
    if os.path.exists(latest):
        state = torch.load(latest, map_location=model.device, weights_only=True)
        start = state["step"]
        optimiser.load(state["optimiser"])
        del state
        print(f"continuing at step {start}", flush=True)
    if os.path.exists(log):  # steps after the checkpoint, or all if there is none, run again
        kept = [line for line in open(log) if json.loads(line)["step"] < start]
        open(log, "w").writelines(kept)

    def write(line):
        with open(log, "a") as f:
            f.write(json.dumps(line) + "\n")
        short = {k: round(v, 5) if isinstance(v, float) else v for k, v in line.items() if k not in ("right", "updates")}
        print(json.dumps(short), flush=True)

    for step in range(start, args.steps):
        if args.eval_every and step % args.eval_every == 0:
            write({"step": step, **evaluate(model, routes, test, args, eos, step)})
        line, raw = train_step(model, routes, optimiser, task, args, step, eos)
        torch.save(raw, os.path.join(args.out, "steps", f"{step:05d}.pt"))
        write(line)
        if args.checkpoint_every and (step + 1) % args.checkpoint_every == 0 and step + 1 < args.steps:
            torch.save({"step": step + 1, "optimiser": optimiser.state()}, latest + ".tmp")
            os.replace(latest + ".tmp", latest)
        if args.stop_after and step + 1 >= args.stop_after:
            return model  # for tests: an interrupted run
    if args.eval_every:
        write({"step": args.steps, **evaluate(model, routes, test, args, eos, args.steps)})
    open(finished, "w").close()
    if os.path.exists(latest):  # the FP32 weights and moments, 83 GB for OLMoE
        os.remove(latest)
    return model


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--objective", choices=ARMS, default="likelihood")
    p.add_argument("--arm", choices=sorted({arm for arms in ARMS.values() for arm in arms}), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--questions", type=int, default=16, help="questions per step")
    p.add_argument("--group", type=int, default=8, help="samples per question")
    p.add_argument("--new-tokens", type=int, default=256)
    p.add_argument("--micro-batch", type=int, default=8, help="sequences per backward pass")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--cap", type=float, default=2.0, help="largest weight of the corrected arm")
    p.add_argument("--parts", type=int, default=1, help="updates per batch, each on its own questions (clipped)")
    p.add_argument("--clip", type=float, default=0.2, help="the ratio is clipped to 1 +- this (clipped)")
    p.add_argument("--check-every", type=int, default=20, help="steps between checks of the whole batch (invariant)")
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-questions", type=int, default=512)
    p.add_argument("--eval-batch", type=int, default=128)
    p.add_argument("--checkpoint-every", type=int, default=50)
    p.add_argument("--stop-after", type=int, default=0, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.arm not in ARMS[args.objective]:
        p.error(f"the {args.objective} objective has the arms {', '.join(ARMS[args.objective])}")
    if args.questions % args.parts or (args.parts > 1 and args.objective != "clipped"):
        p.error("--parts must divide --questions and needs the clipped objective")
    return args


def main():
    args = arguments()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from moehotspot.generation import eos_ids
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0},
                                                 local_files_only=True).eval()
    train_set, test_set = load_problems(args.train), load_problems(args.test)
    overlap = {q for q, _ in train_set} & {q for q, _ in test_set}
    if overlap:
        raise SystemExit(f"{len(overlap)} test questions are in the training file")
    train(model, Gsm8k(tokenizer, train_set), Gsm8k(tokenizer, test_set), args, set(eos_ids(model)))


if __name__ == "__main__":
    main()
