"""Sampling with log-probs, and the same log-probs again from one forward pass.

After ``patch_invariant(model)`` the two agree in every bit, so a trainer that scores a batch in one pass sees the numbers
the sampler saw:

    moehotspot.patch_invariant(model)
    batch = moehotspot.sample(model, prompts, 256, eos_token_id=eos)
    logprobs = moehotspot.score(model, batch)          # equal to batch["logprobs"] where batch["valid"]

On a stock model both functions work as well, and the log-probs differ.
"""
import torch
import torch.nn.functional as F
from transformers import DynamicCache, StaticCache

from .experts import decode_can_be_recorded
from .generation import recording

WARMUP = 2  # decode steps before one is recorded in a CUDA graph
CHECK_EVERY = 16  # steps between two checks whether every sequence has ended, or with slots whether any has
SLACK = 8 * CHECK_EVERY  # cache columns beyond the longest sequence, so that the cache is moved at most once in as many steps


def token_logprobs(logits, tokens, temperature=1.0):
    """FP32 log-probs of ``tokens``: one definition for the sampler and the trainer. Temperature 0 (greedy) counts as 1."""
    logits = logits.float()
    if temperature not in (0.0, 1.0):
        logits = logits / temperature
    return F.log_softmax(logits, -1).gather(-1, tokens[..., None])[..., 0]


def _left_pad(prompts, device):
    width = max(len(p) for p in prompts)
    ids, mask = torch.zeros(len(prompts), width, dtype=torch.long), torch.zeros(len(prompts), width, dtype=torch.long)
    for row, p in enumerate(prompts):
        ids[row, width - len(p):], mask[row, width - len(p):] = torch.as_tensor(p).cpu(), 1
    return ids.to(device), mask.to(device)


def _choose(logits, temperature, noise):
    """The next token of each row: the largest log-prob, or a draw from the distribution with uniform ``noise``."""
    score = logits.float() if temperature in (0, 1) else logits.float() / temperature
    score = F.log_softmax(score, -1)
    if noise is not None:  # Gumbel noise: the largest sum is a draw from the distribution
        score = score - torch.log(-torch.log(noise.clamp(1e-20, 1 - 1e-7)))
    return score.argmax(-1)


def _end_ids(eos_token_id, device):
    eos = [] if eos_token_id is None else [eos_token_id] if isinstance(eos_token_id, int) else sorted(eos_token_id)
    return torch.tensor(eos, dtype=torch.long, device=device)


@torch.no_grad()
def sample(model, prompts, max_new_tokens, eos_token_id=None, temperature=1.0, generator=None, use_graph=None, forward=None, slots=None):
    """Sample up to ``max_new_tokens`` for each prompt (token ids of any length), decoding token by token.

    ``temperature`` 0 is greedy. On a GPU the decode step is replayed from a CUDA graph where it can be recorded
    (``use_graph``); the arithmetic is the same. ``forward`` is called in place of the model, with the model's arguments.
    With ``slots`` at most so many sequences run at a time, and a prompt that waits takes the place of one that has ended.

    Returns tensors on the model's device: ``prompt_ids`` and ``prompt_mask`` [B, P] (left-padded), ``tokens``, ``logprobs``
    and ``valid`` [B, T] (valid: up to and including the first end-of-sequence id), ``ended`` [B] and the ``temperature``.
    """
    if not len(prompts) or min(len(p) for p in prompts) < 1 or max_new_tokens < 1 or temperature < 0:
        raise ValueError("need prompts of at least one token, max_new_tokens >= 1 and temperature >= 0")
    if slots is not None:
        if slots < 1:
            raise ValueError("need at least one slot")
        return _Slots(model, prompts, max_new_tokens, eos_token_id, temperature, generator, use_graph, forward or model).run(min(slots, len(prompts)))
    device, batch, forward = model.device, len(prompts), forward or model
    use_graph = device.type == "cuda" and decode_can_be_recorded(model, batch) if use_graph is None else use_graph
    ids, mask = _left_pad(prompts, device)
    width, total = ids.shape[1], ids.shape[1] + max_new_tokens
    eos = _end_ids(eos_token_id, device)
    cache = StaticCache(config=model.config, max_cache_len=total)
    # Everything a decode step reads or writes keeps its place in memory, as a CUDA graph needs.
    tokens = torch.zeros(batch, max_new_tokens, dtype=torch.long, device=device)
    logprobs = torch.zeros(batch, max_new_tokens, device=device)
    valid = torch.zeros(batch, max_new_tokens, dtype=torch.bool, device=device)
    done = torch.zeros(batch, dtype=torch.bool, device=device)
    feed, positions = torch.zeros(batch, 1, dtype=torch.long, device=device), mask.sum(1, keepdim=True)
    column, place = (torch.tensor([i], device=device) for i in (0, width))
    seen = torch.zeros(batch, 1, 1, total, dtype=torch.bool, device=device)
    seen[:, 0, 0, :width] = mask.bool()

    logits = forward(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0),
                     past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
    noise = None if temperature == 0 else torch.empty(logits.shape, device=device)

    def draw():
        if noise is not None:
            noise.uniform_(generator=generator)

    def take(logits):
        """Choose the token of this column and write it down."""
        token = torch.where(done, 0, _choose(logits, temperature, noise))
        for all_steps, now in ((tokens, token), (logprobs, token_logprobs(logits, token, temperature)), (valid, ~done)):
            all_steps.index_copy_(1, column, now[:, None])
        done.logical_or_((token[:, None] == eos).any(1))  # isin may sort, which a graph cannot record
        feed.copy_(token[:, None])
        column.add_(1)

    def decode():
        seen.index_fill_(3, place, True)
        # A new view of the mask each time: the invariant attention keeps what it derives from a mask on it.
        logits = forward(input_ids=feed, attention_mask=seen.view(seen.shape), position_ids=positions,
                         past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
        positions.add_(1)
        place.add_(1)
        take(logits)

    draw()
    take(logits)
    graph, side = None, torch.cuda.Stream() if use_graph else None
    for t in range(1, max_new_tokens):
        if t % CHECK_EVERY == 0 and len(eos) and bool(done.all()):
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
                with recording(graph):
                    decode()
            graph.replay()
    count = int(valid.sum(1).max())
    if graph is not None:  # a trainer needs the graph's and the cache's memory
        torch.cuda.synchronize()
        del graph, cache
        torch.cuda.empty_cache()
    return {"prompt_ids": ids, "prompt_mask": mask, "tokens": tokens[:, :count], "logprobs": logprobs[:, :count],
            "valid": valid[:, :count], "ended": done, "temperature": temperature}


class _Slots:
    """``sample`` with a fixed number of places: a finished sequence leaves and a waiting one joins.

    All rows share one cache. A row's columns are contiguous and end at the column of the last step, so a row that joins is
    written right-aligned to it, and a row's columns never change their order: when the cache is full, the columns in use move
    to the left together. Once nobody waits and half of the places are at rest, the others go on in a smaller batch.
    """

    def __init__(self, model, prompts, steps, eos_token_id, temperature, generator, use_graph, forward):
        self.model, self.steps, self.temperature, self.generator = model, steps, temperature, generator
        self.use_graph, self.forward, self.device = use_graph, forward, model.device
        self.sizes = [len(p) for p in prompts]
        self.ids, self.mask = _left_pad(prompts, self.device)
        self.width, self.eos = self.ids.shape[1], _end_ids(eos_token_id, self.device)
        n, self.waiting = len(prompts), list(range(len(prompts)))[::-1]
        self.result = {"tokens": torch.zeros(n, steps, dtype=torch.long, device=self.device), "logprobs": torch.zeros(n, steps, device=self.device),
                       "valid": torch.zeros(n, steps, dtype=torch.bool, device=self.device)}
        self.ended = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.columns = torch.arange(steps, device=self.device)

    def allocate(self, rows):
        """The state of ``rows`` places. A CUDA graph reads and writes it, so every tensor keeps its place in memory."""
        new = lambda *shape, dtype=torch.long: torch.zeros(shape, dtype=dtype, device=self.device)
        self.rows, self.total = rows, self.width + self.steps + SLACK
        self.cache = StaticCache(config=self.model.config, max_cache_len=self.total)
        self.tokens, self.logprobs = new(rows, self.steps + 1), new(rows, self.steps + 1, dtype=torch.float32)  # last column: rows at rest
        self.made, self.done, self.hit = new(rows), torch.ones(rows, dtype=torch.bool, device=self.device), new(rows, dtype=torch.bool)
        self.feed, self.positions, self.place = new(rows, 1), new(rows, 1), torch.full((1,), self.width, device=self.device)
        self.seen = new(rows, 1, 1, self.total, dtype=torch.bool)
        self.owner, self.at = [None] * rows, self.width  # whose sequence a place holds; ``at``: the host's copy of ``place``
        self.noise, self.graph, self.warm = None, None, 0
        self.recorded = (self.device.type == "cuda" and decode_can_be_recorded(self.model, rows)) if self.use_graph is None else self.use_graph
        self.side = torch.cuda.Stream() if self.recorded else None

    def take(self, logits, noise):
        """Choose a token for every row and write it down behind the row's others."""
        token = torch.where(self.done, 0, _choose(logits, self.temperature, noise))
        column = torch.where(self.done, self.steps, self.made)[:, None]
        self.tokens.scatter_(1, column, token[:, None])
        self.logprobs.scatter_(1, column, token_logprobs(logits, token, self.temperature)[:, None])
        self.made.add_(~self.done)
        self.hit.logical_or_((token[:, None] == self.eos).any(1) & ~self.done)
        self.done.logical_or_(self.hit | (self.made >= self.steps))
        self.feed.copy_(token[:, None])

    def decode(self):
        self.seen.index_fill_(3, self.place, True)
        # A new view of the mask each time: the invariant attention keeps what it derives from a mask on it.
        logits = self.forward(input_ids=self.feed, attention_mask=self.seen.view(self.seen.shape), position_ids=self.positions,
                              past_key_values=self.cache, use_cache=True, logits_to_keep=1).logits[:, -1]
        self.positions.add_(1)
        self.place.add_(1)
        self.take(logits, self.noise)

    def step(self):
        if self.noise is not None:
            self.noise.uniform_(generator=self.generator)
        if not self.recorded:
            self.decode()
        elif self.warm < WARMUP:
            self.side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.side):
                self.decode()
            torch.cuda.current_stream().wait_stream(self.side)
            self.warm += 1
        else:
            if self.graph is None:  # capturing runs nothing
                self.graph = torch.cuda.CUDAGraph()
                with recording(self.graph):
                    self.decode()
            self.graph.replay()
        self.at += 1

    def move_to(self, column):
        """Move the columns in use to the left, so that they end at ``column``."""
        shift = self.at - column
        for layer in self.cache.layers:
            for x in (layer.keys, layer.values):
                x[:, :, :column] = x[:, :, shift:self.at].clone()
        self.seen[..., :column] = self.seen[..., shift:self.at].clone()
        self.seen[..., column:] = False
        self.set_place(column)

    def set_place(self, column):
        self.at = column
        self.place.fill_(column)
        for layer in self.cache.layers:
            layer.cumulative_length.fill_(column)

    def admit(self, rows):
        """Waiting prompts take the places ``rows``: one pass over them, their cache, their first token."""
        who = [self.waiting.pop() for _ in rows]
        width, where = max(self.sizes[p] for p in who), torch.tensor(rows, device=self.device)
        which = torch.tensor(who, device=self.device)
        ids, mask = self.ids[which, self.width - width:], self.mask[which, self.width - width:]
        cache = DynamicCache(config=self.model.config)
        logits = self.forward(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0),
                              past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
        for mine, new in zip(self.cache.layers, cache.layers):
            if not mine.is_initialized:
                mine.lazy_initialization(*(x[:1].expand(self.rows, -1, -1, -1) for x in (new.keys, new.values)))
                mine.cumulative_length.fill_(self.at)
            mine.keys[where, :, self.at - width:self.at] = new.keys
            mine.values[where, :, self.at - width:self.at] = new.values
            new.keys = new.values = None
        self.seen[where] = False
        self.seen[where, 0, 0, self.at - width:self.at] = mask.bool()
        noise = None if self.temperature == 0 else torch.empty(logits.shape, device=self.device).uniform_(generator=self.generator)
        if noise is not None and self.noise is None:
            self.noise = torch.empty(self.rows, logits.shape[1], device=self.device)
        token = _choose(logits, self.temperature, noise)
        self.tokens[where, 0], self.logprobs[where, 0] = token, token_logprobs(logits, token, self.temperature)
        hit = (token[:, None] == self.eos).any(1)
        self.made[where], self.hit[where], self.done[where] = 1, hit, hit | (self.steps == 1)
        self.feed[where, 0], self.positions[where, 0] = token, mask.sum(1)
        for row, p in zip(rows, who):
            self.owner[row] = p

    def release(self, rows):
        """Write the sequences of the places ``rows`` to the result."""
        where, who = torch.tensor(rows, device=self.device), torch.tensor([self.owner[r] for r in rows], device=self.device)
        valid = self.columns < self.made[where][:, None]  # behind it is what the place's last sequence left
        self.result["tokens"][who] = torch.where(valid, self.tokens[where, :self.steps], 0)
        self.result["logprobs"][who] = torch.where(valid, self.logprobs[where, :self.steps], 0.0)
        self.result["valid"][who] = valid
        self.ended[who] = self.hit[where]
        for r in rows:
            self.owner[r] = None

    def shrink(self, keep):
        """Go on with the places ``keep`` only, in a smaller cache and with a new graph."""
        old, where, at = dict(vars(self)), torch.tensor(keep, device=self.device), self.at
        if self.graph is not None:
            torch.cuda.synchronize()
        self.allocate(len(keep))
        for mine, theirs in zip(self.cache.layers, old["cache"].layers):
            mine.lazy_initialization(theirs.keys[:len(keep)], theirs.values[:len(keep)])
            mine.keys[:, :, :at], mine.values[:, :, :at] = theirs.keys[where, :, :at], theirs.values[where, :, :at]
            theirs.keys = theirs.values = None
        for name in ("tokens", "logprobs", "made", "done", "hit", "feed", "positions", "seen"):
            getattr(self, name).copy_(old[name][where])
        self.owner = [old["owner"][r] for r in keep]
        self.noise = None if old["noise"] is None else torch.empty(len(keep), old["noise"].shape[1], device=self.device)
        self.set_place(at)

    def run(self, slots):
        self.allocate(slots)
        while True:
            done, made = torch.stack([self.done.long(), self.made]).tolist()
            finished = [r for r in range(self.rows) if done[r] and self.owner[r] is not None]
            if finished:
                self.release(finished)
            live = [r for r in range(self.rows) if self.owner[r] is not None]
            if not live and not self.waiting:
                break
            # The most columns a running sequence holds; its last token is not in the cache yet. A prompt that joins needs ``width``.
            used = max([self.width] + [self.sizes[self.owner[r]] + made[r] - 1 for r in live])
            if self.at + CHECK_EVERY > self.total:
                self.move_to(used)
            left = max([self.steps - made[r] for r in live], default=0)  # steps until the last of them must end
            if self.waiting:
                free = [r for r in range(self.rows) if self.owner[r] is None]
                if free:
                    self.admit(free[:len(self.waiting)])
                    left = self.steps - 1
            elif len(live) <= self.rows // 2 and self.rows > 8 and left > 4 * CHECK_EVERY:  # a new graph costs a few steps
                self.shrink(live)
            for _ in range(min(CHECK_EVERY, left)):
                self.step()
        count = int(self.result["valid"].sum(1).max())
        if self.graph is not None:  # a trainer needs the graph's and the cache's memory
            torch.cuda.synchronize()
        self.graph = self.cache = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return {"prompt_ids": self.ids, "prompt_mask": self.mask, **{k: v[:, :count] for k, v in self.result.items()},
                "ended": self.ended, "temperature": self.temperature}


def score(model, batch, rows=slice(None)):
    """Log-probs [rows, T] of a batch from ``sample``, from one forward pass; differentiable. Read them where ``valid``.

    ``rows`` (a slice or indices) takes part of the batch. Columns nobody in it uses are left out of the pass.
    """
    ids, mask, tokens, valid = (batch[name][rows] for name in ("prompt_ids", "prompt_mask", "tokens", "valid"))
    skip, count = int((mask.sum(0) == 0).sum()), int(valid.sum(1).max())
    inputs = torch.cat([ids[:, skip:], tokens[:, :count - 1]], 1)  # the last token is never an input
    attention = torch.cat([mask[:, skip:], torch.ones_like(tokens[:, :count - 1])], 1)
    logits = model(input_ids=inputs, attention_mask=attention, position_ids=(attention.cumsum(1) - 1).clamp_min(0),
                   use_cache=False, logits_to_keep=count).logits
    return F.pad(token_logprobs(logits, tokens[:, :count], batch["temperature"]), (0, tokens.shape[1] - count))
