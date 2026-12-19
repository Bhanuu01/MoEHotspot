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
from transformers import StaticCache

from .experts import decode_can_be_recorded

WARMUP = 2  # decode steps before one is recorded in a CUDA graph
CHECK_EVERY = 16  # steps between two checks whether every sequence has ended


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


@torch.no_grad()
def sample(model, prompts, max_new_tokens, eos_token_id=None, temperature=1.0, generator=None, use_graph=None, forward=None):
    """Sample up to ``max_new_tokens`` for each prompt (token ids of any length), decoding token by token.

    ``temperature`` 0 is greedy. On a GPU the decode step is replayed from a CUDA graph where it can be recorded
    (``use_graph``); the arithmetic is the same. ``forward`` is called in place of the model, with the model's arguments.

    Returns tensors on the model's device: ``prompt_ids`` and ``prompt_mask`` [B, P] (left-padded), ``tokens``, ``logprobs``
    and ``valid`` [B, T] (valid: up to and including the first end-of-sequence id), ``ended`` [B] and the ``temperature``.
    """
    if not len(prompts) or min(len(p) for p in prompts) < 1 or max_new_tokens < 1 or temperature < 0:
        raise ValueError("need prompts of at least one token, max_new_tokens >= 1 and temperature >= 0")
    device, batch, forward = model.device, len(prompts), forward or model
    use_graph = device.type == "cuda" and decode_can_be_recorded(model, batch) if use_graph is None else use_graph
    ids, mask = _left_pad(prompts, device)
    width, total = ids.shape[1], ids.shape[1] + max_new_tokens
    eos = [] if eos_token_id is None else [eos_token_id] if isinstance(eos_token_id, int) else sorted(eos_token_id)
    eos = torch.tensor(eos, dtype=torch.long, device=device)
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
        score = logits.float() if temperature in (0, 1) else logits.float() / temperature
        score = F.log_softmax(score, -1)
        if noise is not None:  # Gumbel noise: the largest sum is a draw from the distribution
            score = score - torch.log(-torch.log(noise.clamp(1e-20, 1 - 1e-7)))
        token = torch.where(done, 0, score.argmax(-1))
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
                with torch.cuda.graph(graph):
                    decode()
            graph.replay()
    count = int(valid.sum(1).max())
    if graph is not None:  # a trainer needs the graph's and the cache's memory
        torch.cuda.synchronize()
        del graph, cache
        torch.cuda.empty_cache()
    return {"prompt_ids": ids, "prompt_mask": mask, "tokens": tokens[:, :count], "logprobs": logprobs[:, :count],
            "valid": valid[:, :count], "ended": done, "temperature": temperature}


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
