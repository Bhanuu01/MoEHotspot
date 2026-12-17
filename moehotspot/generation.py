"""Greedy decoding over a static KV cache, with the decode step replayed from a CUDA graph."""
import inspect
import time

import torch
from transformers import DynamicCache, StaticCache

from .kv_cache import (
    disable_folded_kv, enable_folded_kv, install_expanded_kv_attention, make_expanded_static_cache,
)

WARMUP_STEPS = 2


def _synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def forward_kwarg_names(model):
    params = inspect.signature(model.forward).parameters
    cache_kw = "cache" if "cache" in params else "past_key_values"
    has_cache_position = "cache_position" in params
    if "logits_to_keep" in params:
        logits_kw = "logits_to_keep"
    elif "num_logits_to_keep" in params:
        logits_kw = "num_logits_to_keep"
    else:
        logits_kw = None
    return cache_kw, has_cache_position, logits_kw


def make_static_cache(model, batch_size, max_cache_len):
    try:
        return StaticCache(config=model.config, max_cache_len=max_cache_len)
    except TypeError:
        # Older Transformers allocate eagerly and need the batch, device, dtype.
        return StaticCache(
            config=model.config,
            max_batch_size=batch_size,
            max_cache_len=max_cache_len,
            device=model.device,
            dtype=model.dtype,
        )


class GreedyStaticRunner:
    """Greedy decoding over a static cache with optional CUDA-graph decode.

    ``cache``: "static" (stock), "folded" or "expanded" (kv_cache.py), "dynamic" (no graph).
    """

    def __init__(self, model, input_ids, new_tokens, eos_token_id, cache="static"):
        self.model = model
        self.input_ids = input_ids
        self.new_tokens = new_tokens
        self.eos_token_id = eos_token_id
        batch, prompt = input_ids.shape
        self.prompt = prompt
        device = input_ids.device
        self.cache_kw, self.has_cache_position, self.logits_kw = forward_kwarg_names(model)
        # Room for prefill, all decode steps, and the warm-up steps before capture.
        cache_len = prompt + new_tokens + 8
        self.dynamic = cache == "dynamic"
        if cache == "expanded":
            install_expanded_kv_attention()
            self.cache = make_expanded_static_cache(model, cache_len)
        elif cache == "folded":
            enable_folded_kv(model)
            self.cache = make_static_cache(model, batch, cache_len)
        elif self.dynamic:
            self.cache = DynamicCache(config=model.config)
        elif cache == "static":
            self.cache = make_static_cache(model, batch, cache_len)
        else:
            raise ValueError(f"Unknown cache {cache!r}")
        self.prefill_pos = torch.arange(prompt, device=device).unsqueeze(0).expand(batch, -1)
        self.prefill_cache_pos = torch.arange(prompt, device=device)
        self.ids = torch.zeros((batch, 1), dtype=torch.long, device=device)
        self.pos = torch.zeros((batch, 1), dtype=torch.long, device=device)
        self.cache_pos = torch.zeros(1, dtype=torch.long, device=device)
        self.step = torch.zeros(1, dtype=torch.long, device=device)
        self.tokens = torch.zeros((batch, new_tokens), dtype=torch.long, device=device)
        self.folded = cache == "folded"
        self.graph = None

    def _next_token(self, ids, pos, cache_pos):
        kwargs = {
            "input_ids": ids,
            "position_ids": pos,
            self.cache_kw: self.cache,
            "use_cache": True,
        }
        if self.has_cache_position:
            kwargs["cache_position"] = cache_pos
        if self.logits_kw:
            kwargs[self.logits_kw] = 1
        logits = self.model(**kwargs).logits[:, -1, :].float()
        if self.eos_token_id is not None:
            # Same effect as min_new_tokens in the earlier generate() benchmark.
            logits[:, self.eos_token_id] = float("-inf")
        return logits.argmax(dim=-1)

    def reset(self):
        if self.dynamic:
            self.cache = DynamicCache(config=self.model.config)
        else:
            self.cache.reset()

    def prefill(self):
        nxt = self._next_token(self.input_ids, self.prefill_pos, self.prefill_cache_pos)
        self.tokens[:, 0] = nxt
        self.ids.copy_(nxt.unsqueeze(1))
        self.pos.fill_(self.prompt)
        self.cache_pos.fill_(self.prompt)
        self.step.fill_(1)

    def decode_step(self):
        nxt = self._next_token(self.ids, self.pos, self.cache_pos)
        self.tokens.index_copy_(1, self.step, nxt.unsqueeze(1))
        self.ids.copy_(nxt.unsqueeze(1))
        self.pos.add_(1)
        self.cache_pos.add_(1)
        self.step.add_(1)

    def capture(self, warmup_steps=2):
        """Capture one decode step. Returns capture time in ms."""
        if self.dynamic:
            raise ValueError("a dynamic cache cannot be captured in a CUDA graph")
        start = time.perf_counter()
        self.reset()
        self.prefill()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(warmup_steps):
                self.decode_step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.decode_step()
        _synchronize()
        self.graph = graph
        return (time.perf_counter() - start) * 1000.0

    def run(self):
        """One full generation. Returns (ttft_s, decode_s, tokens on CPU)."""
        self.reset()
        _synchronize()
        start = time.perf_counter()
        self.prefill()
        _synchronize()
        prefill_done = time.perf_counter()
        for _ in range(self.new_tokens - 1):
            if self.graph is not None:
                self.graph.replay()
            else:
                self.decode_step()
        _synchronize()
        end = time.perf_counter()
        return prefill_done - start, end - prefill_done, self.tokens.cpu().clone()

    def release(self):
        self.graph = None
        self.cache = None
        if self.folded:
            disable_folded_kv(self.model)


@torch.inference_mode()
def generate(model, input_ids, max_new_tokens=64, eos_token_id=None, pad_token_id=None,
             kv_cache="static", use_graph=None):
    """Greedy generation for prompts of equal length (no padding). Returns the new tokens.

    ``kv_cache="folded"`` avoids the KV copy (see kv_cache.py). With ``eos_token_id``,
    everything after a sequence's first EOS is ``pad_token_id``, and decoding stops once
    every sequence is done.
    """
    if input_ids.dim() != 2 or max_new_tokens < 1:
        raise ValueError("need input_ids of shape [batch, prompt] and max_new_tokens >= 1")
    if use_graph is None:
        use_graph = input_ids.is_cuda and max_new_tokens > WARMUP_STEPS + 1
    runner = GreedyStaticRunner(model, input_ids, max_new_tokens, None, cache=kv_cache)
    try:
        done = 1
        if use_graph:
            # Capturing leaves the state right after the warm-up steps, so continue from there.
            runner.capture(WARMUP_STEPS)
            done += WARMUP_STEPS
        else:
            runner.reset()
            runner.prefill()
        while done < max_new_tokens:
            runner.graph.replay() if use_graph else runner.decode_step()
            done += 1
            if eos_token_id is not None and done % 16 == 0 and bool(
                    (runner.tokens[:, :done] == eos_token_id).any(1).all()):
                break
        tokens = runner.tokens[:, :done].clone()
    finally:
        runner.release()
    if eos_token_id is not None:
        ended = (tokens == eos_token_id).cumsum(1)
        after = (ended > 0) & ~((tokens == eos_token_id) & (ended == 1))
        tokens[after] = eos_token_id if pad_token_id is None else pad_token_id
        tokens = tokens[:, :int((~after).sum(1).max())]
    return tokens
