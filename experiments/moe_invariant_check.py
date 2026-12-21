"""Checks and timings of the invariant forward (moehotspot/invariant.py) on a real model and GPU.

Subcommands
  exact     The same sequences computed in different company. Reference: each sequence alone in one
            pass. Against it, for output logits and router logits of every completion position:
            decoding alone; decoding in left-padded batches with a dynamic and a static cache and in
            shuffled batches; a padded one-pass batch; prefill in two chunks; decoding with
            the moehotspot expert kernels. Pass: every bit equal. With --control the suite runs on
            stock, where it must find differences (otherwise it could not detect them).
  accuracy  Error of each replaced operation against FP64 on the model's own inputs, next to stock's.
  tune      Tile sizes: which ones give the same bits, and their time.
  speed     One-pass time by length, and decode time per token from a CUDA graph, against stock.
  bits      One pass of every sequence, stock and invariant, saved to compare GPU types (tools/gpu_bits_report.py).
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import hashlib
import json
import statistics
import time

import torch
import torch.nn.functional as F

import moehotspot
from moehotspot import invariant
from moehotspot.generation import GreedyStaticRunner, eos_ids


def load(args):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0},
                                                 low_cpu_mem_usage=True, local_files_only=True).eval()
    model.set_experts_implementation("grouped_mm")
    return model


def environment():
    import transformers
    import triton
    return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "triton": triton.__version__,
            "transformers": transformers.__version__}


def pinned_attention():
    """One SDPA backend, so that stock repeats itself (log section 127). No effect on the invariant path."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])


# ---------------------------------------------------------------- exact
class Recorder:
    """Router logits of every forward, as [batch, length, experts] per layer."""

    def __init__(self, model):
        self.calls, self.batch = [], 1
        self.handles = [layer.mlp.gate.register_forward_hook(self._keep) for layer in model.model.layers]
        self.layers = len(self.handles)

    def _keep(self, module, args, out):
        self.calls.append(out[0].view(self.batch, -1, out[0].shape[-1]))

    def take(self):
        """[layers, batch, length, experts] over all forwards since the last take, in token order."""
        steps = [torch.stack(self.calls[i:i + self.layers]) for i in range(0, len(self.calls), self.layers)]
        self.calls = []
        return torch.cat(steps, 2)


def left_pad(sequences):
    longest = max(len(s) for s in sequences)
    ids = torch.zeros(len(sequences), longest, dtype=torch.long, device=sequences[0].device)
    mask = torch.zeros_like(ids)
    for row, s in enumerate(sequences):
        ids[row, longest - len(s):] = s
        mask[row, longest - len(s):] = 1
    return ids, mask


@torch.inference_mode()
def run(model, recorder, sequences, steps, chunks, cache=None):
    """Forwards a left-padded batch in the given chunks of columns; keeps the last `steps` positions.

    chunks: lengths of consecutive forwards; they add up to the padded length minus the last token,
    which is never an input. Returns per sequence the FP32 logits [steps, V] and router logits
    [layers, steps-1, E].
    """
    ids, mask = left_pad(sequences)
    position = (mask.cumsum(1) - 1).clamp_min(0)
    recorder.batch = len(sequences)
    kept, start, total = [], 0, sum(chunks)
    assert total == ids.shape[1] - 1
    for n in chunks:
        kwargs = {} if cache is None else {"past_key_values": cache}
        if bool((mask == 0).any()):
            kwargs.update(attention_mask=mask[:, :start + n], position_ids=position[:, start:start + n])
        keep = max(0, start + n - (total - steps))  # positions of this forward that are scored
        out = model(ids[:, start:start + n], use_cache=cache is not None, logits_to_keep=max(1, keep), **kwargs)
        if keep:
            kept.append(out.logits[:, -keep:].float())
        start += n
    logits, router = torch.cat(kept, 1), recorder.take()[:, :, -(steps - 1):]
    return [(logits[b], router[:, b]) for b in range(len(sequences))]


def decode_chunks(length, steps):
    return [length - steps] + [1] * (steps - 1)


def suites(model, recorder, sequences, steps, batch, first_chunk=37):
    """Yields (name, results in the order of `sequences`). The first one is the reference."""
    from transformers import DynamicCache, StaticCache

    def dynamic():
        return DynamicCache(config=model.config)

    def batches(order, chunks_of, make_cache):
        results = [None] * len(sequences)
        for at in range(0, len(order), batch):
            rows = order[at:at + batch]
            group = [sequences[i] for i in rows]
            length = max(len(s) for s in group)
            cache = make_cache(length) if make_cache else None
            for i, result in zip(rows, run(model, recorder, group, steps, chunks_of(length), cache)):
                results[i] = result
        return results

    def alone(chunks_of, make_cache):
        return [run(model, recorder, [s], steps, chunks_of(len(s)), make_cache(len(s)) if make_cache else None)[0]
                for s in sequences]
    order = list(range(len(sequences)))
    shuffled = torch.randperm(len(sequences), generator=torch.Generator().manual_seed(1)).tolist()
    one = lambda length: [length - 1]
    decoding = lambda length: decode_chunks(length, steps)
    yield "one pass, alone", alone(one, None)
    yield "one pass, alone, again", alone(one, None)
    yield "decoding, alone", alone(decoding, lambda n: dynamic())
    yield f"decoding, batches of {batch}", batches(order, decoding, lambda n: dynamic())
    yield f"decoding, batches of {batch}, shuffled", batches(shuffled, decoding, lambda n: dynamic())
    yield f"decoding, batches of {batch}, static cache", batches(
        order, decoding, lambda n: StaticCache(config=model.config, max_cache_len=n + 40))
    yield f"one pass, batches of {batch}", batches(order, one, None)
    yield "prefill in two chunks", alone(lambda n: [first_chunk, n - 1 - first_chunk], lambda n: dynamic())
    moehotspot.patch(model)
    yield f"decoding, batches of {batch}, moehotspot experts", batches(order, decoding, lambda n: dynamic())
    moehotspot.unpatch(model)


def compare(reference, results):
    """Bitwise equality per sequence; and how far apart the two are: the log-prob of the reference's
    most likely token, and KL(reference || result) over the vocabulary."""
    pairs = list(zip(reference, results))
    gaps, kl = [], []
    for (a, _), (b, _) in pairs:
        la, lb = F.log_softmax(a, -1), F.log_softmax(b, -1)
        top = la.argmax(-1, keepdim=True)
        gaps.append((la - lb).gather(-1, top).abs())
        kl.append((la.double().exp() * (la.double() - lb.double())).sum(-1))
    gaps, kl = torch.cat(gaps), torch.cat(kl)
    return {"sequences": len(pairs), "logits_equal": sum(torch.equal(a[0], b[0]) for a, b in pairs),
            "router_equal": sum(torch.equal(a[1], b[1]) for a, b in pairs),
            "positions_equal": statistics.mean((a[0] == b[0]).all(-1).double().mean().item() for a, b in pairs),
            "top1_logprob_gap_mean": float(gaps.mean()), "top1_logprob_gap_max": float(gaps.max()),
            "kl_mean": float(kl.mean())}


def long_sequences(prompts, n, length):
    """n windows of the concatenated prompts, of length - 2, length - 1, ... tokens (across a tile boundary)."""
    pool = torch.cat([torch.as_tensor(p) for p in prompts])
    windows = [pool[i * 97:i * 97 + length + i - 2] for i in range(n)]
    if any(len(w) != length + i - 2 for i, w in enumerate(windows)):
        raise ValueError(f"{len(pool)} prompt tokens are too few for {n} sequences of about {length}")
    return [w.cuda() if torch.cuda.is_available() else w for w in windows]


def fingerprint(sequence, logits, router):
    """What another GPU must reproduce: a hash of all output logits, the router logits, each next token's log-prob."""
    raw = logits.contiguous().cpu()
    chosen = F.log_softmax(logits, -1).gather(-1, sequence[-len(logits):, None].to(logits.device))[:, 0]
    return {"logits_sha256": hashlib.sha256(raw.numpy().tobytes()).hexdigest(), "router": router.cpu(), "logp": chosen.cpu()}


def cmd_bits(args):
    model = load(args)
    prompts = [torch.tensor(p) for p in torch.load(args.prompts, weights_only=False)["prompt_ids"]][:args.n]
    tokens = torch.load(args.gen, weights_only=False)["gen"][("stock", 1, "sample", 0, 128)]["tokens"][:args.n]
    sequences = [torch.cat([p, t[:args.steps]]).to(model.device) for p, t in zip(prompts, tokens)]
    recorder, saved = Recorder(model), {}
    with pinned_attention():
        for mode in ("stock", "kernels"):
            if mode != "stock":
                invariant.patch_invariant(model, mode)
            saved[mode] = [fingerprint(s, *run(model, recorder, [s], args.steps, [len(s) - 1])[0]) for s in sequences]
    torch.save({"model": args.model, "env": environment(), "top_k": model.config.num_experts_per_tok,
                "tokens": [s.cpu() for s in sequences], "forwards": saved}, args.out)
    print(f"saved {len(sequences)} sequences, stock and kernels, to {args.out}")


def cmd_exact(args):
    model = load(args)
    saved = torch.load(args.gen, weights_only=False) if args.gen else None
    prompts = [torch.tensor(p) for p in torch.load(args.prompts, weights_only=False)["prompt_ids"]][:args.n]
    with pinned_attention():
        if saved:
            tokens = saved["gen"][("stock", 1, "sample", 0, 128)]["tokens"][:args.n]
        else:  # greedy continuations, only to have real text to score
            tokens = [moehotspot.generate(model, p[None].cuda(), args.steps, use_graph=False)[0].cpu() for p in prompts]
        sequences = [torch.cat([p, t[:args.steps]]).cuda() for p, t in zip(prompts, tokens)]
        if args.length:
            sequences = long_sequences(torch.load(args.prompts, weights_only=False)["prompt_ids"], args.n, args.length)
        recorder = Recorder(model)
        # How far the invariant forward is from stock, next to how far stock's own two paths are apart.
        report, reference, distance = {}, None, {}
        stock = [run(model, recorder, [s], args.steps, [len(s) - 1])[0] for s in sequences]
        if not args.control:
            from transformers import DynamicCache
            decoded = [run(model, recorder, [s], args.steps, decode_chunks(len(s), args.steps),
                           DynamicCache(config=model.config))[0] for s in sequences]
            distance["stock one pass to stock decoding"] = compare(stock, decoded)
            invariant.patch_invariant(model, args.mode)
        for name, results in suites(model, recorder, sequences, args.steps, args.batch):
            if reference is None:
                reference = results
                distance["stock one pass to this one pass"] = compare(stock, results)
                print(json.dumps(distance), flush=True)
                continue
            report[name] = compare(reference, results)
            print(name, json.dumps(report[name]), flush=True)
    exact = all(r["logits_equal"] == r["router_equal"] == r["sequences"] for r in report.values())
    json.dump({"model": args.model, "mode": "stock" if args.control else args.mode, "control": args.control, "env": environment(), "steps": args.steps,
               "batch": args.batch, "lengths": [len(s) for s in sequences], "exact": exact, "suites": report, "distance": distance},
              open(args.out, "w"), indent=1)
    if args.control:
        print("CONTROL (stock):", "differences found, as it must" if not exact else "NO DIFFERENCE: the suite detects nothing")
        raise SystemExit(int(exact))
    print(f"INVARIANT ({args.mode}): every bit equal in every suite:", exact)
    raise SystemExit(0 if exact else 3)


# ---------------------------------------------------------------- accuracy and tiles on captured inputs
@torch.inference_mode()
def capture(model, ids, layers):
    """Inputs of the replaced operations in one stock one-pass forward."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    saved, handles = {}, []

    def keep(key):
        return lambda module, args: saved.__setitem__(key, (args[0].reshape(-1, args[0].shape[-1]).clone(), module.weight))
    for i in layers:
        block = model.model.layers[i]
        for leaf in ("q_proj", "k_proj", "v_proj", "o_proj"):
            handles.append(getattr(block.self_attn, leaf).register_forward_pre_hook(keep((leaf, i))))
        handles.append(block.mlp.gate.register_forward_pre_hook(keep(("router", i))))
        handles.append(block.input_layernorm.register_forward_pre_hook(keep(("norm", i))))
    handles.append(model.lm_head.register_forward_pre_hook(keep(("lm_head", len(model.model.layers)))))
    stock = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def attention(module, q, k, v, mask, **kwargs):
        out = stock(module, q, k, v, mask, **kwargs)
        if module.layer_idx in layers:
            saved[("attention", module.layer_idx)] = (q.clone(), k.clone(), v.clone(), kwargs["scaling"], out[0].clone())
        return out
    ALL_ATTENTION_FUNCTIONS["sdpa"] = attention
    try:
        model(ids, use_cache=False, logits_to_keep=64)
    finally:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = stock
        for h in handles:
            h.remove()
    return saved


def real_text(args, length):
    pool = torch.cat([torch.tensor(p) for p in torch.load(args.prompts, weights_only=False)["prompt_ids"]])
    while len(pool) < length:
        pool = torch.cat([pool, pool])
    return pool[:length][None].cuda()


def exact_attention(q, k, v, scale):
    """FP64, one query head at a time to bound memory."""
    groups, length = q.shape[1] // k.shape[1], q.shape[2]
    future = torch.ones(length, length, dtype=torch.bool, device=q.device).triu(1)
    heads = []
    for h in range(q.shape[1]):
        key, value = k[0, h // groups].double(), v[0, h // groups].double()
        heads.append((q[0, h].double() @ key.T * scale).masked_fill_(future, float("-inf")).softmax(-1) @ value)
    return torch.stack(heads, 1)[None]


def row_errors(got, reference):
    got, reference = (t.reshape(-1, t.shape[-1]) for t in (got.double(), reference))
    error = (got - reference).norm(dim=-1) / reference.norm(dim=-1)
    return {"mean": float(error.mean()), "p99.9": float(error.quantile(0.999)), "max": float(error.max())}


def pick_layers(model):
    n = len(model.model.layers)
    return sorted({0, n // 2, n - 1})


@torch.inference_mode()
def cmd_accuracy(args):
    model = load(args)
    rows = []
    for (name, layer), saved in capture(model, real_text(args, args.length), pick_layers(model)).items():
        if name == "attention":
            q, k, v, scale, stock = saved
            first, end = invariant.key_ranges(None, q.shape[2], k.shape[2], 1, q.device)
            ours, reference = invariant.attention(q, k, v, first, end, scale), exact_attention(q, k, v, scale)
        elif name == "norm":
            x, w = saved
            eps = model.config.rms_norm_eps
            stock, ours = invariant._stock_rms_norm(x, w, eps), invariant.rms_norm(x, w, eps)
            reference = w.double() * x.double() / (x.double().pow(2).mean(-1, keepdim=True) + eps).sqrt()
        else:
            x, w = saved
            stock, ours, reference = F.linear(x, w), invariant.linear(x, w), x.double() @ w.double().T
        rows.append({"operation": name, "layer": layer, "rows": args.length, "stock": row_errors(stock, reference),
                     "ours": row_errors(ours, reference)})
        if name not in ("attention", "norm"):
            rows[-1]["grouped_mm"] = row_errors(invariant.grouped_linear(x, w), reference)
        print(json.dumps(rows[-1]), flush=True)
    json.dump({"model": args.model, "env": environment(), "rows": rows}, open(args.out, "w"), indent=1)


def milliseconds(call, repeats=15):
    for _ in range(3):
        call()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        call()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times)


@torch.inference_mode()
def cmd_tune(args):
    model = load(args)
    saved = capture(model, real_text(args, args.length), pick_layers(model)[:1])
    results, default = [], (64, 128, 64)
    for (name, layer), inputs in saved.items():
        if name in ("k_proj", "v_proj"):
            continue
        if name == "attention":
            q, k, v, scale, _ = inputs
            for rows in (1, 64, args.length):
                first, end = invariant.key_ranges(None, args.length, args.length, 1, q.device)
                query, tail = q[:, :, -rows:], end[:, -rows:].contiguous()
                base = invariant.attention(query, k, v, first, tail, scale)
                for block_q in (16, 32, 64, 128):
                    for block_kv in (32, 64, 128):
                        call = lambda: invariant.attention(query, k, v, first, tail, scale, block_q, block_kv)
                        results.append({"operation": name, "rows": rows, "tiles": [block_q, block_kv],
                                        "same_bits": bool(torch.equal(call(), base)), "ms": milliseconds(call)})
            continue
        x, w = inputs
        if name == "norm":
            eps = model.config.rms_norm_eps
            for rows in (1, 16, 64, args.length):
                for label, call in (("stock", lambda: invariant._stock_rms_norm(x[:rows], w, eps)),
                                    ("ours", lambda: invariant.rms_norm(x[:rows], w, eps))):
                    results.append({"operation": name, "rows": rows, "tiles": label, "ms": milliseconds(call),
                                    "same_bits": bool(torch.equal(call(), invariant.rms_norm(x[:rows], w, eps)))})
            continue
        for rows in (1, 16, 64, args.length):
            if rows > len(x):
                continue
            part = x[:rows]
            base = invariant.linear(part, w, default)
            results.append({"operation": name, "rows": rows, "tiles": "stock", "ms": milliseconds(lambda: F.linear(part, w)),
                            "same_bits": bool(torch.equal(F.linear(part, w), base))})
            results.append({"operation": name, "rows": rows, "tiles": "grouped_mm",
                            "ms": milliseconds(lambda: invariant.grouped_linear(part, w)),
                            "same_bits": bool(torch.equal(invariant.grouped_linear(part, w), base))})
            for block in ((16, 64, 64), (16, 128, 64), (16, 128, 128), (32, 128, 64), (64, 64, 64), (64, 128, 32),
                          (64, 128, 64), (64, 128, 128), (64, 256, 64), (128, 128, 64), (128, 128, 128)):
                call = lambda: invariant.linear(part, w, block)
                results.append({"operation": name, "rows": rows, "tiles": list(block),
                                "same_bits": bool(torch.equal(call(), base)), "ms": milliseconds(call)})
    for r in results:
        print(json.dumps(r))
    json.dump({"model": args.model, "env": environment(), "length": args.length, "results": results},
              open(args.out, "w"), indent=1)


# ---------------------------------------------------------------- speed
MODES = ("stock", *invariant.MODES)


def switch(model, mode, experts=False):
    """Stock or one of the invariant modes; optionally the moehotspot expert kernels (decode-sized calls)."""
    moehotspot.unpatch(model)
    invariant.unpatch_invariant(model)
    if mode != "stock":
        invariant.patch_invariant(model, mode)
    if experts:
        moehotspot.patch(model)


@torch.inference_mode()
def cmd_speed(args):
    model, results = load(args), []
    eos = eos_ids(model)
    for length in args.lengths:
        ids = real_text(args, length)
        for mode in (*MODES, "stock"):  # stock first and last: drift would show as a difference
            switch(model, mode)
            ms = milliseconds(lambda: model(ids, use_cache=False, logits_to_keep=128))
            results.append({"what": "one pass", "mode": mode, "length": length, "ms": ms})
            print(results[-1], flush=True)
    for batch in args.batches:
        ids = real_text(args, 128 * batch).view(batch, 128)
        for mode, experts in ((m, e) for m in MODES for e in (False, True)):
            switch(model, mode, experts)
            runner = GreedyStaticRunner(model, ids, args.steps, eos)
            runner.capture()
            times = [runner.run()[1] / (args.steps - 1) * 1000 for _ in range(4)][1:]
            runner.release()
            results.append({"what": "decode", "mode": mode, "moehotspot_experts": experts, "batch": batch,
                             "ms_per_token": statistics.median(times)})
            print(results[-1], flush=True)
            torch.cuda.empty_cache()
    json.dump({"model": args.model, "env": environment(), "results": results}, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    commands = {"exact": cmd_exact, "accuracy": cmd_accuracy, "tune": cmd_tune, "speed": cmd_speed, "bits": cmd_bits}
    for name in commands:
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--prompts", required=True)
        p.add_argument("--out", required=True)
        if name == "exact":
            p.add_argument("--gen", help="saved generations of moe_rl_study.py; without it, greedy continuations")
            p.add_argument("--n", type=int, default=64)
            p.add_argument("--batch", type=int, default=16)
            p.add_argument("--length", type=int, help="score long contexts of about this many tokens instead")
            p.add_argument("--mode", choices=list(invariant.MODES), default="kernels")
            p.add_argument("--control", action="store_true", help="run on stock: differences must be found")
        if name in ("accuracy", "tune"):
            p.add_argument("--length", type=int, default=1024)
        if name == "bits":
            p.add_argument("--gen", required=True, help="the same sequences on every GPU")
            p.add_argument("--n", type=int, default=64)
        if name in ("exact", "speed", "bits"):
            p.add_argument("--steps", type=int, default=64)
        if name == "speed":
            p.add_argument("--lengths", type=int, nargs="+", default=[256, 1024, 4096, 8192])
            p.add_argument("--batches", type=int, nargs="*", default=[1, 16, 64], help="no value: one pass only")
    args = ap.parse_args()
    commands[args.cmd](args)


if __name__ == "__main__":
    main()
