"""Section 127: sampler vs trainer mismatch at research scale (main venv, Transformers 5.22.2).

Subcommands
  phase0   - root cause of stock decode non-repeatability. Under one numeric setting: teacher-forced
             decode of saved sequences 3 times (bitwise equal?), first differing tensor between two runs
             (forward hooks on every submodule), ours vs stock decode, our MoE vs stock MoE on the very
             same inputs inside a stock decode (MoE swap alone), per-step decode time.
  generate - HF samplers (stock, ours) on the GSM8K prompts: batch 16 (128 prompts) and batch 1
             (first 64), greedy and temperature 1 (3 seeds); 128 new tokens, plus 512 for seed 0.
             Records each chosen token's log-prob from the logits it was chosen from, and router
             logits for the seed-0 128-token runs.
  score    - trainers on every generated sequence, batch 1, stock Transformers:
             T1 one forward pass over prompt + completion (router logits recorded for the seed-0
             128-token sets); T2 teacher-forced decode (prefill + token by token, KV cache) on the
             batch-1 seed-0 128-token sets (router logits recorded).

Numeric setting (--setting): default | det | sdpa-math | sdpa-flash | sdpa-efficient | eager-attn |
static-cache, combinable with '+'. det = torch.use_deterministic_algorithms(True, warn_only=True);
the job also exports CUBLAS_WORKSPACE_CONFIG=:4096:8 for any setting containing det.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import contextlib
import json
import os
import time

import torch
import torch.nn.functional as F

MODEL = f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1"


# ---------------------------------------------------------------- settings
class Setting:
    def __init__(self, name):
        self.name = name
        self.parts = set(name.split("+")) - {"default"}
        known = {"det", "sdpa-math", "sdpa-flash", "sdpa-efficient", "eager-attn", "static-cache"}
        assert self.parts <= known, self.parts - known
        if "det" in self.parts:
            assert os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "export CUBLAS_WORKSPACE_CONFIG=:4096:8"
            torch.use_deterministic_algorithms(True, warn_only=True)
        self.static = "static-cache" in self.parts

    def ctx(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        for part, backend in (("sdpa-math", SDPBackend.MATH), ("sdpa-flash", SDPBackend.FLASH_ATTENTION),
                              ("sdpa-efficient", SDPBackend.EFFICIENT_ATTENTION)):
            if part in self.parts:
                return sdpa_kernel([backend])
        return contextlib.nullcontext()

    def load(self, path):
        from transformers import AutoModelForCausalLM
        kw = {"attn_implementation": "eager"} if "eager-attn" in self.parts else {}
        return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0},
                                                    low_cpu_mem_usage=True, local_files_only=True, **kw).eval()

    def new_cache(self, model, batch, max_len):
        if not self.static:
            return None
        from transformers import StaticCache
        try:
            return StaticCache(config=model.config, max_cache_len=max_len)
        except TypeError:
            return StaticCache(config=model.config, max_batch_size=batch, max_cache_len=max_len,
                               device="cuda", dtype=torch.bfloat16)


def patch_ours(model, batch):
    from mixtral_cuda_graph_decode_benchmark import make_hybrid_forward
    from mixtral_triton_generation_benchmark import patch_all_experts
    originals = patch_all_experts(model, execution="adaptive-all-fused", combine_mode="fp32",
                                  packing="padded-vectorized", block_m=32, block_n=128, block_k=64,
                                  num_warps=4, adaptive_threshold=128, validate_routes=False)
    for experts, stock_forward in originals:
        experts.forward = make_hybrid_forward(stock_forward, experts.forward, 128, 64, batch)
    return originals


def restore(orig):
    from mixtral_triton_generation_benchmark import restore_experts
    restore_experts(orig)


class RouterRecorder:
    """Appends each router call's logits [rows, 8] (FP32 copy on CPU) per layer."""

    def __init__(self, model):
        self.logs = {}
        self.on = True
        moe = [getattr(layer, "mlp", None) or layer.block_sparse_moe for layer in model.model.layers]
        self.handles = [m.gate.register_forward_hook(self._hook(i)) for i, m in enumerate(moe)]

    def _hook(self, i):
        def f(m, a, o):
            if self.on:
                x = o[0] if isinstance(o, tuple) else o
                self.logs.setdefault(i, []).append(x.detach().float().cpu())
        return f

    def clear(self):
        self.logs = {}

    def remove(self):
        for h in self.handles:
            h.remove()


# ---------------------------------------------------------------- core loops
def gumbel(seed, prompt_idx, step, vocab):
    g = torch.Generator(device="cuda").manual_seed(seed * 1_000_003 + int(prompt_idx) * 1009 + step)
    u = torch.rand(vocab, generator=g, device="cuda").clamp_(1e-20, 1 - 1e-7)
    return -torch.log(-torch.log(u))


@torch.inference_mode()
def sample(model, setting, prompts, rows, steps, mode, seed, rec=None):
    """prompts: list of 1-D CPU tensors (variable length), rows: their prompt indices.
    Left-padded batch with attention mask and position ids when lengths differ.
    Returns tokens, logp [B, steps] and, with rec, router logits [B, layers, steps-1, 8]."""
    B = len(prompts)
    P = max(len(p) for p in prompts)
    ids = torch.full((B, P), 0, dtype=torch.long)
    mask = torch.zeros(B, P, dtype=torch.long)
    for b, p in enumerate(prompts):
        ids[b, P - len(p):] = p
        mask[b, P - len(p):] = 1
    ids, mask = ids.cuda(), mask.cuda()
    padded = bool((mask == 0).any())
    kw = {}
    if padded:
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        kw = {"attention_mask": mask, "position_ids": pos}
    cache = setting.new_cache(model, B, P + steps + 1)
    vocab = model.config.vocab_size
    with setting.ctx():
        if rec is not None:
            rec.clear()
        out = model(input_ids=ids, use_cache=True, past_key_values=cache, **kw)
        cache = out.past_key_values
        logits = out.logits[:, -1, :].float()
        toks, lps = [], []
        for t in range(steps):
            logp = F.log_softmax(logits, dim=-1)
            if mode == "greedy":
                tok = logits.argmax(-1)
            else:
                noise = torch.stack([gumbel(seed, r, t, vocab) for r in rows])
                tok = (logp + noise).argmax(-1)
            toks.append(tok)
            lps.append(logp.gather(-1, tok[:, None])[:, 0])
            if t == steps - 1:
                break
            if padded:
                mask = torch.cat([mask, mask.new_ones(B, 1)], 1)
                kw = {"attention_mask": mask, "position_ids": (mask.sum(-1, keepdim=True) - 1)}
            out = model(input_ids=tok[:, None], past_key_values=cache, use_cache=True, **kw)
            cache = out.past_key_values
            logits = out.logits[:, -1, :].float()
    router = None
    if rec is not None:
        router = torch.stack([torch.stack(rec.logs[l][1:], 1) for l in range(len(rec.logs))], 1)
        assert router.shape[:3] == (B, len(rec.logs), steps - 1), router.shape
    return torch.stack(toks, 1).cpu(), torch.stack(lps, 1).cpu(), router


@torch.inference_mode()
def one_pass(model, setting, prompt, toks, rec=None):
    ids = torch.cat([prompt, toks]).cuda()[None]
    P, S = len(prompt), len(toks)
    with setting.ctx():
        if rec is not None:
            rec.clear()
        logits = model(input_ids=ids).logits[0].float()
    logp = F.log_softmax(logits[P - 1:P - 1 + S], -1).gather(-1, ids[0, P:P + S, None])[:, 0].cpu()
    router = None
    if rec is not None:
        router = torch.stack([rec.logs[l][0][P:P + S - 1] for l in range(len(rec.logs))])  # [layers, S-1, 8]
    return logp, router


@torch.inference_mode()
def decode_forced(model, setting, prompts, toks, rec=None):
    """Teacher-forced decode, equal-length prompts [B, P], toks [B, S] (CPU)."""
    p, tk = prompts.cuda(), toks.cuda()
    B, S = tk.shape
    cache = setting.new_cache(model, B, p.shape[1] + S + 1)
    with setting.ctx():
        if rec is not None:
            rec.clear()
        out = model(input_ids=p, use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        lps = []
        for t in range(S):
            logp = F.log_softmax(out.logits[:, -1, :].float(), -1)
            lps.append(logp.gather(-1, tk[:, t:t + 1])[:, 0])
            if t < S - 1:
                out = model(input_ids=tk[:, t:t + 1], past_key_values=cache, use_cache=True)
                cache = out.past_key_values
    router = None
    if rec is not None:
        router = torch.stack([torch.stack(rec.logs[l][1:], 1) for l in range(len(rec.logs))], 1)
    return torch.stack(lps, 1).cpu(), router


# ---------------------------------------------------------------- phase 0
class TensorTrace:
    """Records the first tensor output of every submodule (and the input of o_proj = attention core)."""

    def __init__(self, model, max_calls):
        self.items = []
        self.max_calls = max_calls
        self.handles = []
        for name, m in model.named_modules():
            if name == "" or isinstance(m, torch.nn.ModuleList):
                continue
            self.handles.append(m.register_forward_hook(self._hook(name)))
            if name.endswith("o_proj"):
                self.handles.append(m.register_forward_pre_hook(self._pre(name.replace("o_proj", "attn_core"))))

    def _store(self, name, x):
        while isinstance(x, (tuple, list)) and x:
            x = x[0]
        if torch.is_tensor(x) and len(self.items) < self.max_calls:
            self.items.append((name, x.detach().to("cpu", copy=True)))

    def _hook(self, name):
        return lambda m, a, o: self._store(name, o)

    def _pre(self, name):
        return lambda m, a: self._store(name, a)

    def remove(self):
        for h in self.handles:
            h.remove()


def first_diff(a, b):
    for i, ((na, xa), (nb, xb)) in enumerate(zip(a, b)):
        assert na == nb, (i, na, nb)
        if xa.shape != xb.shape or not torch.equal(xa, xb):
            d = float((xa.float() - xb.float()).abs().max()) if xa.shape == xb.shape else None
            return {"call": i, "module": na, "max_abs": d, "of_calls": len(a)}
    return None


def cmd_phase0(args):
    setting = Setting(args.setting)
    res = {"setting": args.setting, "deterministic_warnings": []}
    saved = torch.load(args.seqs, weights_only=False)
    prompts = saved["prompt_ids"][:args.n]
    toks = saved["gen"][("stock", 1, "greedy")]["tokens"][:args.n, :args.steps]
    t0 = time.time()
    model = setting.load(args.model)
    res["load_s"] = time.time() - t0
    try:
        # 1. repeatability: 3 runs of teacher-forced decode at batch 1, and 3 at batch n
        runs = [torch.cat([decode_forced(model, setting, prompts[i:i + 1], toks[i:i + 1])[0]
                           for i in range(len(prompts))]) for _ in range(3)]
        res["repeat_b1"] = [bool(torch.equal(runs[0], r)) for r in runs[1:]]
        res["repeat_b1_max_abs"] = max(float((runs[0] - r).abs().max()) for r in runs[1:])
        res["repeat_b1_pct_tokens_differ"] = max(float(100 * (runs[0] != r).double().mean()) for r in runs[1:])
        runsB = [decode_forced(model, setting, prompts, toks)[0] for _ in range(3)]
        res["repeat_bN"] = [bool(torch.equal(runsB[0], r)) for r in runsB[1:]]
        one = [torch.stack([one_pass(model, setting, prompts[i], toks[i])[0] for i in range(len(prompts))])
               for _ in range(2)]
        res["one_pass_repeat"] = bool(torch.equal(one[0], one[1]))
        res["decode_b1_vs_one_pass_max_abs"] = float((runs[0] - one[0]).abs().max())
        # 2. first differing tensor between two identical decode runs (sequence 0, first steps)
        traces = []
        for _ in range(2):
            tr = TensorTrace(model, args.max_calls)
            decode_forced(model, setting, prompts[:1], toks[:1, :args.trace_steps])
            tr.remove()
            traces.append(tr.items)
        res["first_diff"] = first_diff(*traces)
        if res["first_diff"]:
            i = res["first_diff"]["call"]
            res["first_diff_context"] = [n for n, _ in traces[0][max(0, i - 6):i + 1]]
        del traces
        # 3. ours vs stock decode, and our MoE vs stock MoE on the same inputs
        for b in (1, len(prompts)):
            orig = patch_ours(model, b)
            try:
                if b == 1:
                    ours = torch.cat([decode_forced(model, setting, prompts[i:i + 1], toks[i:i + 1])[0]
                                      for i in range(len(prompts))])
                    ref = runs[0]
                else:
                    ours = decode_forced(model, setting, prompts, toks)[0]
                    ref = runsB[0]
                res[f"ours_vs_stock_decode_b{b}"] = {"equal": bool(torch.equal(ours, ref)),
                                                     "max_abs": float((ours - ref).abs().max()),
                                                     "pct_tokens_differ": float(100 * (ours != ref).double().mean())}
                stats = {"decode_calls": 0, "decode_equal": 0, "prefill_calls": 0, "prefill_equal": 0}
                for experts, stock_fwd in orig:
                    ours_fwd = experts.forward

                    def both(h, idx, w, _s=stock_fwd, _o=ours_fwd):
                        s = _s(h, idx, w)
                        o = _o(h, idx, w)
                        kind = "decode" if h.shape[0] <= b else "prefill"
                        stats[f"{kind}_calls"] += 1
                        stats[f"{kind}_equal"] += int(torch.equal(s, o))
                        return s
                    experts.forward = both
                if b == 1:
                    for i in range(len(prompts)):
                        decode_forced(model, setting, prompts[i:i + 1], toks[i:i + 1])
                else:
                    decode_forced(model, setting, prompts, toks)
                res[f"moe_swap_alone_b{b}"] = stats
            finally:
                restore(orig)
        # 4. per-step decode time (eager), stock and ours, batch 1 and n
        tp = {}
        for impl in ("stock", "ours"):
            for b in (1, len(prompts)):
                orig = patch_ours(model, b) if impl == "ours" else None
                try:
                    times = []
                    with setting.ctx(), torch.inference_mode():
                        cache = setting.new_cache(model, b, prompts.shape[1] + 80)
                        out = model(input_ids=prompts[:b].cuda(), use_cache=True, past_key_values=cache)
                        cache = out.past_key_values
                        tok = out.logits[:, -1].argmax(-1, keepdim=True)
                        for s in range(70):
                            torch.cuda.synchronize()
                            t1 = time.perf_counter()
                            out = model(input_ids=tok, past_key_values=cache, use_cache=True)
                            cache = out.past_key_values
                            tok = out.logits[:, -1].argmax(-1, keepdim=True)
                            torch.cuda.synchronize()
                            if s >= 6:
                                times.append(time.perf_counter() - t1)
                    tp[f"{impl}_b{b}_ms"] = 1000 * sorted(times)[len(times) // 2]
                finally:
                    if orig:
                        restore(orig)
        res["decode_step_ms"] = tp
    except Exception as error:  # keep what was measured; the job reads 'error'
        import traceback
        res["error"] = f"{type(error).__name__}: {error}"
        traceback.print_exc()
    res["repeatable"] = bool(res.get("repeat_b1") and all(res["repeat_b1"]) and all(res.get("repeat_bN", [False])))
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- phase 1
CONFIGS_B16 = [("greedy", 0, 128), ("sample", 0, 128), ("sample", 1, 128), ("sample", 2, 128), ("sample", 0, 512)]
CONFIGS_B1 = [("greedy", 0, 128), ("sample", 0, 128)]


def cmd_generate(args):
    setting = Setting(args.setting)
    data = torch.load(args.prompts, weights_only=False)
    prompts = [torch.tensor(p) for p in data["prompt_ids"]]
    model = setting.load(args.model)
    rec = RouterRecorder(model)
    res = {"setting": args.setting, "gen": {}}
    for sampler in ("stock", "ours"):
        for batch, configs, n in ((16, CONFIGS_B16, len(prompts)), (1, CONFIGS_B1, args.n_b1)):
            orig = patch_ours(model, batch) if sampler == "ours" else None
            try:
                for mode, seed, steps in configs:
                    want_router = (seed == 0 and steps == 128 and mode == "sample")
                    rec.on = want_router
                    T, L, R = [], [], []
                    t0 = time.time()
                    for s in range(0, n, batch):
                        rows = list(range(s, min(s + batch, n)))
                        t, l, r = sample(model, setting, [prompts[i] for i in rows], rows, steps, mode, seed,
                                         rec if want_router else None)
                        T.append(t)
                        L.append(l)
                        if r is not None:
                            R.append(r.half())
                    key = (sampler, batch, mode, seed, steps)
                    res["gen"][key] = {"tokens": torch.cat(T), "logp": torch.cat(L),
                                       "router": torch.cat(R) if R else None, "seconds": time.time() - t0}
                    print(f"{key} {time.time() - t0:.0f}s", flush=True)
            finally:
                if orig:
                    restore(orig)
    rec.remove()
    torch.save(res, args.out)
    print("Saved", args.out)


def cmd_score(args):
    setting = Setting(args.setting)
    data = torch.load(args.prompts, weights_only=False)
    prompts = [torch.tensor(p) for p in data["prompt_ids"]]
    gens = {}
    for f in args.gen:
        gens.update(torch.load(f, weights_only=False)["gen"])
    model = setting.load(args.model)
    rec = RouterRecorder(model)
    res = {"setting": args.setting, "T1": {}, "T1_router": {}, "T2": {}, "T2_router": {}, "keys": sorted(gens, key=str)}
    for key in sorted(gens, key=str):
        d = gens[key]
        n = d["tokens"].shape[0]
        want_router = key[2:] == ("sample", 0, 128)
        rec.on = want_router
        lp, rt = [], []
        t0 = time.time()
        for i in range(n):
            l, r = one_pass(model, setting, prompts[i], d["tokens"][i], rec if want_router else None)
            lp.append(l)
            if r is not None:
                rt.append(r.half())
        res["T1"][key] = torch.stack(lp)
        if rt:
            res["T1_router"][key] = torch.stack(rt)
        if key[1] == 1 and key[2:] == ("sample", 0, 128):
            rec.on = True
            lp, rt = [], []
            for i in range(n):
                l, r = decode_forced(model, setting, prompts[i][None], d["tokens"][i:i + 1], rec)
                lp.append(l)
                rt.append(r.half())
            res["T2"][key] = torch.cat(lp)
            res["T2_router"][key] = torch.cat(rt)
        print(f"scored {key} {time.time() - t0:.0f}s", flush=True)
    # trainer repeatability
    key = ("stock", 16, "sample", 0, 128)
    if key in gens:
        rec.on = False
        again = torch.stack([one_pass(model, setting, prompts[i], gens[key]["tokens"][i])[0] for i in range(16)])
        res["T1_repeat_equal"] = bool(torch.equal(again, res["T1"][key][:16]))
    rec.remove()
    torch.save(res, args.out)
    print("Saved", args.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p0 = sub.add_parser("phase0")
    p0.add_argument("--seqs", default="logs/rl_26528100/score.pt")
    p0.add_argument("--n", type=int, default=4)
    p0.add_argument("--steps", type=int, default=128)
    p0.add_argument("--trace-steps", type=int, default=24)
    p0.add_argument("--max-calls", type=int, default=200000)
    g = sub.add_parser("generate")
    g.add_argument("--n-b1", type=int, default=64)
    s = sub.add_parser("score")
    s.add_argument("--gen", nargs="+", required=True)
    for p in (g, s):
        p.add_argument("--prompts", default="logs/gsm8k_prompts.pt")
    for p in (p0, g, s):
        p.add_argument("--model", default=MODEL)
        p.add_argument("--setting", default="default")
        p.add_argument("--out", required=True)
    args = ap.parse_args()
    {"phase0": cmd_phase0, "generate": cmd_generate, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
