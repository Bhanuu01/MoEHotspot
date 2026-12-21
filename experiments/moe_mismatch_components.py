"""Which component makes a one-pass forward disagree with token-by-token decoding?

T1 is a trainer's forward: prompt + completion in one pass. T2 is the sampler's arithmetic: prefill
the prompt, then one token at a time with a KV cache. Section 127 measured T1 against T2; this script
splits the difference by component. A one-pass forward is run with chosen components switched to the
decode arithmetic: the component is called once on the prompt rows and then once per token, exactly
as decoding calls it, while the data flow stays one pass.

    attn     the attention core (scaled_dot_product_attention), one query row at a time
    qkv, o   the attention projections; head = lm_head
    router   the gate (linear, softmax, top-k)
    experts  the expert layer
    norm     every RMSNorm

Closure check: with every component switched, the forward must equal T2 bit for bit (router logits
and output logits). Then nothing outside the list (rotary embedding, residual adds) matters. The norms
are in the list because the check failed without them.

Effects of single components saturate and do not add up (any change grows through the layers), so
four reference arms go with the breakdown:

    repeat-T1, repeat-T2   the same forward again: must be 0, or the noise floor
    T2-ulp                 decoding with one element of one prompt embedding moved by one BF16 step:
                           how large a difference the smallest possible change grows into
    T1-replay              the one-pass forward with T2's expert choices forced: what is left of the
                           mismatch without routing flips

Subcommands
  components  T2 once and the one-pass forward under each set of switched components, per sequence.
              Saves per-token log-probs, KL(T2 || config) over the full vocabulary, top-1 agreement,
              routing flips and the relative error of the hidden state per layer, and the router
              logits of T1 and T2, so that new statistics need no new run.
  probe       On T1's own inputs, compares each component's rows computed together with the same rows
              computed as decoding does: the share that is bit-equal and the relative error, per layer.
              Also tries other implementations of each operation, and a sweep over the row count.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import itertools
import json
import os
from typing import NamedTuple

import torch
import torch.multiprocessing
import torch.nn.functional as F

COMPONENTS = ("attn", "qkv", "o", "head", "router", "experts", "norm")
ARMS = ("repeat-T1", "repeat-T2", "T2-ulp", "T1-replay")
FACTORS = {"attn": ("attn",), "dense": ("qkv", "o", "head"), "router": ("router",), "experts": ("experts",),
           "norm": ("norm",)}
EVERYTHING = "+".join(FACTORS)


def configurations():
    """Full factorial over the five factors, plus the dense projections one at a time (on alone, off alone)."""
    out = {}
    names = list(FACTORS)
    for n in range(len(names) + 1):
        for chosen in itertools.combinations(names, n):
            parts = tuple(c for f in chosen for c in FACTORS[f])
            out["+".join(chosen) or "none"] = parts
    for c in FACTORS["dense"]:
        out[f"only-{c}"] = (c,)
        out[f"all-but-{c}"] = tuple(x for x in COMPONENTS if x != c)
    return out


def decode_spans(prompt_len, total):
    """Row ranges of one forward call each: the prompt, then every later token by itself."""
    return [(0, prompt_len)] + [(t, t + 1) for t in range(prompt_len, total)]


class Forward(NamedTuple):
    """What a forward said about the completion, and every row's routes for a replay."""
    logits: torch.Tensor   # [S, V] in FP32: the distribution each completion token was drawn from
    router: torch.Tensor   # [layers, S-1, E]: router logits of the completion's input rows
    experts: torch.Tensor  # [layers, S-1, k]: their chosen experts, sorted
    hidden: torch.Tensor   # [layers, S, d]: output of every decoder layer at the rows behind `logits`
    routes: list           # per layer [P+S-1, k] (decode) or [P+S, k] (one pass), in stock's order


class Controller:
    """Wraps one model's components. `on` holds the switched components, `spans` the row ranges."""

    def __init__(self, model):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        self.model = model
        self.on = frozenset()
        self.spans = None
        self.calls = dict.fromkeys(COMPONENTS, 0)
        self.router = None  # list of (router logits, chosen experts) per call when recording
        self.replay = None  # per layer, expert choices to force on the first rows of a one-pass forward
        self.observe = None  # probe callback: (component, name, whole, split)
        self.hidden = None  # output of every decoder layer, per call, when recording
        self._undo = []
        for layer in model.model.layers:
            handle = layer.register_forward_hook(self._keep_hidden)
            self._undo.append(handle.remove)
        assert model.config._attn_implementation == "sdpa", model.config._attn_implementation
        for name, module in model.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            kind = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o", "lm_head": "head"}.get(leaf)
            if kind and isinstance(module, torch.nn.Linear):
                self._wrap(module, kind, name, dim=1)
            elif leaf == "gate" and hasattr(module, "top_k"):
                self._wrap(module, "router", name, dim=0, record=True)
            elif leaf == "experts":
                self._wrap(module, "experts", name, dim=0)
            elif type(module).__name__.endswith("RMSNorm"):
                self._wrap(module, "norm", name, dim=1)
        stock = ALL_ATTENTION_FUNCTIONS["sdpa"]

        def attention(module, query, key, value, attention_mask, **kwargs):
            def whole():
                return stock(module, query, key, value, attention_mask, **kwargs)[0]

            def split():
                assert attention_mask is None, "spans need one unpadded sequence"
                return torch.cat([stock(module, query[:, :, s:e], key[:, :, :e], value[:, :, :e], None, **kwargs)[0]
                                  for s, e in self.spans], 1)
            return self._run("attn", f"layer{module.layer_idx}.attn", whole, split, query.shape[2]), None
        # Item assignment, not register(): the KV caches of moehotspot assign too, and an assigned
        # function hides a registered one.
        ALL_ATTENTION_FUNCTIONS["sdpa"] = attention
        self._undo.append(lambda: ALL_ATTENTION_FUNCTIONS.__setitem__("sdpa", stock))

    def _keep_hidden(self, module, args, out):
        if self.hidden is not None:
            self.hidden.append((out[0] if isinstance(out, tuple) else out)[0].detach())

    def _run(self, component, name, whole, split, rows):
        if self.spans is None or rows != self.spans[-1][1]:
            return whole()  # decoding itself, or the prompt prefill
        if self.observe is not None:
            result = whole()
            self.observe(component, name, result, split())
            return result
        if component not in self.on:
            return whole()
        self.calls[component] += 1
        return split()

    def _wrap(self, module, component, name, dim, record=False):
        stock = module.forward

        def forward(*args):
            def split():
                parts = [stock(*(a[(slice(None),) * dim + (slice(s, e),)] for a in args)) for s, e in self.spans]
                if isinstance(parts[0], tuple):
                    return tuple(torch.cat(p, dim) for p in zip(*parts))
                return torch.cat(parts, dim)
            out = self._run(component, name, lambda: stock(*args), split, args[0].shape[dim])
            if record and self.replay is not None:
                out = force_routes(module, out, self.replay.pop(0))
            if record and self.router is not None:
                self.router.append((out[0].detach(), out[2].detach()))
            return out
        module.forward = forward
        self._undo.append(lambda: module.__dict__.pop("forward"))

    def close(self):
        while self._undo:
            self._undo.pop()()


def force_routes(module, out, routes):
    """The router's own probabilities, read at the given experts instead of its top-k."""
    logits, scores, ids = out
    forced = torch.cat([routes, ids[len(routes):]])
    picked = torch.softmax(logits.float(), -1).gather(-1, forced)
    if getattr(module, "norm_topk_prob", True):  # Mixtral always normalises
        picked /= picked.sum(-1, keepdim=True)
    return logits, picked.to(scores.dtype), forced


def fp32_router(model):
    """Chooses the experts, and their weights, from FP32 router logits instead of BF16 ones.

    The router's inputs and weights stay BF16; only the product is not rounded before the softmax, so that
    two experts with the same BF16 logit are no longer told apart by their order. The weights keep stock's type.
    """
    gates = [m for m in model.modules() if hasattr(m, "top_k") and hasattr(m, "num_experts") and hasattr(m, "weight")]
    assert len(gates) == model.config.num_hidden_layers, len(gates)
    for gate in gates:
        def forward(x, gate=gate, stock=gate.forward):
            dtype = stock(x)[1].dtype
            logits = F.linear(x.reshape(-1, x.shape[-1]).float(), gate.weight.float())
            scores, ids = logits.softmax(-1).topk(gate.top_k, dim=-1)
            if getattr(gate, "norm_topk_prob", True):  # Mixtral always normalises
                scores = scores / scores.sum(-1, keepdim=True)
            return logits, scores.to(dtype), ids
        gate.forward = forward
    return model


@torch.inference_mode()
def decode(ctl, prompt, tokens):
    """T2: prefill the prompt, then one token at a time."""
    model, layers = ctl.model, ctl.model.config.num_hidden_layers
    ctl.spans, ctl.router, ctl.hidden = None, [], []
    out = model(input_ids=prompt[None], use_cache=True)
    logits = [out.logits[:, -1].float()]
    prefill = list(ctl.router)
    for t in range(len(tokens) - 1):
        out = model(input_ids=tokens[None, t:t + 1], past_key_values=out.past_key_values, use_cache=True)
        logits.append(out.logits[:, -1].float())
    steps = ctl.router[len(prefill):]
    assert len(prefill) == layers and len(steps) == layers * (len(tokens) - 1), (len(prefill), len(steps))
    hidden = torch.stack([torch.cat([h[-1:] for h in ctl.hidden[layer::layers]]) for layer in range(layers)])
    ctl.router = ctl.hidden = None
    raw, ids = (torch.cat([s[i] for s in steps]).view(len(tokens) - 1, layers, -1).transpose(0, 1) for i in (0, 1))
    return Forward(torch.cat(logits), raw, ids.sort(-1).values, hidden,
                   [torch.cat([p[1], d]) for p, d in zip(prefill, ids)])


@torch.inference_mode()
def one_pass(ctl, prompt, tokens, on=(), replay=None):
    """The one-pass forward with the components in `on` switched to decode arithmetic."""
    P, S = len(prompt), len(tokens)
    ctl.hidden = []
    ctl.spans, ctl.on, ctl.router, ctl.replay = decode_spans(P, P + S), frozenset(on), [], replay and list(replay)
    logits = ctl.model(input_ids=torch.cat([prompt, tokens])[None], use_cache=False).logits[0]
    raw = torch.stack([r[0][P:P + S - 1] for r in ctl.router])
    routes = [r[1] for r in ctl.router]
    ids = torch.stack([r[P:P + S - 1] for r in routes]).sort(-1).values
    hidden = torch.stack([h[P - 1:P + S - 1] for h in ctl.hidden])
    ctl.spans, ctl.on, ctl.router, ctl.replay, ctl.hidden = None, frozenset(), None, None, None
    return Forward(logits[P - 1:P + S - 1].float(), raw, ids, hidden, routes)


def one_ulp(model, prompt, seed):
    """Moves one element of one prompt token's embedding to the next BF16 value away from zero."""
    g = torch.Generator().manual_seed(seed)
    row = int(torch.randint(len(prompt), (1,), generator=g))
    column = int(torch.randint(model.config.hidden_size, (1,), generator=g))

    def hook(module, inputs, out):
        if out.shape[1] == len(prompt):  # the prefill
            assert out.dtype == torch.bfloat16
            out = out.clone()
            out.view(torch.int16)[0, row, column] += 1
            return out
    return model.get_input_embeddings().register_forward_hook(hook)


def run_arm(ctl, name, prompt, tokens, reference, seed):
    """One reference arm and the forward it is compared with (None = T2)."""
    if name == "repeat-T1":
        return one_pass(ctl, prompt, tokens), one_pass(ctl, prompt, tokens)
    if name == "repeat-T2":
        return decode(ctl, prompt, tokens), None
    if name == "T1-replay":
        return one_pass(ctl, prompt, tokens, replay=reference.routes), None
    handle = one_ulp(ctl.model, prompt, seed)
    try:
        return decode(ctl, prompt, tokens), None
    finally:
        handle.remove()


def compare(reference, other, tokens):
    """Per-token differences of one sequence (CPU tensors)."""
    a, b = reference.logits, other.logits
    la, lb = F.log_softmax(a, -1), F.log_softmax(b, -1)
    pick = tokens[:, None]
    return {
        "logp": lb.gather(-1, pick)[:, 0].cpu(),
        "kl": (la.double().exp() * (la.double() - lb.double())).sum(-1).cpu(),
        "top1": (a.argmax(-1) == b.argmax(-1)).cpu(),
        "layer_error": ((other.hidden.float() - reference.hidden.float()).norm(dim=-1)
                        / reference.hidden.float().norm(dim=-1)).cpu(),
        "flips": (reference.experts != other.experts).any(-1).cpu(),
        "logits_equal": bool(torch.equal(a, b)),
        "router_equal": bool(torch.equal(reference.router, other.router)),
    }


def stack(results):
    out = {}
    for name in results[0]:
        values = [r[name] for r in results]
        out[name] = values if isinstance(values[0], bool) else torch.stack(values)
    return out


def load_sequences(args, setting, model):
    """Prompts, sampled completions and the sampler's own log-probs (temperature 1, batch 1)."""
    import moe_rl_study as study
    data = torch.load(args.prompts, weights_only=False)
    prompts = [torch.tensor(p) for p in data["prompt_ids"]][:args.n]
    if args.gen:
        saved = torch.load(args.gen, weights_only=False)["gen"][("stock", 1, "sample", 0, 128)]
        return prompts, saved["tokens"][:args.n, :args.steps], saved["logp"][:args.n, :args.steps]
    tokens, logps = [], []
    for i, p in enumerate(prompts):
        t, l, _ = study.sample(model, setting, [p], [i], args.steps, "sample", 0)
        tokens.append(t)
        logps.append(l)
    return prompts, torch.cat(tokens), torch.cat(logps)


def environment(model):
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "experts": model.config._experts_implementation, "attention": model.config._attn_implementation}


def measure_sequence(ctl, prompt, tokens, configs, arms, seed):
    """Everything measured on one sequence: decoding, every configuration and every reference arm."""
    device = ctl.model.device
    p, t = prompt.to(device), tokens.to(device)
    reference = decode(ctl, p, t)
    record = {"tokens": tokens.cpu(), "prompt": prompt.cpu(), "results": {},
              "t2_logp": F.log_softmax(reference.logits, -1).gather(-1, t[:, None])[:, 0].cpu(),
              "router_logits": {"T2": reference.router.cpu()}}
    for name, on in configs.items():
        other = one_pass(ctl, p, t, on)
        record["results"][name] = compare(reference, other, t)
        if name == "none":
            record["router_logits"]["T1"] = other.router.cpu()
    for name in arms:
        other, against = run_arm(ctl, name, p, t, reference, seed=seed)
        record["results"][name] = compare(against or reference, other, t)
    return record


def part_path(folder, i):
    return os.path.join(folder, f"{i:04d}.pt")


def shareable(model):
    """What another process needs to build the same model on the same memory (the module itself does not pickle)."""
    return {"class": type(model), "config": model.config.to_dict(), "config_class": type(model.config),
            "attention": model.config._attn_implementation, "experts": model.config._experts_implementation,
            "parameters": {n: p.detach() for n, p in model.named_parameters(remove_duplicate=False)},
            "buffers": dict(model.named_buffers(remove_duplicate=False))}


def rebuild(shared):
    with torch.device("meta"):
        model = shared["class"](shared["config_class"](**shared["config"]))
    for kind in ("parameters", "buffers"):
        for name, tensor in shared[kind].items():
            path, _, leaf = name.rpartition(".")
            module = model.get_submodule(path)
            if kind == "parameters":
                module._parameters[leaf] = torch.nn.Parameter(tensor, requires_grad=False)
            else:
                module._buffers[leaf] = tensor
    left = [n for n, t in (*model.named_parameters(), *model.named_buffers()) if t.is_meta]
    assert not left, f"not shared: {left[:5]}"
    model.set_attn_implementation(shared["attention"])
    model.set_experts_implementation(shared["experts"])
    return model.eval()


def worker(rank, shared, setting_name, sequences, configs, arms, folder, router="stock"):
    """Measures every workers-th missing sequence; each is saved as soon as it is done."""
    import moe_rl_study as study
    model = shared if isinstance(shared, torch.nn.Module) else rebuild(shared)
    ctl = Controller(fp32_router(model) if router == "fp32" else model)
    with study.Setting(setting_name).ctx():
        for i, prompt, tokens in sequences[rank]:
            record = measure_sequence(ctl, prompt, tokens, configs, arms, seed=i)
            record["calls"], ctl.calls = ctl.calls, dict.fromkeys(ctl.calls, 0)
            torch.save(record, part_path(folder, i) + ".part")
            os.replace(part_path(folder, i) + ".part", part_path(folder, i))
            done = record["results"].get(EVERYTHING)
            print(f"sequence {i}" + (f" closure logits {done['logits_equal']} router {done['router_equal']}" if done else ""),
                  flush=True)
    ctl.close()


def cmd_components(args):
    """The model is loaded once; --workers processes share its weights, because one process decoding one
    token at a time leaves the GPU mostly waiting. Finished sequences are kept in <out>.parts."""
    import moe_rl_study as study
    from moehotspot.generation import eos_ids
    setting = study.Setting(args.setting)
    model = setting.load(args.model)
    prompts, tokens, sampler = load_sequences(args, setting, model)
    configs = configurations()
    if args.only:
        configs = {k: configs[k] for k in args.only.split(",")}
    arms = [a for a in args.arms.split(",") if a]
    assert set(arms) <= set(ARMS), arms
    env = environment(model)
    plan = {"model": args.model, "setting": args.setting, "env": env, "configs": configs, "arms": arms,
            **({} if args.router == "stock" else {"router": args.router})}
    folder = args.out + ".parts"
    os.makedirs(folder, exist_ok=True)
    if os.path.exists(os.path.join(folder, "plan.pt")):
        assert torch.load(os.path.join(folder, "plan.pt"), weights_only=False) == plan, f"{folder} holds another run"
    torch.save(plan, os.path.join(folder, "plan.pt"))
    missing = [(i, p, tokens[i]) for i, p in enumerate(prompts) if not os.path.exists(part_path(folder, i))]
    print(f"{len(prompts) - len(missing)} of {len(prompts)} sequences were done before", flush=True)
    rest = (args.setting, [missing[r::args.workers] for r in range(args.workers)], configs, arms, folder, args.router)
    if args.workers == 1:
        worker(0, model, *rest)
    else:
        torch.multiprocessing.spawn(worker, (shareable(model), *rest), nprocs=args.workers)

    records = [torch.load(part_path(folder, i), weights_only=False) for i in range(len(prompts))]
    for i, r in enumerate(records):
        assert torch.equal(r["tokens"], tokens[i].cpu()) and torch.equal(r["prompt"], prompts[i]), f"part {i} is of other tokens"
    calls = {c: sum(r["calls"][c] for r in records) for c in COMPONENTS}
    t2_logp = torch.stack([r["t2_logp"] for r in records])
    results = {name: [r["results"][name] for r in records] for name in [*configs, *arms]}
    logits = {k: torch.stack([r["router_logits"][k] for r in records]) for k in records[0]["router_logits"]}
    torch.save({"model": args.model, "setting": args.setting, "env": env, "configs": configs,
                "tokens": tokens, "prompt_lengths": [len(p) for p in prompts], "eos": sorted(eos_ids(model) or []),
                "sampler_logp": sampler, "t2_logp": t2_logp, "router_logits": logits, "calls": calls,
                "results": {k: stack(v) for k, v in results.items()}, "workers": args.workers, "router": args.router}, args.out)
    print("T2 log-probs equal the sampler's bit for bit:", bool(torch.equal(t2_logp, sampler)))
    print("switched calls per component:", calls)
    if EVERYTHING in results:
        done = results[EVERYTHING]
        ok = all(r["logits_equal"] and r["router_equal"] for r in done)
        print(f"CLOSURE: every component switched equals T2 bit for bit: {ok}")
        raise SystemExit(0 if ok else 3)


# ---------------------------------------------------------------- probe
def row_difference(whole, split):
    """Share of rows with equal bits, and the relative error of all rows together."""
    a, b = whole.reshape(-1, whole.shape[-1]), split.reshape(-1, split.shape[-1])
    delta = (a.double() - b.double()).pow(2).sum()
    return float((a == b).all(-1).double().mean()), float((delta / b.double().pow(2).sum()).sqrt())


@torch.inference_mode()
def cmd_probe(args):
    import contextlib

    import moe_rl_study as study
    from moehotspot.invariant import _stock_rms_norm, grouped_linear, linear, rms_norm
    from torch.nn.attention import SDPBackend, sdpa_kernel
    dense = {"linear": F.linear, "grouped_mm": grouped_linear, "moehotspot": linear,
             "linear-fp32": lambda x, w: F.linear(x.float(), w.float()).to(x.dtype)}
    norms = {"stock": _stock_rms_norm, "moehotspot": rms_norm}
    setting = study.Setting(args.setting)
    model = setting.load(args.model)
    prompts, tokens, _ = load_sequences(args, setting, model)
    ctl = Controller(model)
    local, captured = {}, {}
    current = {"P": 0}

    def observe(component, name, whole, split):
        if isinstance(whole, tuple):
            whole, split = whole[0], split[0]
        dim = 0 if component in ("router", "experts") else 1
        a, b = (x.narrow(dim, current["P"], x.shape[dim] - current["P"]) for x in (whole, split))
        local.setdefault(component, {}).setdefault(name, []).append(row_difference(a.flatten(dim + 1), b.flatten(dim + 1)))
    with setting.ctx():
        ctl.observe = observe
        for i, prompt in enumerate(prompts):
            p, t = prompt.cuda(), tokens[i].cuda()
            current["P"] = len(p)
            ctl.spans = decode_spans(len(p), len(p) + len(t))
            model(input_ids=torch.cat([p, t])[None], use_cache=False)
        ctl.observe, ctl.spans = None, None
        ctl.close()

        # inputs of one sequence at a few layers, for the other implementations
        layers = sorted({0, model.config.num_hidden_layers // 2, model.config.num_hidden_layers - 1})
        handles = []
        for layer in layers:
            block = model.model.layers[layer]
            for leaf, module in (("q_proj", block.self_attn.q_proj), ("k_proj", block.self_attn.k_proj),
                                 ("v_proj", block.self_attn.v_proj), ("o_proj", block.self_attn.o_proj),
                                 ("norm", block.input_layernorm)):
                handles.append(module.register_forward_pre_hook(
                    lambda m, a, key=(leaf, layer): captured.__setitem__(key, (a[0].clone(), m.weight))))
            handles.append(block.mlp.gate.register_forward_pre_hook(
                lambda m, a, key=("gate", layer): captured.__setitem__(key, (a[0].clone(), m.weight))))
        handles.append(model.lm_head.register_forward_pre_hook(
            lambda m, a: captured.__setitem__(("lm_head", -1), (a[0].clone(), m.weight))))
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        stock = ALL_ATTENTION_FUNCTIONS["sdpa"]

        def keep(module, q, k, v, mask, **kw):
            if module.layer_idx in layers:
                captured[("sdpa", module.layer_idx)] = (q.clone(), k.clone(), v.clone(), module, kw)
            return stock(module, q, k, v, mask, **kw)
        ALL_ATTENTION_FUNCTIONS["sdpa"] = keep
        try:
            p, t = prompts[0], tokens[0]
            model(input_ids=torch.cat([p, t]).cuda()[None], use_cache=False)
        finally:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = stock
            for h in handles:
                h.remove()

    P, total = len(prompts[0]), len(prompts[0]) + len(tokens[0])
    spans = decode_spans(P, total)
    sweeps, kernels = [], []
    for key, saved in captured.items():
        if key[0] == "sdpa":
            q, k, v, module, kw = saved
            for backend in ("EFFICIENT_ATTENTION", "FLASH_ATTENTION", "MATH", "eager"):
                if backend == "eager":
                    from transformers.models.mixtral.modeling_mixtral import eager_attention_forward
                    causal = torch.full((total, total), torch.finfo(q.dtype).min, device=q.device, dtype=q.dtype).triu(1)

                    def attend(s, e):
                        return eager_attention_forward(module, q[:, :, s:e], k[:, :, :e], v[:, :, :e],
                                                       causal[None, None, s:e, :e], scaling=module.scaling)[0]
                    context = contextlib.nullcontext()
                else:
                    def attend(s, e):
                        return stock(module, q[:, :, s:e], k[:, :, :e], v[:, :, :e], None, **kw)[0]
                    context = sdpa_kernel([getattr(SDPBackend, backend)])
                with context:
                    whole, split = attend(0, total)[:, P:], torch.cat([attend(s, e) for s, e in spans[1:]], 1)
                equal, error = row_difference(whole.flatten(2), split.flatten(2))
                kernels.append({"op": "sdpa", "layer": key[1], "kernel": backend, "rows_equal": equal, "rel_error": error})
            continue
        x, weight = saved
        x = x.reshape(-1, x.shape[-1])
        eps = model.config.rms_norm_eps
        candidates = dense if key[0] != "norm" else {
            name: lambda x, w, norm=norm: norm(x, w, eps) for name, norm in norms.items()}
        for name, kernel in candidates.items():
            try:
                single = torch.cat([kernel(x[r:r + 1], weight) for r in range(total)])
                equal, error = row_difference(kernel(x, weight)[P:], single[P:])
                kernels.append({"op": key[0], "layer": key[1], "kernel": name, "rows_equal": equal, "rel_error": error})
                for rows in (1, 2, 3, 4, 5, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256):
                    if rows <= total:
                        equal, error = row_difference(kernel(x[:rows], weight), single[:rows])
                        sweeps.append({"op": key[0], "layer": key[1], "kernel": name, "rows": rows,
                                       "rows_equal": equal, "rel_error": error})
            except RuntimeError as error:
                kernels.append({"op": key[0], "layer": key[1], "kernel": name, "error": str(error)[:200]})
    summary = {c: {n: [sum(x) / len(x) for x in zip(*v)] for n, v in d.items()} for c, d in local.items()}
    json.dump({"model": args.model, "setting": args.setting, "env": environment(model), "sequences": len(prompts),
               "local": summary, "kernels": kernels, "sweeps": sweeps}, open(args.out, "w"), indent=1)
    for c, d in summary.items():
        eq = [v[0] for v in d.values()]
        err = [v[1] for v in d.values()]
        print(f"{c:8s} rows bit-equal {100 * sum(eq) / len(eq):6.2f}% (min {100 * min(eq):.1f}%)  mean relative error {sum(err) / len(err):.2e}")
    for k in kernels:
        print(k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, n in (("components", 64), ("probe", 8)):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--prompts", required=True)
        p.add_argument("--gen", help="saved generations of moe_rl_study.py; without it the sequences are sampled here")
        p.add_argument("--setting", default="sdpa-efficient")
        p.add_argument("--n", type=int, default=n)
        p.add_argument("--steps", type=int, default=128)
        p.add_argument("--out", required=True)
        if name == "components":
            p.add_argument("--only", help="comma-separated configuration names")
            p.add_argument("--arms", default=",".join(ARMS), help="comma-separated reference arms")
            p.add_argument("--workers", type=int, default=1, help="processes sharing one copy of the model")
            p.add_argument("--router", choices=["stock", "fp32"], default="stock", help="fp32: no rounding before the top-k")
    args = ap.parse_args()
    {"components": cmd_components, "probe": cmd_probe}[args.cmd](args)


if __name__ == "__main__":
    main()
