"""Sections 125-126: sampler vs trainer log-prob mismatch (RL setting) and router near-ties.

Main venv (Transformers 5.22.2). Two subcommands; the vLLM samplers are in
moe_rl_sampler_vllm.py (vLLM venv) and write the same file format.

generate: the 16 saved prompt-512 prompts (logs/tokens_26412093/tokens_p512_b16.pt), 128 new tokens,
  at batch 1 (each prompt alone) and batch 16 (all together), two decoding modes:
    greedy  - argmax of the logits;
    sample  - temperature 1 via Gumbel-max: argmax(log_softmax(logits) + g), g fixed per
              (prompt, step) from a seeded generator, so every sampler sees the same noise.
  Samplers: "stock" (Transformers as shipped, eager decode with KV cache) and "ours" (the final
  hybrid: stock prefill above 64 rows, our kernels for decode calls up to 128 rows; eager, the
  same kernels the CUDA-graph path replays). Each records the FP32 log-softmax value of the
  token it chose, from the logits it chose it from.

score: for every generated sequence (prompt + 128 tokens), stock Transformers at batch 1:
  trainer      - one forward pass over all 640 tokens (what an RL trainer computes);
  decode       - prefill the prompt, then token by token with the KV cache (the sampler's path).
  Also D1 (router near-ties) on the stock greedy batch-1 sequences: the 8 router logits of all 32
  layers at the 127 generated input positions, under one-pass (twice), stock decode at batch 1
  and 8, and ours decode at batch 1 and 8.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import os

import torch
import torch.nn.functional as F

MODEL = f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1"
STEPS = 128


def load_model(path):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0},
                                             low_cpu_mem_usage=True, local_files_only=True).eval()
    return m


def patch_ours(model, batch):
    from mixtral_cuda_graph_decode_benchmark import make_hybrid_forward
    from mixtral_triton_generation_benchmark import patch_all_experts
    originals = patch_all_experts(model, execution="adaptive-all-fused", combine_mode="fp32",
                                  packing="padded-vectorized", block_m=32, block_n=128, block_k=64,
                                  num_warps=4, adaptive_threshold=128, validate_routes=False)
    for experts, stock_forward in originals:
        experts.forward = make_hybrid_forward(stock_forward, experts.forward, 128, 64, batch)
    return originals


def gumbel_table(n_prompts, vocab, seed=1234):
    g = torch.empty(n_prompts, STEPS, vocab, device="cuda")
    for p in range(n_prompts):
        for t in range(STEPS):
            gen = torch.Generator(device="cuda").manual_seed(seed * 1_000_003 + p * 1009 + t)
            u = torch.rand(vocab, generator=gen, device="cuda").clamp_(1e-20, 1 - 1e-7)
            g[p, t] = -torch.log(-torch.log(u))
    return g


@torch.inference_mode()
def generate(model, prompt_ids, rows, mode, gumbel):
    """prompt_ids [B, P] on GPU; rows = prompt indices (for the noise). Returns tokens, logp [B, STEPS]."""
    out = model(input_ids=prompt_ids, use_cache=True)
    cache = out.past_key_values
    logits = out.logits[:, -1, :].float()
    toks, lps = [], []
    for t in range(STEPS):
        logp = F.log_softmax(logits, dim=-1)
        tok = logits.argmax(-1) if mode == "greedy" else (logp + gumbel[rows, t]).argmax(-1)
        toks.append(tok)
        lps.append(logp.gather(-1, tok[:, None])[:, 0])
        out = model(input_ids=tok[:, None], past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[:, -1, :].float()
    return torch.stack(toks, 1).cpu(), torch.stack(lps, 1).cpu()


def cmd_generate(args):
    saved = torch.load(args.prompts, weights_only=False)
    prompts = saved["prompt_ids"].cuda()
    model = load_model(args.model)
    gumbel = gumbel_table(prompts.shape[0], model.config.vocab_size)
    res = {"prompt_ids": prompts.cpu(), "gen": {}}
    for sampler in ("stock", "ours"):
        for batch in (1, 16):
            orig = patch_ours(model, batch) if sampler == "ours" else None
            try:
                for mode in ("greedy", "sample"):
                    T, L = [], []
                    for s in range(0, prompts.shape[0], batch):
                        rows = torch.arange(s, s + batch, device="cuda")
                        t, l = generate(model, prompts[s:s + batch], rows, mode, gumbel)
                        T.append(t)
                        L.append(l)
                    res["gen"][(sampler, batch, mode)] = {"tokens": torch.cat(T), "logp": torch.cat(L)}
                    print(f"{sampler} b{batch} {mode} done", flush=True)
            finally:
                if orig:
                    from mixtral_triton_generation_benchmark import restore_experts
                    restore_experts(orig)
    torch.save(res, args.out)
    print("Saved", args.out)


class RouterRecorder:
    def __init__(self, model):
        self.logs = {}
        self.handles = [layer.mlp.gate.register_forward_hook(
            lambda m, a, o, i=i: self.logs.setdefault(i, []).append(o[0].detach().float().cpu()))
            for i, layer in enumerate(model.model.layers)]

    def clear(self):
        self.logs = {}

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.inference_mode()
def one_pass(model, prompt, toks):
    ids = torch.cat([prompt, toks]).cuda()[None]
    logits = model(input_ids=ids).logits[0].float()
    P = prompt.shape[0]
    logp = F.log_softmax(logits[P - 1:P - 1 + STEPS], -1)
    return logp.gather(-1, ids[0, P:P + STEPS, None])[:, 0].cpu()


@torch.inference_mode()
def decode_pass(model, prompts, toks):
    """Teacher-forced decode. prompts [B, P], toks [B, STEPS] (CPU). Returns logp [B, STEPS]."""
    p, tk = prompts.cuda(), toks.cuda()
    out = model(input_ids=p, use_cache=True)
    cache = out.past_key_values
    lps = []
    for t in range(STEPS):
        logp = F.log_softmax(out.logits[:, -1, :].float(), -1)
        lps.append(logp.gather(-1, tk[:, t:t + 1])[:, 0])
        if t < STEPS - 1:
            out = model(input_ids=tk[:, t:t + 1], past_key_values=cache, use_cache=True)
            cache = out.past_key_values
    return torch.stack(lps, 1).cpu()


def cmd_score(args):
    model = load_model(args.model)
    gens = {}
    prompts = None
    for f in args.gen:
        d = torch.load(f, weights_only=False)
        prompts = d["prompt_ids"] if prompts is None else prompts
        assert torch.equal(prompts, d["prompt_ids"]), f"{f}: different prompts"
        gens.update(d["gen"])
    print("sequences sets:", sorted(gens), flush=True)
    res = {"prompt_ids": prompts, "gen": gens, "trainer": {}, "decode": {}, "trainer_repeat": {}}
    for key, d in sorted(gens.items(), key=str):
        res["trainer"][key] = torch.stack([one_pass(model, prompts[i], d["tokens"][i]) for i in range(len(prompts))])
        res["decode"][key] = torch.cat([decode_pass(model, prompts[i:i + 1], d["tokens"][i:i + 1])
                                        for i in range(len(prompts))])
        print(f"scored {key}", flush=True)
    ref_key = ("stock", 1, "greedy")
    res["trainer_repeat"][ref_key] = torch.stack(
        [one_pass(model, prompts[i], gens[ref_key]["tokens"][i]) for i in range(len(prompts))])

    # D1: router logits on the stock greedy batch-1 sequences
    toks = gens[ref_key]["tokens"]
    P = prompts.shape[1]
    rec = RouterRecorder(model)
    router = {}

    def collect_one_pass():
        out = []
        for i in range(len(prompts)):
            rec.clear()
            one_pass(model, prompts[i], toks[i])
            out.append(torch.stack([rec.logs[l][0][P:P + STEPS - 1] for l in range(len(rec.logs))]))
        return torch.stack(out)  # [seq, layer, 127, 8]

    def collect_decode(batch):
        out = []
        for s in range(0, len(prompts), batch):
            rec.clear()
            decode_pass(model, prompts[s:s + batch], toks[s:s + batch])
            # calls per layer: [prefill, decode step inputs toks[:, 0..126]]
            per_layer = [torch.stack(rec.logs[l][1:STEPS], 1) for l in range(len(rec.logs))]
            assert all(x.shape == (batch, STEPS - 1, 8) for x in per_layer), [x.shape for x in per_layer[:1]]
            out.append(torch.stack(per_layer, 1))  # [batch, layer, 127, 8]
        return torch.cat(out)

    router["one_pass"] = collect_one_pass()
    router["one_pass_repeat"] = collect_one_pass()
    for b in (1, 8):
        router[f"stock_decode_b{b}"] = collect_decode(b)
        orig = patch_ours(model, b)
        try:
            router[f"ours_decode_b{b}"] = collect_decode(b)
        finally:
            from mixtral_triton_generation_benchmark import restore_experts
            restore_experts(orig)
        print(f"router b{b} done", flush=True)
    rec.remove()
    res["router"] = router
    torch.save(res, args.out)
    print("Saved", args.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--prompts", default="logs/tokens_26412093/tokens_p512_b16.pt")
    g.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--gen", nargs="+", required=True)
    s.add_argument("--out", required=True)
    for p in (g, s):
        p.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    {"generate": cmd_generate, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
