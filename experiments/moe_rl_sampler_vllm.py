"""Sections 125 and 127: vLLM as the RL sampler (vLLM venv). Run once as is and once with
VLLM_BATCH_INVARIANT=1.

--study 125 (pilot): the 16 saved prompt-512 prompts, batch 1 and 16, greedy and temperature 1,
  128 tokens; keys (name, batch, mode).
--study 127: the GSM8K prompts (logs/gsm8k_prompts.pt), the same configurations as
  moe_rl_study.py generate; keys (name, batch, mode, seed, steps).

Greedy: temperature 0. Sample: temperature 1, top_p 1, no top-k, seed per request (vLLM's own sampler;
the trainer re-scores each sequence on its own tokens). logprobs=0 returns the log-prob of each chosen
token; the script records vLLM's logprobs mode (raw_logprobs = log-softmax of the raw logits).
Batch 1: one prompt per generate() call. Batch 16: 16 prompts per call (max_num_seqs=16).
ignore_eos=True (the trainer and report mask tokens after the first EOS).
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import os

import torch

CONFIGS_B16 = [("greedy", 0, 128), ("sample", 0, 128), ("sample", 1, 128), ("sample", 2, 128), ("sample", 0, 512)]
CONFIGS_B1 = [("greedy", 0, 128), ("sample", 0, 128)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=f"/scratch/{os.environ.get('USER', 'user')}/models/Mixtral-8x7B-Instruct-v0.1")
    ap.add_argument("--study", default="127", choices=["125", "127"])
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--n-b1", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import vllm
    import vllm.envs as envs
    from vllm import LLM, SamplingParams
    bi = bool(getattr(envs, "VLLM_BATCH_INVARIANT", False))
    name = "vllm_bi" if bi else "vllm"
    if args.study == "125":
        saved = torch.load(args.prompts or "logs/tokens_26412093/tokens_p512_b16.pt", weights_only=False)
        prompts = [p.tolist() for p in saved["prompt_ids"]]
        plan = [(b, m, 0, 128, len(prompts)) for b in (1, 16) for m in ("greedy", "sample")]
    else:
        saved = torch.load(args.prompts or "logs/gsm8k_prompts.pt", weights_only=False)
        prompts = saved["prompt_ids"]
        plan = [(16, m, s, n, len(prompts)) for m, s, n in CONFIGS_B16] + \
               [(1, m, s, n, args.n_b1) for m, s, n in CONFIGS_B1]
    max_len = max(len(p) for p in prompts) + 512 + 16
    llm = LLM(model=args.model, dtype="bfloat16", seed=0, max_model_len=max_len, max_num_seqs=16,
              gpu_memory_utilization=0.9, enable_prefix_caching=False)
    try:
        mode_cfg = str(llm.llm_engine.model_config.logprobs_mode)
    except Exception as error:
        mode_cfg = f"unknown ({type(error).__name__})"
    print(f"vllm {vllm.__version__}; batch invariant: {bi}; logprobs mode: {mode_cfg}", flush=True)

    def params(mode, seed, steps):
        return SamplingParams(temperature=0.0 if mode == "greedy" else 1.0, top_p=1.0, max_tokens=steps,
                              min_tokens=steps, ignore_eos=True, logprobs=0, seed=seed)

    res = {"gen": {}, "vllm": vllm.__version__, "batch_invariant": bi, "logprobs_mode": mode_cfg}
    if args.study == "125":
        res["prompt_ids"] = saved["prompt_ids"]
    import time
    for batch, mode, seed, steps, n in plan:
        T, L = [], []
        t0 = time.time()
        for s in range(0, n, batch):
            idx = list(range(s, min(s + batch, n)))
            outs = llm.generate([{"prompt_token_ids": list(prompts[i])} for i in idx],
                                [params(mode, 1000 * seed + i, steps) for i in idx], use_tqdm=False)
            for o in outs:
                c = o.outputs[0]
                toks = list(c.token_ids)
                assert len(toks) == steps, len(toks)
                T.append(torch.tensor(toks))
                L.append(torch.tensor([float(c.logprobs[k][t].logprob) for k, t in enumerate(toks)]))
        key = (name, batch, mode) if args.study == "125" else (name, batch, mode, seed, steps)
        res["gen"][key] = {"tokens": torch.stack(T), "logp": torch.stack(L), "router": None,
                           "seconds": time.time() - t0}
        print(f"{key} done {time.time() - t0:.0f}s", flush=True)
    torch.save(res, args.out)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
