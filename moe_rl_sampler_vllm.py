"""Section 125: vLLM as the RL sampler (vLLM venv). Same prompts and output format as
moe_rl_mismatch.py generate. Run once as is and once with VLLM_BATCH_INVARIANT=1.

Greedy: temperature 0. Sample: temperature 1, top_p 1, no top-k, a fixed seed per prompt (vLLM's own
sampler, so the sampled tokens differ from the Transformers runs; each sequence is still re-scored by
the trainer on its own tokens). logprobs=0 makes vLLM return the log-prob of each sampled token. The
script records vLLM's logprobs mode (by default the log-softmax of the raw logits, before any
temperature or penalty; at temperature 1 with no penalties the two are the same).
Batch 1: each prompt in its own generate() call. Batch 16: all 16 prompts in one call.
"""
import argparse
import os

import torch

STEPS = 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=f"/scratch/{os.environ.get('USER', 'sa9876')}/models/Mixtral-8x7B-Instruct-v0.1")
    ap.add_argument("--prompts", default="logs/tokens_26412093/tokens_p512_b16.pt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import vllm
    import vllm.envs as envs
    from vllm import LLM, SamplingParams
    bi = bool(getattr(envs, "VLLM_BATCH_INVARIANT", False))
    name = "vllm_bi" if bi else "vllm"
    saved = torch.load(args.prompts, weights_only=False)
    prompts = saved["prompt_ids"]
    llm = LLM(model=args.model, dtype="bfloat16", seed=0, max_model_len=prompts.shape[1] + STEPS + 16,
              max_num_seqs=16, gpu_memory_utilization=0.9, enable_prefix_caching=False)
    mode_cfg = None
    try:
        mode_cfg = str(llm.llm_engine.model_config.logprobs_mode)
    except Exception as error:
        mode_cfg = f"unknown ({type(error).__name__})"
    print(f"vllm {vllm.__version__}; batch invariant: {bi}; logprobs mode: {mode_cfg}", flush=True)

    def params(mode, seed):
        return SamplingParams(temperature=0.0 if mode == "greedy" else 1.0, top_p=1.0,
                              max_tokens=STEPS, min_tokens=STEPS, ignore_eos=True, logprobs=0, seed=seed)

    res = {"prompt_ids": prompts, "gen": {}, "vllm": vllm.__version__, "batch_invariant": bi,
           "logprobs_mode": mode_cfg}
    for batch in (1, 16):
        for mode in ("greedy", "sample"):
            T, L = [], []
            for s in range(0, len(prompts), batch):
                reqs = [{"prompt_token_ids": prompts[i].tolist()} for i in range(s, s + batch)]
                outs = llm.generate(reqs, [params(mode, 1000 + i) for i in range(s, s + batch)], use_tqdm=False)
                for o in outs:
                    c = o.outputs[0]
                    toks = list(c.token_ids)
                    assert len(toks) == STEPS, len(toks)
                    T.append(torch.tensor(toks))
                    L.append(torch.tensor([float(c.logprobs[k][t].logprob) for k, t in enumerate(toks)]))
            res["gen"][(name, batch, mode)] = {"tokens": torch.stack(T), "logp": torch.stack(L)}
            print(f"{name} b{batch} {mode} done", flush=True)
    torch.save(res, args.out)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
