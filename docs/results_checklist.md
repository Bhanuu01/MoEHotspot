# Results checklist

What each step must have before it counts as finished, written before its GPU run so that nothing has to be
repeated for a missing combination. A box is ticked only when the file exists and its check passed. Raw
per-token or per-process data are kept, so new statistics need no new run.

## Step 1. Expert kernels, package and baselines

| Needed | Mixtral-8x7B | Qwen3-30B-A3B |
|---|---|---|
| Stress test on the final kernel code, 0 differing bits | [x] 72,640 cases, job 27032279, commit fd12756 | [x] 27,840 cases, job 27024312 (code before the audit; its route-sort change launches the same program for 128 experts) |
| Package tests on the GPU | [x] 201 passed, job 27032279 (4 failures were in the new breakdown tests, fixed in 8896a7d) | same run, small Qwen-shaped models |
| Whole model equals stock, attention pinned, every KV cache | [x] job 26981673 | [x] job 27024312 |
| Decode speed, 3 processes, filler and real text: stock, stock + graph, ours x {static, expanded, folded} | [x] filler all; real text static only, job 26981673 | [x] all, job 27024312 |
| Ordinary `generate()`: as shipped, grouped_mm, SonicMoE, `patch()`, ours | [x] job 26981673; SonicMoE untuned | [x] job 27024312; SonicMoE untuned |
| vLLM engine on the same token ids | [x] job 27023081 | [x] 3 processes, filler text (1: job 27024312; 2 and 3: job 27091196) |
| SonicMoE with its autotuner working; vLLM CuteDSL tuned, per layer | [ ] | [ ] |

## Step 2. Which part of the one-pass forward differs from decoding

Both models, the same GSM8K questions, 64 sequences of 128 sampled tokens, attention pinned.

| Needed | Mixtral-8x7B | Qwen3-30B-A3B |
|---|---|---|
| Closure: every part switched equals decoding bit for bit, all sequences | [x] 64 of 64, job 27091195, commit 0f15e4f (first version failed: RMSNorm was missing from the list) | [x] 64 of 64, job 27091196, commit 0f15e4f |
| Full factorial of the parts, and each dense projection alone | [x] same file, `components.md` | [x] same file |
| Each part on identical inputs: share of bit-equal rows, relative error, every layer | [x] job 27032279, 988904d | [ ] without the norms only |
| Other implementations of each part, and a sweep of the row count | [x] same file | [ ] |
| Reference arms: one pass twice, decoding twice, one-ulp change, forced expert choices | [x] same file | [x] same file |
| Saved per token: log-prob, KL, top-1, routing flips per layer, error per layer, router logits of both passes | [x] `components.pt` (68 MB, not in git) | [x] `components.pt` (287 MB, not in git) |

## Step 3. A forward that is the same in one pass and in decoding

| Needed | Mixtral-8x7B | Qwen3-30B-A3B |
|---|---|---|
| Unit tests on the GPU | [x] 41 of 41, job 27032279 | same run, small Qwen-shaped models |
| Equality suite for every mode: alone, batches of 16, shuffled, static cache, padded one pass, chunked prefill, our expert kernels | [x] `kernels` 64/64 everywhere, also at batch 64; `minimal`, `grouped` only unbatched | [ ] |
| The same suite at about 2,050 tokens | [x] 2,048-2,055 tokens, 8/8 in every comparison, job 27091195; also 276-955 tokens | [ ] |
| The suite on stock must find differences (control) | [x] 0/64 in every comparison but the repeat | [ ] |
| Error against FP64, stock / grouped_mm / ours | [x] | [ ] |
| Tile sizes: same bits, and time | [x] | [ ] |
| One-pass time at 256-8,192 tokens; decode time at batch 1, 16, 64; every mode, with and without our expert kernels | [x] 3 processes | [ ] |

## Step 4. Training run on a small MoE

Proposed, not approved and not run. Question: does removing the sampler/trainer mismatch change training, or is
the usual importance correction enough? A null result is a result and gets reported.

| Item | Proposal | Open |
|---|---|---|
| Model | OLMoE-1B-7B-Instruct (64 experts, 8 per token): fits with gradients on one H200 | needs a download of about 14 GB (owner's OK) |
| Code first | Its attention clamps q, k, v and norms q and k: add its shapes to `tests/test_invariant.py`, run `moehotspot_stress.py` and the step 3 suite on it | not done |
| Task, reward | GSM8K train prompts, exact-answer reward; accuracy on the held-out test set | |
| Arms | A: stock sampler and trainer. B: A with the importance correction. C: invariant forward in both. D: A with the sampler's routes replayed in the trainer | |
| Seeds | 3 per arm, the same prompts and random streams in every arm | |
| Saved per step | Both log-probs of every sampled token, routing flips, reward, KL, gradient norm, time for sampling and for training; checkpoints at fixed steps | |
| Gate | C must show exactly zero log-prob difference at every step, or the run stops | |
| Pilot | 1 seed, 20 steps, arms A and C, to measure time and memory before the full grid is sized | |
