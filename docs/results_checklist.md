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
| Ordinary `generate()`: as shipped, grouped_mm, SonicMoE, `patch()`, ours | [x] job 26981673; SonicMoE untuned | [ ] job 27024312, running |
| vLLM engine on the same token ids | [x] job 27023081 | [ ] job 27024312, queued after `generate()` |
| SonicMoE with its autotuner working; vLLM CuteDSL tuned, per layer | [ ] | [ ] |

## Step 2. Which part of the one-pass forward differs from decoding

Both models, the same GSM8K questions, 64 sequences of 128 sampled tokens, attention pinned.

| Needed | Mixtral-8x7B | Qwen3-30B-A3B |
|---|---|---|
| Closure: every part switched equals decoding bit for bit, all sequences | [ ] failed in job 27032279: a part was missing from the list | [ ] |
| Full factorial of the parts, and each dense projection alone | [ ] | [ ] |
| Each part on identical inputs: share of bit-equal rows, relative error, every layer | [ ] | [ ] |
| Other implementations of each part, and a sweep of the row count | [ ] | [ ] |
| Reference arms: one pass twice, decoding twice, one-ulp change, forced expert choices | [ ] | [ ] |
| Saved per token: log-prob, KL, top-1, routing flips per layer, error per layer, router logits of both passes | [ ] | [ ] |

## Step 3. A forward that is the same in one pass and in decoding

| Needed | Mixtral-8x7B | Qwen3-30B-A3B |
|---|---|---|
| Unit tests on the GPU | [ ] | same run |
| Equality suite for every mode: alone, batches of 16, shuffled, static cache, padded one pass, chunked prefill, our expert kernels | [ ] | [ ] |
| The same suite at about 2,050 tokens | [ ] | [ ] |
| The suite on stock must find differences (control) | [ ] | [ ] |
| Error against FP64, stock / grouped_mm / ours | [ ] | [ ] |
| Tile sizes: same bits, and time | [ ] | [ ] |
| One-pass time at 256-8,192 tokens; decode time at batch 1, 16, 64; every mode, with and without our expert kernels | [ ] | [ ] |

## Step 4. Training run on a small MoE

Not specified yet. To be filled in before any run: model, arms, seeds, number of steps, metrics.
