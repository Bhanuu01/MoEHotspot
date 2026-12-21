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
| Ordinary `generate()`: as shipped, grouped_mm, SonicMoE, `patch()`, ours | [x] job 26981673; SonicMoE tuned: job 27138100, 2 processes | [x] job 27024312; SonicMoE tuned: job 27138100, 1 process |
| vLLM engine on the same token ids | [x] job 27023081 | [x] 3 processes, filler text (1: job 27024312; 2 and 3: job 27091196) |
| SonicMoE with its autotuner working; vLLM CuteDSL tuned, per layer | [x] job 27138100, see step 5 | [x] job 27138100 |

## Step 2. Which part of the one-pass forward differs from decoding

Both models, the same GSM8K questions, 64 sequences of 128 sampled tokens, attention pinned.

| Needed | Mixtral-8x7B | Qwen3-30B-A3B |
|---|---|---|
| Closure: every part switched equals decoding bit for bit, all sequences | [x] 64 of 64, job 27091195, commit 0f15e4f (first version failed: RMSNorm was missing from the list) | [x] 64 of 64, job 27091196, commit 0f15e4f |
| Full factorial of the parts, and each dense projection alone | [x] same file, `components.md` | [x] same file |
| Each part on identical inputs: share of bit-equal rows, relative error, every layer | [x] job 27032279, 988904d | [x] job 27091196 |
| Other implementations of each part, and a sweep of the row count | [x] same file | [x] same file |
| Reference arms: one pass twice, decoding twice, one-ulp change, forced expert choices | [x] same file | [x] same file |
| Saved per token: log-prob, KL, top-1, routing flips per layer, error per layer, router logits of both passes | [x] `components.pt` (68 MB, not in git) | [x] `components.pt` (287 MB, not in git) |

## Step 3. A forward that is the same in one pass and in decoding

| Needed | Mixtral-8x7B | Qwen3-30B-A3B |
|---|---|---|
| Unit tests on the GPU | [x] 41 of 41, job 27032279 | same run, small Qwen-shaped models |
| Equality suite for every mode: alone, batches of 16, shuffled, static cache, padded one pass, chunked prefill, our expert kernels | [x] `kernels` 64/64 everywhere, also at batch 64; `minimal`, `grouped` only unbatched | [x] the same result, job 27091196 |
| The same suite at about 2,050 tokens | [x] 2,048-2,055 tokens, 8/8 in every comparison, job 27091195; also 276-955 tokens | [x] 2,048-2,055 tokens, 8/8 in every comparison |
| The suite on stock must find differences (control) | [x] 0/64 in every comparison but the repeat | [x] 0/64, but 5/64 in padded one pass |
| Error against FP64, stock / grouped_mm / ours | [x] | [x] |
| Tile sizes: same bits, and time | [x] | [x] |
| One-pass time at 256-8,192 tokens; decode time at batch 1, 16, 64; every mode, with and without our expert kernels | [x] 3 processes | [x] 2 complete processes; the third was cancelled after 38 of 44 measurements, which agree |

## Step 4. Training run on a small MoE

Question: does removing the sampler/trainer mismatch change training, or is the usual importance correction
enough? A null result is a result and gets reported. The design below was written before any run.

| Item | Choice |
|---|---|
| Model | OLMoE-1B-7B-0924-Instruct (revision 7f1c97f4, 16 layers, 64 experts, 8 per token). Its training used no reinforcement learning; the later 0125 version was already trained on GSM8K rewards |
| Task, reward | GSM8K: 1 if the final number is right and the answer ended, else 0. Training questions for training, test questions only for evaluation; the program stops if the two overlap |
| Method | GRPO, one update per batch, 16 questions x 8 samples, temperature 1, AdamW in FP32 on BF16 working weights, the same questions and sampling noise in every arm (`moe_grpo.py`) |
| Arms | `stock`; `corrected` (importance weight p_trainer / p_sampler, capped at 2); `invariant` (our forward in both); `replay` (stock, the trainer uses the sampler's expert choices) |
| Attention | Pinned to one SDPA backend in the stock arms, so that each run repeats itself |
| Seeds | 5 per arm (3 in the first plan; raised after the pilot and before any full run, because rounding alone flips 11% of the greedy answers). The four arms of a seed run on one GPU, in another order for every seed. No seeds are added after looking at results |
| Length | 200 steps, evaluation every 20, learning rate 1e-6 |
| Primary result | Greedy accuracy on the same held-out test questions after the last step: difference of each arm to `stock`, paired by seed and question, bootstrap over both together, interval at 1 - 0.05/3 for three comparisons (`tools/grpo_report.py`, written and tested on planted data before the first run). Every seed is printed too, since five seeds are few for a bootstrap. The full run uses all 1,319 test questions |
| Secondary | Reward per step, log-prob gap and changed expert choices per step, gradient norm, time for sampling and training |
| Gate | `invariant` must have exactly equal log-probs at every step, or the run stops (exit 4) |
| Not shown by this design | Larger models, other learning rates, several updates per batch, separate sampler and trainer software |

| Needed | State |
|---|---|
| OLMoE's shapes in all tests (also with clamped q, k, v) | [x] on the CPU; found and fixed an autograd error with clamped q, k, v |
| Tests of the training code | [x] 53 of 53 on the GPU, job 27110034 |
| Analysis | [x] written, 6 tests |
| Stress test and equality suites on the real OLMoE | [x] 21,184 cases, 0 differ; `kernels` 64/64 in every comparison, job 27105659 |
| Pilot: 1 seed, 20 steps, `invariant` and `stock`, for time and memory | [x] job 27110034, `results/grpo_pilot_27110034/`, log 140 |
| Steps 2 and 3 on OLMoE, the third model | [x] all checks, 3 speed processes, job 27105659 |
| Full run: 4 arms x 5 seeds x 200 steps | [x] 20 of 20 runs, commit 599d254, `results/grpo_olmoe/`, log 141. Result: `invariant` minus `stock` +0.14 points [-1.61, +1.94] |

## Step 5. The other fast kernels, each one tuned

Question: how do our kernels compare with SonicMoE and with vLLM's default kernel when those run as their
authors intend? Sections 130, 132 and 133 ran both untuned. Written before the run; the result is reported
whichever way it goes, and the README claims only what holds in every process and every layer.

| Item | Choice |
|---|---|
| One layer | Mixtral and Qwen, first, middle and last layer, real GSM8K decode calls, batch 1-128, CUDA-graph replay, 3 processes x 3 captures, order rotated |
| SonicMoE | Called through Transformers' own integration. Its compile workers get an importable kernel (`tools/sonicmoe_shim.py`) and an empty tuning cache; every candidate's result is stored and read back, and more than a quarter of failed candidates is an error |
| CuteDSL | Two tuned ways, and the faster one counts for vLLM: the settings the engine's warm-up stored, and settings tuned for exactly these row counts inside a CUDA graph. A lookup without a tuned setting is an error in the second |
| Whole model | `generate()` and our loop with the CUDA graph, normal and folded KV cache, the same for stock, SonicMoE and ours; real text, 3 processes |
| Not shown | Other GPUs, quantised weights, prefill, training |

| Needed | State |
|---|---|
| Tests of the benchmark and report, the recorded failure (21 of 22) among the cases | [x] 14 tests |
| SonicMoE's workers compile for the H200 | [x] on the login node: without the fix `ModuleNotFoundError`, with it a kernel in 4.8 s |
| Gate, single layers (3 processes), our loop with the CUDA graph (3 processes) | [x] both models, job 27138100, commit 3c90252 |
| `generate()` with tuned SonicMoE | [x] Mixtral 2 processes, Qwen 1: the cluster cancelled the job after 2:00, in this last step. Enough here: the CPU sets this time, tuned or not (section 142) |

## Step 6. The training run again, with the standard clipped objective

Question: step 4 found no effect, but its loss never used the sampler's log-probs and made one update per batch. Does
the mismatch matter under the objective that RL pipelines use, and do exact log-probs make the usual recomputation
unnecessary? Written before any run; the result is reported whichever way it goes.

| Item | Choice |
|---|---|
| Objective | GRPO with the clipped ratio p_now / p_old, range 1 +- 0.2, the default of verl and TRL. Gradient norm clipped at 1 |
| Updates | Each batch is split by question into 4 parts, one update on each (32 answers, 4 questions). R3 uses 8 and 4 parts, but with 2,048 answers per batch, keeping only questions with mixed rewards. With our 128 answers, 8 parts would leave 26% of updates without any signal, 4 parts 7% (from the rewards of step 4) |
| Arms | `stock`: the trainer recomputes p_old before the first update, as verl does by default and R3 does; the baseline. `direct`: stock, p_old from the sampler, no recomputation (verl's bypass mode). `invariant`: our forward in both, p_old from the sampler. `replay`: as `stock`, with the sampler's expert choices in the recomputation and in the updates (R3). `corrected` is dropped: the ratio to the sampler in `direct` already is that correction |
| Everything else | As in step 4: model, data, 16 questions x 8 samples, learning rate 1e-6, 200 steps (now 800 updates), 5 seeds, attention pinned, evaluation every 20 steps, all 1,319 test questions |
| Primary result | As in step 4: greedy accuracy after the last step, each arm minus `stock`, paired by seed and question, intervals at 1 - 0.05/3 |
| Secondary | `invariant` minus `direct` (95%), which differ only in whether the sampler's log-probs are exact. Share of tokens whose ratio is out of range, at the first update and at each one; time per step with and without the recomputation; a run that collapses is kept and reported |
| Gate | `invariant`: sampler and trainer log-probs bit-equal on the first part of every batch, before its update changes the weights, and on the whole batch every 20 steps. Otherwise the run stops (exit 4) |
| What to expect | Probably no difference. Before training, 0.11% of OLMoE's tokens have a trainer/sampler ratio out of range one sequence at a time (Qwen3 1.75%, Mixtral 3.75%; tokens up to the first EOS, from `components.pt`) |
| Not shown by this design | Effects below about 2 points (the width of step 4's intervals); larger models; separate sampler and trainer software, which R3 had in the runs that collapsed |

| Needed | State |
|---|---|
| Tests of the objective, the arms, the checks, resuming and the report | 69 passed on the GPU |
| Pilot: GPU tests, 4 arms x 20 steps, time and memory | Passed (27170617); 130 GiB, 2.0 h per seed expected |
| Full run: 4 arms x 5 seeds x 200 steps | Done (27170618-27170622), every gate passed |

Result (section 145): no measurable difference, as expected. `invariant` minus `stock` +0.12 points [-1.93, +2.21].

## Step 7. Another GPU type

Question: every bit-equality result so far is from one GPU type. Do they hold on others, with nothing tuned for them?
Written before the run. A difference is a result: the tile sizes and stock's own matmul may behave differently there.

| Item | Choice |
|---|---|
| Model, GPUs | OLMoE-1B-7B-0924-Instruct, which fits all of them; L40S and A100, two architectures other than the H200's |
| Checks | The steps of sections 139 and 2-3 above, unchanged: package tests, stress test against stock, breakdown of the mismatch with its closure check, equality suites with the stock control, FP64 error, speed |
| Passed if | Stress test 0 differing bits; `kernels` equal in every comparison; the control finds differences |
| Also recorded | Whether the norms alone are the cause there too, since which operation depends on the row count can change with the GPU |

| Needed | L40S | A100 |
|---|---|---|
| All checks | Failed, see below | Failed, see below |

First run (2026-12-19, jobs 27170417 and 27170420, commit 7122f09) and diagnosis (27171178, 27171179, commit cadc0ab):

- **Cause.** PyTorch's `grouped_mm` has its own kernel for capability 9.0 and 10.x only (`GroupedBlas.cpp`, v2.15.0). On an
  A100 and an L40S it calls cuBLAS once per expert: its bits equal `bmm` and `F.linear` at all 44 shapes tried. cuBLAS picks
  its algorithm from the shape, so stock has no single set of bits there, and no kernel with fixed tiles can equal it.
  Our tiles all give the same bits as each other on both GPUs.
- **L40S, stress test.** In the kernels' range 2,802 of 7,168 cases differ from `grouped_mm`, 190 of the 192 real calls
  among them; 0 of 6,976 differ from `batched_mm`.
- **L40S, stock's error.** At 12 of the 44 shapes its mean error against FP64 is 1.54-1.62 times that of our kernel (A100: 1 shape, 1.60).
- **L40S, breakdown.** One pass against decoding: mean log-prob difference 0.0234, 6.83% changed choices (H200: 0.0037 and 0.85%,
  on its own samples). With everything but the experts switched, 0.87x of the difference remains; with the experts too, none.
  On the H200 the norms alone closed it.
- **`kernels` mode** left the experts to stock, so on the L40S 0 of 64 sequences were equal.
- The expert kernel needed 120 KiB of shared memory, an L40S has 99; its pipeline stages are now fitted to the GPU.

Change: on such GPUs our kernels take every number of rows, in pieces, and `patch_invariant` switches to them. Second run,
`jobs/run_other_gpu_invariant.sbatch`, written before it ran:

| Item | Choice |
|---|---|
| Claim | Not equality with stock, which is impossible there, but one set of bits for a token in any company |
| Checks | Package tests; every row of a call against the same row alone, ours and stock's; the equality suites of `kernels` mode in batches of 16 and 64 and at 2,050 tokens; the stock control |
| Sequences | The 64 the L40S sampled in the first run, on both GPUs |
| Passed if | Ours: 0 differing rows and every suite equal. The control must differ |

| Needed | L40S | A100 |
|---|---|---|
| All checks | Passed (27172458; tests again 27174146) | Passed (27172457; tests again 27174145) |

H200 after the change: 0 mismatches in the stress test, 294 tests passed (27174144). Result: section 144.

## Step 8. Qwen3's router ties

Question: 11.83% of Qwen3's expert choices are ties between BF16 router logits, and 59.7% of its changed choices have a
tie (section 137). Does choosing from FP32 logits remove most of the changed choices and of the log-prob difference, and
does it cost accuracy, since it changes which experts run? Written before the run.

| Item | Choice |
|---|---|
| Change | The router's product is not rounded to BF16 before the softmax and the top-k (`fp32_router`); inputs, weights and the type of the expert weights stay as they are |
| Sequences | The 64 of section 137 with the same tokens, so both routers are paired; attention pinned |
| Measured | Changed choices, ties, log-prob difference, tokens whose ratio is outside 0.8-1.2; what replayed choices leave; whether dense layers and norms together still close the gap |
| Accuracy | Greedy answers to all 1,319 GSM8K test questions, up to 512 tokens. Reference for rounding alone: stock again in batches of another size |
| What to expect | If only the changes with a tie disappear, 14.6% becomes about 6%. Forcing all choices left 0.50x of the log-prob difference, so this change alone should not get far below that |
| Not shown | Other models (Mixtral has 0.25% ties), training with this router |

| Needed | State |
|---|---|
| Tests | 52 passed on the GPU |
| Both breakdowns, closure with everything switched 64 of 64 | Done (27170800); 64 of 64 with both routers |
| Accuracy of three runs | Done |

Result (section 143): the expectation was wrong. 14.58% changed choices become 12.50%, not about 6%, and the log-prob
difference is 0.90x [0.80, 1.02]. Not adopted.

Steps 9-13 were approved together by the owner on 2026-12-19. Each design below was written before its first run.

## Step 9. OLMoE's full setup, on the H200 and on older GPUs

Question: how fast is the whole setup on the third model, and is it any faster on GPUs where stock's decode step cannot be
recorded in a CUDA graph? So far OLMoE was timed only with the graph on both sides, untuned, at batch 1, 16 and 64.

| Item | Choice |
|---|---|
| GPUs | H200; A100 and L40S (no speed was measured there before) |
| Tuning | `moehotspot_tune.py` on each GPU, rows 1-32. On the A100 and L40S a setting must equal our default setting, as stock has no single set of bits |
| Gate | With the tuned setting: stress test (H200 against stock, the others each row against itself alone) and the `kernels` equality suites. If it fails nothing is timed |
| Our static-cache loop | `stock-default`, `stock-grouped_mm`, the same with the graph, ours without and with the graph; prompt 128 at batch 1-128, 512 at 1, 8, 32, 128, 2,048 at 1, 8, 32 |
| Ordinary `generate()` | As shipped, with `grouped_mm`, after `patch()`, `moehotspot.generate`; prompt 128, batch 1-128 |
| vLLM | The engine on the same token ids, H200 only |
| Repeats | 3 processes, GSM8K text, 64 new tokens, greedy; time to the first token is reported too |
| Compared with | The fastest stock setting at each point |
| Not used | The folded KV cache: OLMoE has as many key/value heads as query heads, so there is no copy to avoid. SonicMoE |
| What to expect | H200: faster at small batches, at batch 64 and above only the graph helps, since our kernels hand over above 32 rows. A100 and L40S: not predicted; the first token is probably slower, as our kernels take the whole prompt in pieces |

| Needed | H200 | A100 | L40S |
|---|---|---|---|
| Gate with the tuned setting | passed (27189226) | passed (27189227) | passed (27189228) |
| Loop and `generate()`, 3 processes | done | done; stock has no graph there | done; stock has no graph there |
| vLLM, 3 processes | done | not run | not run |

Result (log section 148): against the fastest stock `generate()`, time per token is 2.03-4.93x better on the H200, 1.92-5.31x on the
A100, 0.63-2.23x on the L40S. The expected slow first token on A100 and L40S is there and large: up to 11.6x and 17.2x stock's time,
so with 64 new tokens ours is slower in total at batch 128 (A100) and from batch 16 (L40S). vLLM is faster at every H200 point.

Corrected by step 13: "stock has no graph there" holds for `grouped_mm` only. With `batched_mm` in the decode step, as `generate()` uses
it, stock can be recorded on the A100 and L40S. The loop ratios of this step at batch 1-16 are therefore too high there. The
`generate()` numbers above are not affected, as `generate()` records nothing. On the H200 `batched_mm` was never recorded.

## Step 10. More GPU types, and bits across GPU types

Question: does the equality of one pass and decoding hold on the GPU types not tested yet, and do two GPU types compute the
same bits? A sampler and a trainer on different GPUs would need the second.

| Item | Choice |
|---|---|
| OLMoE on H100 and B200 | Package tests, stress test against stock, `kernels` suites at batch 16 and 64 and at about 2,050 tokens, stock control |
| Qwen3-30B-A3B on an A100 | `kernels` suites at batch 16 and 64 and at about 2,050 tokens, stock control |
| Across GPUs | The same 64 OLMoE sequences in one pass on H200, H100, B200, A100, L40S; all output logits (SHA-256 of their bits), router logits and the tokens' log-probs, stock and invariant (`moe_invariant_check.py bits`, `tools/gpu_bits_report.py`). Qwen3 on H200 and A100 |
| What to expect | H100: as H200 (both 9.0). B200: PyTorch's fixed-tile kernel exists there too, so equality with stock is likely. Across types: not predicted. Our tiles are the same everywhere, but the hardware's BF16 multiply-add units and their rounding inside a tile may differ |
| Not shown | Speed on H100 and B200; Mixtral on other GPUs (it needs about 100 GB) |

| Needed | State |
|---|---|
| OLMoE on H100 | passed (27189377) |
| OLMoE on B200 | failed (27189669), kernel changed, passed (27193351); see below |
| Qwen3 on A100 | passed (27189495) |
| Bits across five GPU types | H200 = H100, with stock too; A100 = L40S with the invariant forward only; all other pairs differ (log section 146) |

B200, first run (27189669): **failed.** The 294 tests and the stress test pass (0 mismatches against stock), and decoding
equals one pass in every bit, but with misaligned rows it does not: 48 of 64 sequences in a padded one-pass batch, 45 of 64
after a prompt split in two, 3 of 8 at about 2,050 tokens. H200, A100 and L40S pass the same suites. What the failing cases
share: a tile of 64 query rows is not lined up with the 64-key blocks, so a shorter row gets one more block in which it sees
nothing. Change: on GPUs other than capability 8 and 9 such a block now leaves the row's numbers alone (`needs_guard`); the
other GPUs keep the kernel that was measured. This is a reading of the failures, not a proven cause: the rerun decides.

B200, rerun (27192172): every suite passes, 64 of 64 sequences in every comparison at batch 16 and 64, 8 of 8 at about 2,050
tokens. **The explanation is not confirmed.** The changed kernel also gives other bits than before in plain one-pass scoring of
whole sequences (17 of 64 sequences unchanged), where no tile has a block past a row's end, so the compiler builds the sum
differently there. What exactly broke the equality on the B200 is open, and the fix rests on these suites alone.
One of 300 tests failed for a reason of its own: it planted its fault in the branch the B200 does not use. Corrected; the
third run (27193351, commit 146c7d6) passes every check.

## Step 11. Exactness at scale

Question: are sampler and trainer still equal in every bit over a million tokens per model, while sequences join and leave the
sampler's batch? The suites so far used 64 sequences per model and fixed batches; a rare wrong case could have been missed.

| Item | Choice |
|---|---|
| Script | `moe_exact_scale.py`, one job per model on an H200 |
| Sampler | Continuous batching, up to 128 sequences, temperature 1, up to 512 new tokens, prompts up to 1,024; both patches, so the expert kernels run as well |
| Trainer | The finished sequences in shuffled padded batches, one pass, the invariant forward with stock's experts |
| Texts | GSM8K test questions, HumanEval functions (164, so prompts repeat with other samples), CNN/DailyMail articles; at least 350,000 sampled tokens of each. One extra round of 32 prompts of about 3,900 tokens (OLMoE) or 8,000 tokens (Mixtral, Qwen3) |
| Compared | Every sampled token: FP32 log-prob and a 64-bit hash of all output logits. Every position, prompt included: a 64-bit hash of the router logits of all layers |
| Passes if | No difference anywhere. A single difference is a failure and is reported as one |
| Control | Stock on both sides over 10,000 tokens must show differences |
| Not shown | Other GPU types, several GPUs, quantized weights |

| Needed | OLMoE | Mixtral | Qwen3 |
|---|---|---|---|
| Job, commit | 27192166, 76251f9 | 27192167, 76251f9 | 27194060, 8cd5e0f |
| Control | differs, as it must | differs, as it must | differs, as it must |
| Sequences | 6,176 | 5,664 | 5,152 |
| Sampled tokens compared | 1,241,205 | 1,159,141 | 1,298,125 |
| Positions whose router logits were compared | 3,372,824 | 3,841,175 | 3,450,372 |
| Log-probs, output logits or router logits that differ | 0 | 0 | 0 |

**Passed on all three models: 3,698,471 sampled tokens, 0 differences.** Qwen3's first job (27192168) stopped with an error in its
third round, not a difference: one scoring batch had more than 2^31 output logits, over the matmul kernel's 32-bit offsets. Such
calls now run in pieces of whole tiles, with the same bits (tested); the whole job was run again.

## Step 12. The exact sampler against vLLM

Question: what does sampling with exact log-probs cost next to vLLM, the sampler most RL code uses, and next to vLLM's own
batch-invariant mode? And does either vLLM mode agree with one forward pass, its own or the trainer's?

| Item | Choice |
|---|---|
| Ours | `moehotspot.sample` (new in the package, was inside `moe_grpo.py`): padded batch, static cache, CUDA graph; with the invariant forward and the expert kernels, and with stock's arithmetic on the same loop |
| vLLM | 0.35.0, default and `VLLM_BATCH_INVARIANT=1`, prefix cache off, up to 128 sequences |
| Models, GPU | Mixtral-8x7B, Qwen3-30B-A3B, OLMoE on an H200 |
| Fixed runs | GSM8K prompts, 256 new tokens at temperature 1, ends ignored, batch 1, 16, 64, 128; log-probs returned (vLLM also without). Ours includes recording the graph in every call |
| Rollouts | 256 sequences (128 prompts, two samples each), up to 512 tokens, ending by themselves. vLLM refills free places, ours waits for the longest of each 128: a real disadvantage, so it is measured |
| Repeats | 3 processes in turn, 3 timed calls each after one warm-up |
| Agreement | Log-probs of the rollouts against one pass: Transformers stock, Transformers invariant, and vLLM's own (`prompt_logprobs`) |
| What to expect | vLLM's default is faster (it was for greedy decoding). Ours equals the invariant one pass in every bit. Whether vLLM's batch-invariant mode equals its own one pass on these models is not known to us; it would be a fair point for vLLM |
| Not shown | Several GPUs, serving with arrivals, other samplers (top-p, top-k) |

| Needed | OLMoE | Mixtral | Qwen3 |
|---|---|---|---|
| Speed, 3 processes: ours / vLLM batch-invariant, fixed lengths | 0.75-1.09x | 1.03-1.09x | 0.58-0.96x |
| The same on rollouts | 0.43x | 0.65x | 0.44x |
| Ours / vLLM default, fixed lengths; rollouts | 0.54-0.67x; 0.32x | 0.61-0.85x; 0.47x | 0.40-0.59x; 0.31x |
| Agreement: ours with the invariant one pass | 36,102 of 36,102 tokens | 56,223 of 56,223 | 66,263 of 66,263 |
| vLLM batch-invariant with its own one pass | 35,257 of 35,257 | 57,116 of 57,116 | 65,447 of 65,447 |
| vLLM batch-invariant with Transformers' stock one pass | 1.57% equal | 46.86% | 59.09% |

Log section 149. The fair point for vLLM holds: its batch-invariant mode is consistent with itself on all three models.

## Step 13. The prompt goes to stock on the A100 and L40S

Approved by the owner on 2026-12-19, after step 9 showed first tokens of up to 11.6x (A100) and 17.2x (L40S) stock's time. Design
written before the runs.

Question: does `patch()` alone lose its slow prompt when it hands large calls to stock, and is a whole run then never slower than stock?

| Item | Choice |
|---|---|
| Change | `patch()` alone, on GPUs where stock's bits depend on the rows: calls above a row limit go to stock, as they always did on the H200. `patch_invariant` still takes every size, because equality needs it |
| Row limit | 128 on the A100, 64 on the L40S. Read off step 9's numbers: ours decodes 1.95x faster at batch 128 on the A100; on the L40S it is 0.95x at batch 64 and 0.68x at 96. Chosen on the same model and text as this test, so it is a check and not independent evidence for the limit |
| Graph | A decode step that goes to stock cannot be recorded there, so `generate` and `sample` leave the CUDA graph out for such a batch |
| Gate | Package tests on the GPU; with the tuned setting of step 9 the stress test (each row against itself alone, every size) and the `kernels` equality suites. If one fails nothing is timed |
| Regression | The invariant forward's bits must equal those saved in step 9 on the same GPU type |
| Timing | As step 9 (points, text, 64 new tokens, greedy, 3 processes), stock timed again in the same processes |
| One more stock setting | `stock-switched+graph`, batch 1-16: the prompt by `grouped_mm`, decoding by `batched_mm`, as `generate()` does, but recorded. Step 9 tried to record `grouped_mm` only. If this works, stock has a graph on these GPUs after all, and step 9's loop ratios at small batches were against too weak an opponent |
| Passes if | Time to the first token is at most 1.05x stock's wherever the prompt is above the limit, and `moehotspot.generate` needs at most 1.05x the time of the fastest stock `generate()` for all 64 tokens at every batch |
| What to expect, from step 9 | All 64 tokens at batch 128: about 1.8x faster on the A100. L40S: about 1.7x at batch 16 and 32, level from 64 |
| Not shown | Other models on these GPUs; scoring time with `patch_invariant`, which this change does not touch |

| Needed | A100 | L40S |
|---|---|---|
| Gate and regression | passed (27213546): 322 tests, 0 of 11,832 rows depend on others, 64 of 64 sequences equal, same bits as step 9 | passed (27213547): the same counts |
| Loop and `generate()`, 3 processes | done | done; the node's CPU slowed from process to process |

Result (log section 150):

| Criterion | A100 | L40S |
|---|---|---|
| All 64 tokens, `moehotspot.generate`, at most 1.05x the fastest stock's time at every batch | **met**: 0.23-0.61x (1.63-4.26x faster) | **met**: 0.39-0.90x (1.11-2.55x faster); corrected below |
| First token at most 1.05x stock's wherever the prompt is above the limit | **missed at 1 of 46 points**: 1.07x, 4.3 ms | **missed at 6 of 47 points**: 1.05-1.13x, 2.0-5.7 ms |

All misses are small prompts (512 tokens at batch 1; 128 tokens at batch 1-16). Against the expectation: the A100 gains 1.63x at batch 128,
not 1.8x; the L40S 2.12x and 1.95x at batch 16 and 32, not 1.7x, and 1.16x instead of level at 64. The added stock setting works: it
can be recorded and is the fastest stock at batch 1-16 on the A100 and 1-2 on the L40S.

Corrected (log section 153): the L40S medians are too high, as the node's CPU slowed down. The first process gives 0.99-2.15x, with 1.76x and 1.66x
at batch 16 and 32 and 0.99x at 64, close to the expectation. The criterion is still met.

## Step 14. Stock's other expert method in a CUDA graph on the H200

Approved by the owner on 2026-12-19: one job, at most 1.5 GPU hours. Design written before the run.

Question: is "stock with the graph", against which our kernels' own gain is quoted on the H200, the fastest stock can be? It was only
ever recorded with `grouped_mm`. Step 13 showed on the A100 and L40S that `batched_mm`, which `generate()` uses for decoding, can be
recorded too and is the faster one at small batches.

| Item | Choice |
|---|---|
| Arms | `stock-grouped_mm+graph`, `stock-switched+graph` (prompt by `grouped_mm`, decoding by `batched_mm`), `moehotspot+graph`; the same loop, static KV cache and tuned settings as before |
| Points | Prompt 128, 64 new tokens, GSM8K text, greedy. OLMoE and Qwen3 at batch 1, 2, 4, 8, 16, Mixtral at 1, 2, 4 |
| Repeats | 3 processes per model, the models in turn, 3 timed runs in each |
| Gate | The package's tests on the H200, which have not run there since the dispatch changed (commit 88f59de). If they fail nothing is timed |
| Rule | At every point the fastest of the two recorded stocks counts. The kernels' gain over "stock with the graph" in README and log is replaced by the ratio to it, also where ours is slower |
| What to expect | `batched_mm` costs 0.9 (OLMoE), 2.1 (Qwen3) and 14.6 ms (Mixtral) per sequence and step, read off shipped `generate()` at large batches. With the rest of the step taken from our own times, the gain should fall at batch 1 from 1.30x to about 1.1x on OLMoE and from 1.26x to about 1.03x on Qwen3, at batch 2 to about 1.27x and 1.14x, and stay as it is from batch 4 and on Mixtral |
| Not affected | Every ratio to `generate()`, which records nothing, and all equality results |
| Not shown | Longer prompts, the folded KV cache |

| Needed | OLMoE | Qwen3 | Mixtral |
|---|---|---|---|
| Three arms, 3 processes (27226051) | done | done | done |

Result (log section 151): one number changes. On Qwen3 at batch 1 the recorded `batched_mm` is the faster stock (10.14 against 10.62 ms),
so the kernels' gain there is **1.20x, not 1.26x**. At the other 12 points `grouped_mm` is the faster stock and the gain is as before within
0.02: OLMoE 1.30-1.39x, Qwen3 1.26-1.31x at batch 2-16, Mixtral 1.50-1.60x. The expectation was too pessimistic: about 1.1x on OLMoE and
1.03x on Qwen3 at batch 1.

## Step 15. The training run again, harder: higher learning rates

Approved by the owner on 2026-12-19: three jobs, at most 6.5 GPU hours. Written before any run; the result is reported whichever way it goes.

Question: steps 4 and 6 found no effect of the mismatch at learning rate 1e-6. Does stock's training break, and the invariant one not,
when training is pushed harder? Published runs that show an effect use higher rates (TBIK: 1e-5 on GSM8K), longer answers or more steps.

| Item | Choice |
|---|---|
| Arms | `stock` and `invariant`, nothing else |
| Objective | `likelihood`: one update per batch, no importance ratio, so nothing hides the mismatch (the form VeXact and Unimatch used) |
| Learning rates | 3e-6 and 1e-5. The runs of step 4 at 1e-6, same seeds and settings, are shown next to them |
| Seeds | 0, 1, 2. No seed, rate or step is added after looking at results |
| Everything else | As in step 4: OLMoE, GSM8K, 16 questions x 8 samples, 256 new tokens, 200 steps, greedy accuracy on all 1,319 test questions every 20 steps, one H200 |
| Collapse | The final accuracy is 10 points or more below the run's own best evaluation, or the run stopped on a gradient that is not finite. A stopped run counts with its last evaluation |
| Signal at a rate | `stock` collapses in 2 or 3 of 3 seeds and `invariant` in none; or no run of either arm collapses, and `invariant` minus `stock` after the last step is at least 3 points on average and above 0 in every seed. The same rule with the arms exchanged counts against us |
| No evidence | `invariant` collapses in 2 or 3 seeds and `stock` in at least one: the rate is too high for both |
| What a signal allows | A confirmation run with five new seeds, 3 to 7, at that rate only. Two rates with three seeds are a search, so a signal here is not yet a claim |
| Gate | The tests of the training code first; `invariant` stops if one log-prob differs at any step |
| What to expect | Not predicted at 1e-5. At 3e-6 probably no difference |
| Cost | Step 4 took 0.43 GPU hours per run, so about 5.2 for 12 runs; three jobs (one per seed), each limited to 2:10, at most 6.5 in total |
| Not shown | Answers above 256 tokens and more than 200 steps, where published collapses happened; larger models; separate sampler and trainer software |

| Needed | 3e-6 | 1e-5 |
|---|---|---|
| `stock` and `invariant`, 3 seeds | done, jobs 27231873, 27231875, 27231876 | done, same jobs |

Result (log section 152): **no signal at either rate**, so there is no confirmation run. At 3e-6 no run collapses; `invariant` minus `stock` is
+0.05 points (-1.97, +1.59, +0.53). At 1e-5 all six runs collapse, `invariant` included, so the rate is too high for both and shows nothing.

## Step 16. The numbers that were missing

Approved by the owner on 2026-12-19, together with steps 17 to 22. All seven designs were written before any of their runs.

How the jobs of these steps run (`jobs/steps.sh`): each one is separate and needs nobody. It runs its tests first and measures nothing if
one fails. A finished step is never repeated, so a cancelled or preempted job goes on where it stopped. If a step fails the others still
run, and the job tries the missing ones once more. Only the three seeds of step 17 wait for another job, their pilot.

Found by the audit of log section 153: energy was only measured against our own static-cache loop, the L40S speeds come from a node that
slowed down, and the README's "several times slower" for scoring with `patch_invariant` on the A100 and L40S was inferred from prompts, not measured.

| Job | Question | Arms and points |
|---|---|---|
| H200, one job per model, about 0.5 h each, limit 1:30 | Energy per new token of a whole run, against the fastest stock `generate()` | OLMoE, Qwen3, Mixtral; batch 1, 16, 64, 128; prompt 128, 64 new tokens, GSM8K text. `generate`, `generate+grouped`, `patch()` alone, `moehotspot.generate`, and with the folded KV cache on Qwen3 and Mixtral. Shipped `generate` is left out where `batched_mm` is known to be several times slower (Qwen3 from 64, Mixtral from 16) |
| L40S, about 1.3 h, limit 2:15 | OLMoE's speed again (the cluster does not let a job exclude `gl062`, the node that slowed down); scoring speed | The `generate()` table of step 13, 3 processes; one pass over 256, 1,024, 2,048 and 4,096 tokens, stock and every invariant mode |
| A100, about 0.4 h, limit 1:00 | Scoring speed | One pass, as on the L40S |

| Item | Choice |
|---|---|
| Energy | Whole runs back to back for at least 10 s per point, prompt and graph capture included; mean power (`nvidia-smi`, every 20 ms) x time / new tokens. Idle power before loading is subtracted in a second column |
| Repeats | 3 processes everywhere, tuned launch settings of steps 9 and 14 |
| Energy, what is reported | Median over processes of ours / fastest stock within a process, at every point, also where ours uses more. This replaces 0.53-0.94x as the README's energy number; the old one stays in the log |
| L40S, when the node counts as quiet | Stock at batch 1, all 64 tokens: slowest process at most 1.10x the fastest. Then the medians replace the first process of step 13, whatever they are. If not, the README keeps its numbers and the log says so. No third try |
| Scoring | The README's sentence is replaced by the measured ratio of `kernels` to stock |
| What to expect | Energy: ours lower at every point with `moehotspot.generate`, least at batch 128. L40S: 0.99-2.2x. Scoring: 2-15x stock's time |

| Needed | OLMoE | Qwen3 | Mixtral |
|---|---|---|---|
| Energy, H200, `jobs/run_energy.sbatch` | done | done | done |
| Scoring and speed, L40S, `jobs/run_scoring.sbatch` | scoring done; speed done, node not quiet | | |
| Scoring, A100, `jobs/run_scoring.sbatch` | done | | |

Result (log sections 154 and 155): energy 0.26-0.84x of the fastest stock with the cache that suits the model, but **more** than stock with the normal
cache on Qwen3 at batch 64 and 128 and on Mixtral at 128, so the expectation was wrong. L40S: stock at batch 1 spread 1.16x, above the 1.10x of the rule,
so the README keeps its numbers. Scoring takes 1.42-8.20x stock's time on the A100 and 3.40-16.79x on the L40S.

## Step 17. The training run again, with longer answers

Question: steps 4, 6 and 15 found no effect of the mismatch, with answers of 110-120 tokens. Published collapses come from much longer ones.
Does stock's training break or fall behind when the answers are several times longer?

A higher token limit alone would change nothing: 98% of the answers end before the limit of 256. The prompt has to ask for longer ones.

| Item | Choice |
|---|---|
| Arms | `stock` and `invariant`, objective `likelihood`, as in step 15 |
| Learning rate | 1e-6, the rate at which training works (step 4: 45% to 54%, and it stays there). At 3e-6 accuracy peaks early and falls, at 1e-5 it collapses for both |
| Answers | Up to 1,024 tokens |
| Instruction | Chosen by a pilot on 512 training questions, one answer each, among five texts in `moe_answer_length.py`, the first being the one used so far. Rule: of those with which at least 80% of the answers end and at least half as many are right as with the first, the one with the longest mean answer, if that is at least twice the first one's. If none qualifies there are no training runs and that is the result |
| Micro-batch | The larger of 4 and 2 sequences per backward pass with which both arms fit when every answer has 1,024 tokens. The same for both arms |
| Change to the trainer | The FP32 gradient buffers (27.6 GB) now exist only from the first backward pass to the update, so that the longer KV cache fits. The arithmetic is the same |
| Seeds | 0, 1, 2. None is added after looking at results |
| Everything else | As in step 4: OLMoE, GSM8K, 16 questions x 8 samples, 200 steps; greedy accuracy on all 1,319 test questions every 40 steps, with the new instruction and limit; one H200 per seed |
| Collapse, signal, no evidence | The rule of step 15, unchanged (`tools/grpo_harder_report.py`) |
| Gate | The tests of the training code; `invariant` stops if one log-prob differs at any step |
| What to expect | Answers of 250-400 tokens. No signal: the gap per token does not grow with the length, only more tokens have one |
| Cost | Pilot about 0.5 h (limit 2:00); 3 seeds, about 2.4 h each (limit 5:00) |
| Not shown | Larger models, harder tasks, more than 200 steps |

| Needed | Pilot | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| `jobs/run_grpo_long_pilot.sbatch`, `jobs/run_grpo_long.sbatch` | done | done | done | done |

Result (log section 156): **no signal**, +0.28 points (+1.14 / -1.06 / +0.76), no collapse. The answers started at about 450 tokens and shrank to
117-248 during training, so only the first steps test long answers. The question stays open for training in which they stay long.

## Step 18. vLLM samples, Transformers trains

Question: so far one program did both. RL frameworks sample with vLLM, whose log-probs are further from Transformers' (step 12: ratio outside
0.8-1.2 for 2.5% of the tokens, against 1.7% for Transformers' own decoding). Does that pipeline train worse than one whose two log-probs are equal?

| Item | Choice |
|---|---|
| Sampler | vLLM 0.35, default mode, as a second process on the same H200. Before every batch it gets the trainer's weights through shared memory; while the trainer works it sleeps without weights and cache (`moe_vllm_sampler.py`) |
| Arms | `stock`: the trainer takes its own log-probs, as if it had drawn the samples. `corrected`: each token weighted by p_trainer / p_sampler, at most 2 |
| Compared with | Step 4's runs of the same seeds: `stock` (Transformers samples) and `invariant` (no mismatch). Questions, steps and settings are the same; the random numbers are not, as vLLM draws with its own |
| Everything else | As in step 4: learning rate 1e-6, 256 new tokens, 200 steps, seeds 0, 1, 2; accuracy by the trainer's own greedy decoding on all 1,319 questions every 20 steps |
| Gate 1 | At the start every weight in the shared file must be the checkpoint's, bit for bit, under the checkpoint's names |
| Gate 2 | Every weight is multiplied by 1 + 5% noise. vLLM's log-probs must follow: mean gap below 0.06 before, with and after the change, while its old samples are more than 3 times that away from the changed model |
| Gate 2, amended 2026-12-20 before any training | The first run of the gate failed (jobs 27291513, 27291526, 27291539): 5% noise moves the old samples only 0.105 away, not the 0.18 asked for, whatever vLLM does. vLLM followed: 0.0204 before, 0.0253 with the change, 0.0204 after. Both limits stay; the noise is now doubled from 5% until the trainer alone has moved by more than 0.18 (at most 40%), and only then is vLLM asked |
| Reported | The gap in every step; final accuracy per seed; `stock` here minus step 4's `stock` and `invariant`, and `corrected` minus `stock` here, with the interval of step 4 |
| Signal | A difference of at least 3 points on average with the same sign in all three seeds, or a collapse (step 15's definition) in 2 or 3 seeds on one side and none on the other |
| What to expect | No signal. A mean gap of about 0.025 against 0.0105 in step 4 (all five seeds; 0.0101 for seeds 0-2) |
| Cost | 3 jobs, about 1.3 h each (limit 3:00) |
| Not shown | vLLM's batch-invariant mode as the sampler, separate GPUs, asynchronous training |

| Needed | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Both gates, both arms: `jobs/run_grpo_vllm.sbatch` | done | done | done |

Result (log section 158): **no signal** in any comparison. vLLM samples against step 4's `stock` +0.30 points and against `invariant` +0.40; `corrected`
against `stock` -1.67. No collapse. The gap was 0.016, not the expected 0.025.

## Step 19. A finished answer makes room for the next prompt

Question: step 12 found our sampler at 0.43-0.65x of vLLM's batch-invariant mode on rollouts, although it has 0.58-1.09x at a fixed length. One reason is
that `moehotspot.sample` waits for the longest answer of a group. How much does it gain if a waiting prompt takes a finished answer's place?

| Item | Choice |
|---|---|
| Change | `moehotspot.sample(..., slots=n)`: at most n sequences at a time in one static KV cache and one CUDA graph; every 16 steps finished ones leave and waiting prompts join. Without `slots` nothing changes |
| Gate | Package tests. After the timing, one pass must give the bits of every log-prob, also of sequences that joined later; if one differs the speed counts for nothing |
| Load 1 | As step 12: 128 GSM8K prompts x 2 samples, up to 512 tokens, at most 128 at a time, temperature 1, log-probs returned |
| Load 2 | The same prompts x 8 samples, 1,024 sequences, timed once per process: the last sequences, when places stay empty, matter less |
| Arms | `moehotspot.sample` invariant in groups (load 1) and with `slots` (both loads); vLLM default and batch-invariant, all in the same job |
| Models, repeats | OLMoE, Mixtral, Qwen3 on an H200, 3 processes each |
| Reported | Tokens per second and the ratio to both vLLM modes at both loads, also where it stays below 1 |
| What to expect | 1.4-1.9x over groups at load 1 and more at load 2. Still slower than vLLM's default, and slower than its batch-invariant mode on Qwen3 |
| Cost | 3 jobs, about 0.5, 1.1 and 1.0 h (limit 2:30 each) |

| Needed | OLMoE | Mixtral | Qwen3 |
|---|---|---|---|
| `jobs/run_refill.sbatch` | done | done | done |

Result (log section 159): gate met, no log-prob differs. 1.70x (OLMoE), 1.45x (Mixtral) and 1.37x (Qwen3) over groups. Against vLLM's batch-invariant
mode 0.86x, 0.98x and 0.60x at load 1, and 0.98x, 0.93x and 0.58x at load 2.

## Step 20. Longer outputs

Question: every speed against `generate()` was measured over 64 new tokens, where recording the CUDA graph is part of the time and the KV cache is still
small. What is left of it after 256 and 1,024 tokens?

| Item | Choice |
|---|---|
| Points | Prompt 128, 256 and 1,024 new tokens, batch 1, 16 and 128, GSM8K text, greedy, H200; OLMoE, Qwen3, Mixtral |
| Arms | `generate`, `generate+grouped`, `patch()` alone, `moehotspot.generate`, and with the folded KV cache on Qwen3 and Mixtral. Shipped `generate` is left out where `batched_mm` is known to be several times slower (batch 128; Mixtral from 16) |
| Timing | 3 processes, one timed run in each after a warm-up of 16 tokens; milliseconds per token and the whole run |
| Reported | The ratio to the fastest stock at every point, next to the one over 64 tokens |
| What to expect | Batch 1 and 16: the same or a little more, as the capture is spread over more tokens. Batch 128: less on Mixtral and Qwen3, where attention over the growing cache takes a larger share |
| Cost | 3 jobs, about 0.3, 0.8 and 0.9 h (limit 2:00 each) |

| Needed | OLMoE | Qwen3 | Mixtral |
|---|---|---|---|
| `jobs/run_longer.sbatch` | first run not usable; done again | first run not usable; done again | first run not usable; done again |

Result (log section 157): **not answered.** With a warm-up of only 16 tokens the first setting timed at each batch took 41-55 ms per token too long, and that
setting was always stock. The "Timing" row above was the mistake. The job script now warms up with the full length.

Rerun (log section 163, jobs 27387466-68, approved by the owner on 2026-12-20): every first setting now takes its 64-token time. As expected, the ratio stays
or grows at batch 1 and 16 (OLMoE 4.93x at 64 tokens, 6.12x at 1,024) and shrinks at batch 128 (OLMoE 2.03x to 1.60x, Qwen3 1.94x to 1.70x and
Mixtral 1.54x to 1.42x with the folded cache). With the normal static cache ours is slower than stock at batch 128 on Qwen3 and Mixtral.

## Step 21. The row limit on the A100

Question: on the A100 `patch()` hands calls of more than 128 rows to stock, and ours was still 1.7x faster at 128. From which batch on is stock faster?

| Item | Choice |
|---|---|
| Points | OLMoE, batch 128, 160, 192, 256, 384, 512; prompt 128, 64 new tokens, GSM8K text |
| Arms | `generate+grouped`; `patch()` alone and `moehotspot.generate`, each with the limit as it is and with 512 rows. Shipped `generate` was 4.7x slower than `generate+grouped` at 128 already |
| Repeats | 3 processes, 3 timed runs in each, with step 9's tuned setting |
| Rule | The limit becomes the largest tested batch up to which `moehotspot.generate` with 512 rows is at least 1.05x faster than `generate+grouped` and than itself with the old limit, in every process, at that batch and all smaller ones. If 160 fails the limit stays at 128 |
| After a change | It is tested on the model and text it was chosen on, so README and log will call it tuned on OLMoE |
| What to expect | Ours faster up to 256 at least: stock calls cuBLAS once per expert, ours runs pieces of 32 rows |
| Cost | 1 job, about 1 h (limit 2:00) |

| Needed | A100 |
|---|---|
| `jobs/run_rows.sbatch` | done |

Result (log section 160): the rule holds at 160 and 192 in every process and fails at 256, so the limit was set to 192 on the A100, tuned on OLMoE.

Second job on another node (log section 164, job 27387470, approved by the owner on 2026-12-20, with the GPU tests of the new limit): stock was faster
there, and at 192 ours was only 1.00x in every process. The rule asks for every process, of both jobs, so **the limit is 160**: 1.13-1.15x there and
1.32-1.50x in the first job.

## Step 22. Speed on the H100 and the B200

Question: step 10 showed that the bits are right on both; how fast is it there?

| Item | Choice |
|---|---|
| Job | Step 9's, unchanged: tune the launch setting on this GPU, gate (package tests, stress test against stock, equality suites with the tuned setting), then the static-cache loop and `generate()` at all points, 3 processes. No vLLM |
| Added | Stock with `batched_mm` in a CUDA graph at batch 1-16, which step 14 showed can be the fastest stock |
| Reported | The same tables as for the H200, A100 and L40S |
| What to expect | H100: ratios as on the H200, which differs only in its memory. B200: not predicted |
| Cost | 2 jobs, about 1.2 h each (limit 3:00). Both may be preempted and then go on |

| Needed | H100 | B200 |
|---|---|---|
| `jobs/run_olmoe_full.sbatch` | done | done |

Result (log section 161): gates passed. `moehotspot.generate` is 1.48-4.16x (H100) and 1.31-2.80x (B200) faster per token than the fastest stock
`generate()`. The H100's ratios are lower than the H200's at every batch, which was not expected.
