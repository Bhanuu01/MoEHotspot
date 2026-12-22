# MoEHotspot

Mixture-of-Experts models in Hugging Face Transformers: the same bits in scoring and in decoding, and faster decoding.

In reinforcement learning a model first writes answers token by token (the sampler) and then scores them in one forward
pass (the trainer). The two give different log-probs for the same tokens and weights. MoEHotspot finds the operations
that cause this and replaces them, so that both are equal in every bit. It also has Triton expert kernels that decode
faster than stock Transformers.

| Question | Result |
|---|---|
| Can scoring and decoding give the same bits? | Yes: 0 of 3,698,471 sampled tokens differ, over 1.1 million each on Mixtral-8x7B, Qwen3-30B-A3B and OLMoE-1B-7B (H200), and 0 of 55.6 million tokens sampled during training. Smaller tests also pass on an H100, B200, A100 and L40S |
| What does that cost? | Against stock on an H200, scoring takes 0.94-1.12x the time, decoding 0.63-0.98x with our expert kernels. Exact scoring takes 1.4-8.2x stock's time on an A100 and 3.4-16.8x on an L40S |
| Does it make training better? | Not measurably: two GRPO experiments on OLMoE, 5 seeds each, +0.1 points in both. It is faster: a step takes 9% and 13% less time, and less in all 19 paired runs. Higher learning rates, longer answers and vLLM as the sampler, 3 seeds each, show no benefit either |
| How fast is decoding? | On an H200 1.54-2.63x the fastest stock `generate()` on Mixtral, 1.94-4.58x on Qwen3, 2.03-4.93x on OLMoE, and up to 6.12x with 1,024-token outputs. Whole runs on OLMoE are 1.39-3.92x faster on an H100, 1.27-2.69x on a B200, 1.63-4.26x on an A100 and 0.99-2.15x on an L40S. The vLLM engine is faster than ours |
| Does it save energy? | On an H200 it takes 0.26-0.84x the energy per token of the fastest stock `generate()`, with the folded cache on Mixtral and Qwen3. With the normal cache it can take more |

```mermaid
flowchart LR
    P["prompt"] --> S["<b>sampler</b><br/>writes the answer token by token<br/>(KV cache, batch changes as answers end)"]
    P --> T["<b>trainer</b><br/>scores the same answer<br/>in one forward pass"]
    S -- "log-probs" --> Q{"same bits?"}
    T -- "log-probs" --> Q
    Q -- "stock Transformers: no<br/>(Mixtral: 0 of 64 sequences)" --> X["the trainer learns from<br/>numbers the sampler never used"]
    Q -- "with moehotspot: yes<br/>(0 of 3.7 million tokens differ)" --> OK["sampler and trainer agree<br/>in every bit"]
```

![Decoding speedup over the fastest stock generate() on an H200: 2.63x to 1.54x on Mixtral-8x7B, 4.58x to 1.94x on Qwen3-30B-A3B and 4.93x to 2.03x on OLMoE-1B-7B, from batch 1 to 128](docs/figures/speed_h200.png)

The numbers behind the figure are in the [decoding tables](#decoding-speed-nvidia-h200-bf16) below.

## Use

```bash
pip install -e .
```

```python
import moehotspot

# Faster decoding
moehotspot.patch(model)                          # model.generate() now uses our expert kernels
out = moehotspot.generate(model, input_ids)      # faster: greedy decoding from a CUDA graph
out = moehotspot.generate(model, input_ids, kv_cache="folded")  # fastest at larger batches
moehotspot.unpatch(model)

# The same bits in one pass, in decoding and in any batch
moehotspot.patch_invariant(model)
batch = moehotspot.sample(model, prompts, max_new_tokens=256, eos_token_id=eos)  # tokens and their log-probs
logprobs = moehotspot.score(model, batch)        # the same log-probs from one pass, with gradients
moehotspot.unpatch_invariant(model)
```

With `slots=128` `sample` gives the place of a finished answer to the next prompt, which is faster when answers differ in length.

The kernels' launch settings are tuned for Mixtral. The Qwen3 and OLMoE speeds below use settings tuned per model and GPU, which `patch()`
does not apply by itself. They change the speed, not the bits:

```bash
python experiments/moehotspot_tune.py --model /path/to/model --env-out fused.env
source fused.env    # before starting Python
```

The two patches can be combined, with the normal KV cache: the folded one needs stock's attention. `patch` selects our
kernels through Transformers' own experts registry. Both refuse models they cannot run exactly (other activations,
weight types or layouts). A full example is in [examples/quickstart.py](examples/quickstart.py).

## The same bits in scoring and in decoding

Measured on 64 GSM8K sequences per model with attention pinned, on an H200. Sequences whose logits and router logits are
all bit-equal to the same model's own one-pass forward:

| computed as | Mixtral, stock | Qwen, stock | OLMoE, stock | each with `patch_invariant` |
|---|---|---|---|---|
| decoding, one sequence at a time | 0/64 | 0/64 | 26/64 | 64/64 |
| decoding in batches of 16, shuffled, or with a static cache | 0/64 | 0/64 | 4/64 | 64/64 |
| one pass in padded batches of 16 | 0/64 | 5/64 | 4/64 | 64/64 |
| prompt in two chunks | 0/64 | 0/64 | 64/64 | 64/64 |
| decoding in batches with our expert kernels | 0/64 | 0/64 | 4/64 | 64/64 |

Batches of 64 give the same result, and so do 8 sequences of about 2,050 tokens in batches of 4. The results are equal
to each other, not to stock's; the mean error against FP64 is the same as stock's.

**At scale.** A sampler that adds and removes sequences while it runs (up to 128 at once, temperature 1), against shuffled one-pass
batches, on GSM8K, HumanEval, CNN/DailyMail and a few long prompts (sequences up to 8,104 tokens): 1,241,205 (OLMoE), 1,159,141 (Mixtral) and 1,298,125 (Qwen) sampled tokens with **no difference** in any log-prob, output logit or router logit (router logits compared at 10,664,371 positions). With stock the logits of 97-100% of the tokens differ. Log section 147.

**Size of stock's difference.** The log-prob of the most likely token, one pass against decoding one sequence at a time,
differs by 0.025 on average and 2.9 at worst on Mixtral (5.0 with the prompt in two chunks), 0.007 and 0.67 on Qwen, 0.002 and 0.81 on OLMoE. Decoding in
batches of 16 gives averages of 0.026, 0.008 and 0.013.

**Cause.** Two operations: the attention projections, where the matrix library picks its algorithm from the shape, and
RMSNorm, where PyTorch splits the sum over a row differently for different numbers of rows. With the decode arithmetic
in both, one sequence at a time, the one pass equals decoding on 64 of 64 sequences of every model; with it in attention,
router and experts instead, nothing changes (all 38 combinations: [Mixtral](results/consistency_mixtral/components.md),
[Qwen](results/consistency_qwen/components.md), [OLMoE](results/consistency_olmoe/components.md)). On Qwen only the output
projection matters, not q, k and v. On OLMoE RMSNorm is the whole cause. `patch_invariant(model, "minimal")` changes only
these; it is enough for one sequence at a time on an H200, not for batches of 16: decoding gives 4/64 on Mixtral and OLMoE and 4-5/64 on
Qwen, one padded pass 0/64 on Mixtral, 5/64 on Qwen and 4/64 on OLMoE.

**Cost.** Time against stock (below 1 is faster; 3 processes on Mixtral and OLMoE, 2 on Qwen; OLMoE's context ends at 4,096):

| | Mixtral | Qwen | OLMoE |
|---|---|---|---|
| one pass, 256 / 1,024 / 4,096 / 8,192 tokens | 1.02x / 1.01x / 1.02x / 1.06x | 1.04x / 1.02x / 1.01x / 1.12x | 1.03x / 1.03x / 0.94x / - |
| decoding from a CUDA graph, batch 1 / 16 / 64 | 1.11x / 0.98x / 0.89x | 1.09x / 0.89x / 0.73x | 1.06x / 0.97x / 0.98x |
| the same with our expert kernels | 0.82x / 0.65x / 0.63x | 0.88x / 0.69x / 0.73x | 0.84x / 0.71x / 0.98x |

### On other GPUs

OLMoE on three GPU types, the same 64 sequences on each. Stock is the first three rows, `patch_invariant` the last. The answers were
sampled on the L40S, those of the tables above on an H200, so the H200 has 28 equal sequences here and 26 there:

| | H200 | A100 | L40S |
|---|---|---|---|
| mean log-prob difference, decoding one sequence at a time | 0.0021 | 0.0159 | 0.0167 |
| mean log-prob difference, decoding in batches of 16 | 0.0140 | 0.0161 | 0.0168 |
| sequences equal, one at a time / in batches of 16 | 28 / 4 of 64 | 0 / 0 of 64 | 0 / 0 of 64 |
| sequences equal with `patch_invariant`, every comparison | 64 of 64 | 64 of 64 | 64 of 64 |

On the A100 and L40S stock's expert layer is a cause too. PyTorch's `grouped_mm` has a kernel with fixed tiles only for
GPUs of capability 9 and 10. Elsewhere it calls cuBLAS once per expert, so a token's bits depend on how many tokens share
its expert: 5,788 (A100) and 5,896 (L40S) of 11,832 rows differ from the same row computed alone, 0 on the H200 and 0 with
our kernels on all three. There `patch_invariant` therefore uses our expert kernels as well. Log section 144,
[results/other_gpu](results/other_gpu/).

**More GPU types.** Every comparison also gives 64 of 64 for OLMoE on an H100 and a B200 and for Qwen on an A100. The B200 first
failed (48 of 64 in padded batches) and passes with a changed attention kernel, used on every GPU type but the A100, L40S, H100 and H200 (capability 8 and 9); we do not
know why the first one failed. Log section 146, [results/gpu_types](results/gpu_types/).

**Across GPU types** the bits agree within two groups only: H200 and H100, also with stock, and A100 and L40S, only with
`patch_invariant`. Other pairs, and the B200 with any of them, differ in all 64 sequences. Sampler and trainer need GPUs of one group.

**The price on an A100 or L40S.** With `patch_invariant` our expert kernels take every call there, 32 tokens at a time on OLMoE, so long
inputs are slow. One pass over one sequence, time against stock, median of 3 processes (log section 155):

| tokens | 256 | 1,024 | 2,048 | 4,096 |
|---|---|---|---|---|
| A100 | 1.42x | 4.84x | 6.80x | 8.20x |
| L40S | 3.40x | 10.67x | 15.14x | 16.79x |

`patch()` alone promises no equality there and leaves long calls to stock.

### What does not close the gap

- **Replaying the sampler's expert choices** in the one pass leaves 0.40x of the difference on Mixtral and 0.50x on Qwen.
- **Choosing Qwen's experts from FP32 router logits.** Its BF16 router logits have an exact tie at the cut-off in 11.9% of
  the choices, and 60% of the choices that change have one. Removing the ties (3 of 386,832 choices still have one) only takes the changed choices from 14.6% to 12.5%, and the log-prob difference to 0.90x [0.80, 1.02]. Not adopted (log section 143).

### Does it matter in training?

We trained OLMoE with GRPO on GSM8K, 200 steps, 5 seeds per variant, 1,319 held-out test questions
([experiments/moe_grpo.py](experiments/moe_grpo.py)). Design and analysis were fixed before the runs. **In neither experiment did removing the
mismatch change accuracy measurably.**

**With the clipped objective**, as RL pipelines use it: the ratio of new to old probability is clipped at 1 +- 0.2, four
updates per batch. The variants differ in where the old log-probs come from.

| old log-probs | tokens with equal log-prob in sampler and trainer | ratio outside the clip range before any update | test accuracy, before → after | minus stock, points [98.3% interval] | s per step |
|---|---|---|---|---|---|
| stock, recomputed by the trainer | 28% | 0.99% | 45.0% → 52.0% | | 6.02 |
| stock, the sampler's | 24% | 0.94% | 45.0% → 52.9% | +0.9 [-1.0, +2.8] | 5.65 |
| stock, recomputed with the sampler's expert choices (R3) | 34% | 0.12% | 45.0% → 53.3% | +1.3 [-1.0, +3.8] | 6.09 |
| `patch_invariant`, the sampler's | 100% of 4.1 million checked | 0 | 44.1% → 52.1% | +0.1 [-1.9, +2.2] | 5.22 |

- Exact log-probs make the recomputation unnecessary by construction, but leaving it out did no measurable harm
  with stock's inexact ones either: that arm ended ahead of stock in all five seeds. The planned interval, over seeds and questions,
  contains 0; a t interval over the seeds alone does not ([+0.05, +1.80] at 98.3%).
  About half of the 13% saved per step comes from leaving it out.
- The model's own updates move 1.3-1.6% of the tokens out of the clip range within a batch, more than the mismatch does.
  That is probably why the mismatch has no visible effect here.

**With one update per batch.** Only the importance-corrected variant's loss uses the sampler's log-probs:

| | tokens with equal log-prob in sampler and trainer | test accuracy, before → after | minus stock, points [98.3% interval] | s per step |
|---|---|---|---|---|
| stock | 23% | 45.0% → 54.3% | | 5.09 |
| stock, importance-corrected | 23% | 45.0% → 52.7% | -1.5 [-7.4, +2.4] | 5.07 |
| stock, sampler's expert choices replayed | 30% | 45.0% → 54.3% | +0.1 [-1.7, +1.8] | 5.08 |
| `patch_invariant` | 100% of 14.3 million | 44.1% → 54.4% | +0.1 [-1.6, +1.9] | 4.65 |

One importance-corrected run lost 8 points in its last 20 steps and is included.

**At higher learning rates** (one update per batch, stock against `patch_invariant`, 3 seeds): at 3e-6 the difference is +0.05 points
(-1.97, +1.59, +0.53). At 1e-5 both collapse in every seed, to 3-23% for stock and 0-4% for `patch_invariant`: exact log-probs do not
protect against a learning rate that is too high.

**With vLLM as the sampler** (one update per batch, 3 seeds). vLLM draws the samples and Transformers trains, as RL frameworks do. The mean
log-prob gap is 0.016 against 0.010 with Transformers' own sampler. Final accuracy is 54.9%, +0.3 points [-1.9, +2.5] against
stock samples and +0.4 [-1.9, +2.8] against exact ones. Importance weights did not help (-1.7 [-4.1, +0.7]).

**With longer answers** (up to 1,024 tokens, 3 seeds): +0.28 points for `patch_invariant` (+1.14, -1.06, +0.76), no collapse. The answers
started at about 450 tokens, but training shortened them to 117-248, so this tests long answers only in the first steps.

Not covered: larger models, longer training, training in which answers stay long, sampler and trainer on separate GPUs, and effects smaller than
these intervals. Tables: [clipped](results/grpo_clipped/grpo.md), [one update](results/grpo_olmoe/grpo.md),
[higher learning rates](results/grpo_harder/harder.md), [vLLM](results/grpo_vllm/grpo_vllm.md), [longer answers](results/grpo_long/harder.md),
log sections 145, 141, 152, 158 and 156.

## Decoding speed (NVIDIA H200, BF16)

ms per output token after the first. Real text (GSM8K), prompt 128, 64 new tokens, greedy, median of 3 processes.
"Fastest stock" is the better of the two ways stock `generate()` can run its experts. All numbers, including
every setting where we are slower, are in [results/NUMBERS.md](results/NUMBERS.md) (sections 15-25).

**Mixtral-8x7B** (8 experts, 2 per token)

| batch | `generate()` as shipped | `generate()` with `grouped_mm` | `generate()` after `patch()` | `moehotspot.generate`, folded KV | fastest stock / ours |
|---|---|---|---|---|---|
| 1 | 27.93 | 34.57 | 27.53 | 10.63 | 2.63x |
| 4 | 66.68 | 34.90 | 29.63 | 18.81 | 1.86x |
| 16 | 240.94 | 41.98 | 30.24 | 25.25 | 1.66x |
| 64 | 936.36 | 43.86 | 30.79 | 28.04 | 1.56x |
| 128 | out of memory | 45.39 | 31.92 | 29.49 | 1.54x |

**Qwen3-30B-A3B** (128 experts, 8 per token)

| batch | `generate()` as shipped | `generate()` with `grouped_mm` | `generate()` after `patch()` | `moehotspot.generate`, folded KV | fastest stock / ours |
|---|---|---|---|---|---|
| 1 | 48.99 | 59.78 | 51.01 | 10.69 | 4.58x |
| 4 | 49.66 | 60.39 | 52.15 | 12.82 | 3.87x |
| 16 | 50.39 | 59.95 | 51.90 | 17.06 | 2.95x |
| 64 | 148.28 | 60.38 | 60.23 | 28.19 | 2.14x |
| 128 | 280.08 | 59.95 | 60.71 | 30.85 | 1.94x |

**OLMoE-1B-7B** (64 experts, 8 per token), on three GPU types. Fastest stock `generate()` / `moehotspot.generate`, per token after the
first and for all 64 tokens with the prompt:

| batch | H200, per token | all 64 | A100, per token | all 64 | L40S, per token | all 64 |
|---|---|---|---|---|---|---|
| 1 | 4.93x | 4.59x | 4.21x | 3.84x | 1.99x | 1.89x |
| 4 | 3.84x | 3.64x | 3.19x | 2.93x | 2.24x | 2.15x |
| 16 | 3.44x | 3.24x | 4.27x | 3.92x | 1.81x | 1.76x |
| 64 | 2.15x | 2.02x | 3.02x | 2.76x | 0.99x | 0.99x |
| 128 | 2.03x | 1.84x | 1.73x | 1.63x | 1.16x | 1.13x |

H200 and A100: median of 3 processes. **L40S: the first process only.** The node's CPU slowed down during the job, which hurt stock (10.79, 14.44
and 17.82 ms per token at batch 1) far more than ours (5.43, 5.65, 5.84), so the medians (2.55x at batch 1, 1.18x at batch 64, per token)
flatter us. An earlier job with three steady processes agrees with the first one: 1.94x and 0.99x. Stock's own time on the A100 varies by
node: on a second one it was faster, and at batch 128 ours was 1.39-1.40x per token and 1.34-1.35x for all 64 tokens (log section 164).

**OLMoE on an H100 and a B200**, the same comparison, median of 3 processes (log section 161). The gain is smaller than on the H200:

| batch | H100, per token | all 64 | B200, per token | all 64 |
|---|---|---|---|---|
| 1 | 4.16x | 3.92x | 2.80x | 2.69x |
| 4 | 3.05x | 2.91x | 2.27x | 2.20x |
| 16 | 2.38x | 2.28x | 2.12x | 2.04x |
| 64 | 1.62x | 1.55x | 1.39x | 1.36x |
| 128 | 1.48x | 1.39x | 1.31x | 1.27x |

The first token takes at most 1.13x stock's time on the A100 and L40S (5.7 ms), and at most 1.05x from 4,096 prompt tokens on.

`patch()` with the model's own `generate()` is slower than the fastest stock at some batches: on the H200 by 7-8% at batch 1-8 and
1% from 64, on the A100 by 4-6% at batch 1-4, on the L40S by 8% at batch 1 and 9% at 64, on the H100
by 2% from 64, on the B200 by 2-4% at batch 1-4 and 2% from 64. It is level or faster elsewhere.

All times: [H200, H100 and B200](results/olmoe_full/full_setup.md), [A100 and L40S](results/olmoe_prompt_to_stock/full_setup.md) (medians), log sections
148, 150, 153 and 161.

**Longer outputs.** The tables above are for 64 new tokens. Fastest stock `generate()` / `moehotspot.generate` per token after the first, H200,
median of 3 processes, for 64 → 256 → 1,024 new tokens (folded KV cache on Mixtral and Qwen3):

| batch | OLMoE | Qwen3 | Mixtral |
|---|---|---|---|
| 1 | 4.93x → 5.76x → 6.12x | 4.58x → 5.05x → 4.94x | 2.63x → 2.73x → 2.68x |
| 16 | 3.44x → 3.69x → 3.68x | 2.95x → 3.14x → 3.12x | 1.66x → 1.66x → 1.66x |
| 128 | 2.03x → 1.97x → 1.60x | 1.94x → 1.86x → 1.70x | 1.54x → 1.48x → 1.42x |

At batch 128 the gain shrinks as attention over the growing cache takes a larger share. There the normal static cache is slower than stock on
Qwen3 and Mixtral with long outputs (0.33x and 0.40x at 1,024 tokens), so use the folded one. Log section 163, [results/longer_outputs](results/longer_outputs/).

**Where the gain comes from.** Three separate things, measured separately in our own static-cache loop:

- **CUDA graph:** most of the gain at batch 1, and most of it on Qwen (60.31 to 10.14 ms at batch 1 without our
  kernels). It removes the CPU's launching work.
- **Expert kernels:** 1.28-1.60x over stock with the graph on Mixtral at prompt 128. On Qwen 1.20x at batch 1, 1.26-1.31x at batch 2-16 and
  1.16x at batch 32; nothing at batch 64 and above, where stock's experts run. `patch()` alone is 3-5% slower
  than `generate()` as shipped on Qwen at batch 1-16. On OLMoE 1.27-1.39x up to batch 32 on an H200. On an A100 1.47x at
  batch 1 and 4.30x at batch 16, on an L40S 1.55x at batch 1 and 2.07x at batch 2, against a graph with stock's other expert method,
  `batched_mm`; at batch 4-16 on the L40S a graph does not help stock, and on the A100 stock was not recorded above batch 16. On the H200 both of stock's methods were recorded at small batches and the
  faster one counts ([tables](results/stock_recorded/full_setup.md), log section 151).
- **Folded KV cache:** Transformers copies the cache 4x (Mixtral) or 8x (Qwen) at every step. Not copying it
  takes Mixtral at prompt 512, batch 128 from 88.28 to 31.54 ms.

On Mixtral at batch 1-64 our kernels read expert weights at an estimated 84-85% of peak memory bandwidth, stock at 42-52% (log section 123).

**Energy.** GPU energy per new token of a whole run on an H200, `moehotspot.generate` / fastest stock `generate()`, median of 3 processes:

| batch | OLMoE, normal cache | Qwen3, folded | Qwen3, normal | Mixtral, folded | Mixtral, normal |
|---|---|---|---|---|---|
| 1 | 0.29x | 0.31x | 0.33x | 0.39x | 0.39x |
| 16 | 0.51x | 0.26x | 0.32x | 0.69x | 0.73x |
| 64 | 0.74x | 0.80x | **1.18x** | 0.79x | 0.96x |
| 128 | 0.78x | 0.84x | **1.46x** | 0.82x | **1.10x** |

With the normal cache ours takes more energy than stock at large batches, because it copies the cache at every step. At two points stock's slower
setting needs less energy than its faster one; against that one ours takes 0.51x (Qwen3, batch 16) and 0.52x (Mixtral, batch 1), folded.
[Table](results/energy_generate/energy.md), log section 154.

### Against vLLM and SonicMoE

**The vLLM engine is faster end to end at every point we measured.** Time per token, ours / vLLM:

| | our folded KV cache | our normal static cache |
|---|---|---|
| Mixtral, real text, prompt 128, batch 1-128 | 1.07-1.29x | 1.10-1.75x (up to 2.88x at longer prompts) |
| Qwen3, filler text, prompt 128, batch 1-128 | 1.78-2.21x | 1.95-3.85x |
| OLMoE, real text, prompt 128-2,048, batch 1-128 | not used | 1.31-1.82x |

vLLM is a serving engine with its own attention and scheduler, and it does not reproduce stock's bits. Use
MoEHotspot when you need Transformers itself.

**Sampling with exact log-probs** (temperature 1, H200). Throughput of `moehotspot.sample` with `patch_invariant` over vLLM's:

| | OLMoE | Mixtral | Qwen3 |
|---|---|---|---|
| over vLLM's batch-invariant mode, 256 tokens each, batch 1-128 | 0.75-1.09x | 1.03-1.09x | 0.58-0.96x |
| answers that end by themselves, 256 sequences, with `slots` | 0.86x | 0.98x | 0.60x |
| the same, 1,024 sequences | 0.98x | 0.93x | 0.58x |
| over vLLM's default, 256 tokens each, batch 1-128 | 0.54-0.67x | 0.61-0.85x | 0.40-0.59x |
| answers that end by themselves, 256 sequences, with `slots` | 0.57x | 0.68x | 0.43x |
| the same, 1,024 sequences | 0.75x | 0.68x | 0.45x |

vLLM's batch-invariant mode also agrees with its own one pass in every token, on all three models. It does not agree with a
Transformers trainer: 1.5%, 47% and 59% of the log-probs equal the exact one pass, about as many as with vLLM's default (which does not
agree with its own one pass either: 73-98% of the log-probs). Ours equals the Transformers
one pass in 100%. So ours is for training inside Transformers. Without `slots`, `moehotspot.sample` waits for the longest answer of a
batch; filling free places makes it 1.70x (OLMoE), 1.45x (Mixtral) and 1.37x (Qwen3) faster on 256 sequences, with the same exactness. Log sections 149 and 159,
[results/sampler](results/sampler/), [results/refill](results/refill/).

**One expert layer**, the kernels alone, on the same real decode calls (µs, mean of 3 layers, 3 processes). SonicMoE
and vLLM's CuteDSL kernel (its default on an H200) ran with their own tuning, checked for every call:

| batch | Mixtral: ours | stock | SonicMoE | vLLM, better kernel | Qwen3: ours | stock | SonicMoE | vLLM, better kernel |
|---|---|---|---|---|---|---|---|---|
| 1 | **174** | 345 | 409 | 178 | 39 | 84 | 101 | **30** |
| 4 | **486** | 900 | 879 | 507 | 84 | 163 | 212 | **79** |
| 16 | **617** | 1085 | 1110 | 633 | 180 | 301 | 374 | **177** |
| 32 | **648** | 1094 | 1155 | 677 | 258 | 361 | 433 | **201** |
| 64 | 697 | 1067 | 1203 | **673** | 402 | 401 | 479 | **240** |
| 128 | 706 | 1069 | 1172 | **686** | 429 | 429 | 517 | **256** |

- **vLLM's kernels** are within 5% of ours on Mixtral: slower up to batch 32, faster from 48. On Qwen3 they are level
  at batch 8 and faster elsewhere, by 1.7x at batch 64 and above, where our kernels hand over to stock.
- **SonicMoE** is slower than ours per layer at every batch: 1.6-2.7x our time up to batch 32, 1.1-1.8x above. Decoding the whole model in the same CUDA-graph loop
  with the folded cache it takes 1.53-1.65x our time on Mixtral and 1.10-1.49x on Qwen3. Its prefill is faster than
  stock's at larger batches, and ours is stock's. It was designed for training,
  which is not compared here.
- Only ours equals stock bit for bit (162 of 162 calls here; the others 0 of 162).
- **vLLM's batch-invariant MoE kernel** takes 1.24-1.87x our time per call on Mixtral (median 1.33x), its default kernel 0.99-1.08x,
  and neither equals stock (1 of 384 rows); log section 122.

Tables: [results/fair_27138100/fair.md](results/fair_27138100/fair.md), log section 142.

## What is bit-exact with stock

On an H200:

| Claim | Evidence |
|---|---|
| Each expert call equals stock | Stress cases in the range our kernels take: 0 of 40,576 differ in any bit on Mixtral (9.1 billion output elements), 0 of 18,624 on Qwen, 0 of 14,144 on OLMoE. Larger calls, which `patch()` leaves to stock, were run too, also without a difference (72,640, 27,840 and 21,184 cases in all). All row counts, cancellation, subnormal, Inf and NaN inputs, and real calls. Also without Triton's FP fusion (0 of 8,256) |
| One row equals the same row in any batch | 0 of 2,880 placements in batches of 2-128 change a row's bits, as for stock on an H200 (log section 120) |
| Whole-model decoding equals stock | With one attention backend pinned: tokens equal stock's in every Mixtral run (batch 1-128, prompt 128-8192: 36 of 36 with the normal and the folded KV cache, 27 of 27 with the expanded one, which runs out of memory in the rest); Qwen: the gate at batch 1, 8, 32 |
| Generated tokens with default settings | Often differ from stock at larger batches, with or without our kernels, because PyTorch's default attention choice is not repeatable. In the runs of the tables above, `patch()` gave `generate()`'s tokens at batch 1-4 on both models; `moehotspot.generate` did on Qwen3 and did not on Mixtral at batch 1, 2 and 4 (0 of 1, 1 of 2 and 2 of 4 sequences, in all 3 processes) |

These are tests with one set of versions, not a proof. On an A100 or L40S nothing can equal stock, because stock's own bits
there depend on how many tokens share an expert. The exactness of `patch_invariant` is another property: a token gets the
same bits in one pass, in decoding and in any batch tested.

## How it works

One decoding step with `moehotspot.generate`:

```mermaid
flowchart TD
    G["one CUDA graph per step<br/>(no Python between kernels)"] --> A["each layer: attention<br/>(with the folded KV cache: no copies)"]
    A --> R["router: top-k experts for each token"]
    R --> D{"rows in this expert call"}
    D -- "1-2" --> K1["one program per route<br/>gate+up+SwiGLU, then down+combine"]
    D -- "3-128" --> K2["stable sort of the routes, then one program<br/>per expert and tile: each expert's weights read once"]
    D -- "above 128" --> K3["stock Transformers experts"]
    K1 --> O["output equal to stock in every bit"]
    K2 --> O
    K3 --> O
```

| rows per expert call | path on an H200 |
|---|---|
| 1-2 | one program per route, gate+up+SwiGLU and down+combine in two kernels |
| 3-128 | stable route sort, then one program per expert and tile, so each expert's weights are read once |
| above 128 | stock Transformers |

On GPUs where stock's bits depend on the number of rows, `patch()` hands over above 160 rows (A100, tuned on OLMoE on two nodes) or 64 rows (L40S). With
`patch_invariant` our kernels take every size there, in pieces, with stock's backward pass.

Exactness comes from keeping stock's rounding points: BF16 after each projection and after SiLU, and an FP32
combine. With two experts per token the order of the two additions cannot matter. With more, the kernel stores
each expert's output and stock's own operations do the sum.

**KV cache.** Transformers copies the KV cache at every static-cache step, once per query head of a group.
[kv_cache.py](moehotspot/kv_cache.py) has two ways to avoid it: `expanded` (store the copies, more memory) and
`folded` (no copies; equal to stock when attention is pinned to one backend).

**Invariant forward.** Projections, router, attention and RMSNorm run with a fixed tile size and a fixed order of
additions, so nothing depends on the number of rows ([invariant.py](moehotspot/invariant.py)). Only the forward is changed.
The backward pass differentiates stock's operations at the new forward's values, so gradients are close to stock's but not bit-equal
(tests on small models: cosine above 0.999, norm within 1%).

## Limits

- Mixtral and Qwen3 were timed on an H200 only, OLMoE also on an H100, B200, A100 and L40S. The
  million-token test ran on H200s.
- On an A100 or L40S `patch_invariant` makes long inputs up to 8x and 17x slower. On an L40S nothing is gained at batch 64 and little
  above it (whole runs 1.09-1.13x).
- Prefill is not accelerated. `moehotspot.generate` is greedy and needs prompts of equal length.
- On an H200, calls the kernels do not take run stock's experts: more than 128 rows or 256 routes (top-8: more than 32 rows),
  tensors that are not BF16 or not contiguous, and calls that need gradients.
- Equal bits need the same software versions and GPUs of one group on both sides (H200 and H100, or A100 and L40S).
- A bit-equal sampler and trainer for an MoE model exists in VeXact, and batch-invariant modes in vLLM and SGLang. What we add is which
  operations cause the mismatch, and on which GPUs: [docs/related_work.md](docs/related_work.md).

## Tests

```bash
pip install -e ".[test]" && python -m pytest
```

The tables and figures in `tools/` need the `analysis` extra: `pip install -e ".[analysis]"`.

Without a GPU the real kernels run in Triton's CPU interpreter and are compared with stock bit for bit on inputs
whose sums are exact: Mixtral- and Qwen3-shaped layers (8 and 128 experts, top-2 and top-8, FP32 and BF16 gates),
other expert counts and top-1, small tiles so every K loop runs several blocks, sizes that are not a multiple of
any tile, both route sorts (also against `torch.sort`), and every fallback boundary (128/129 rows, 256/264
routes). Twelve deliberately broken kernels must be caught, each by the path it breaks. On a GPU, whole patched
models must also give stock's logits and tokens bit for bit, against both `grouped_mm` and `batched_mm`; GPU
arithmetic on real weights is checked by `experiments/moehotspot_stress.py` and `experiments/moe_kv_exact_check.py`.

## Repository

| path | role |
|---|---|
| `moehotspot/` | the package: kernels, Transformers plug-in, invariant forward, CUDA-graph decoding, sampling and scoring, KV caches |
| `experiments/` | one script per experiment (below); run them from the repository root |
| `tests/` | the test suite (536 tests, below) |
| `results/` | the output of every GPU job: logs, CSV, JSON and tables ([index](results/README.md), which starts with the final table of each claim) |
| `jobs/` | the Slurm scripts that made them ([jobs/README.md](jobs/README.md)) |
| `tools/` | tables and figures from the raw results; `tools/diagnostics/`: early checks |
| `docs/` | [experiment log](docs/experiment_log.md) with every command, result and caveat (corrections in sections 128, 150, 153, 157, 164, 165 and 166); [what each step had to show](docs/results_checklist.md), written before its run; [related work](docs/related_work.md) and [references](docs/references.md); `docs/figures/`: the README's figure and the script that draws it |
| `report/` | the course report (NeurIPS format): LaTeX source, figures and [PDF](report/main.pdf) |
| `examples/` | [quickstart.py](examples/quickstart.py) |

The scripts in `experiments/`:

| script | role |
|---|---|
| `moe_mismatch_components.py`, `moe_invariant_check.py`, `moe_router_ties.py` | which component causes the mismatch; equality, accuracy and cost of the invariant forward; the router-tie test |
| `moe_exact_scale.py`, `moe_sample_bench.py`, `moe_sample_vllm.py` | sampler against trainer over a million tokens; the exact sampler against vLLM |
| `moe_grpo.py`, `moe_vllm_sampler.py`, `moe_answer_length.py` | the training experiments; vLLM as their sampler; the choice of an instruction for long answers |
| `moehotspot_stress.py`, `moehotspot_tune.py` | exactness stress test and launch tuning for any supported model |
| `mixtral_cuda_graph_decode_benchmark.py`, `mixtral_generate_benchmark.py` | speed and energy on our loop; speed of ordinary `generate()` |
| `moe_layer_fair_bench.py`, `mixtral_vllm_e2e.py` | comparisons with tuned SonicMoE and vLLM, per layer and end to end (`moe_layer_capture_bench.py`, `moe_layer_vllm_bench.py`: the earlier ones) |
| `moe_exact_stress.py`, `moe_kv_exact_check.py`, `moe_batch_invariance.py`, `moe_batch_invariance_vllm.py` | exactness checks on Mixtral, and vLLM's MoE kernel |
| `moe_*_tune.py`, `moe_step_profile.py`, `moe_path_timing.py`, `moe_cost_model.py` | launch tuning, profiling, a descriptive fit of kernel time (it does not drive any choice) |
| `moe_fused_check.py`, `moe_grouped_small_check.py`, `moe_route_sort_check.py`, `moe_planA_diag.py`, `moe_power.py`, `pick_launch_configs.py`, `analyze_e2e.py` | kernel checks, diagnostics, power sampling, launch-config choice and the tables of sections 94-121 |
| `mixtral_triton_generation_benchmark.py`, `mixtral_batch_baseline.py`, `mixtral_decode_quality_check.py`, `mixtral_serving_sim.py`, `moe_invariance_suite.py` | the earlier Mixtral benchmarks and checks (sections up to 122) |
| `moe_rl_*.py` | the first mismatch study, with vLLM as sampler (log sections 125-127) |
| `moe_fixed_triton_baseline.py` | the old name of `moehotspot/kernels.py`, which the earlier scripts import |

The log records the commands as they were run, from the repository root before the scripts moved to `experiments/` (section 166).

## Reproducing

Versions: PyTorch 2.15, Transformers 5.22.2, Triton 3.9; vLLM 0.35 in a separate environment. Mixtral in BF16
needs about 100 GB of GPU memory. Weights are not stored here.

```bash
python experiments/mixtral_cuda_graph_decode_benchmark.py \
  --implementations stock-default,stock-grouped_mm+graph,hybrid@adaptive-all-fused/128+graph \
  --batch-sizes 1,4,16 --prompt-length 128 --new-tokens 64 --repeats 3
```
