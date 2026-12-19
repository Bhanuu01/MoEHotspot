# MoEHotspot

Faster Mixture-of-Experts decoding for Hugging Face Transformers, with the same arithmetic as stock.

MoEHotspot replaces the expert layer with Triton kernels chosen by the number of token rows in each call, and
can replay decoding from a CUDA graph. Each expert call is bit-identical to stock Transformers on an H200 with
the versions below. Measured on Mixtral-8x7B and Qwen3-30B-A3B in BF16.

## Use

```bash
pip install -e .
```

```python
import moehotspot

moehotspot.patch(model)                          # model.generate() now uses our expert kernels
out = moehotspot.generate(model, input_ids)      # faster: greedy decoding from a CUDA graph
out = moehotspot.generate(model, input_ids, kv_cache="folded")  # fastest at larger batches
moehotspot.unpatch(model)
```

`patch` selects our kernels through Transformers' own experts registry. It refuses models it cannot run exactly
(other activations, weight types or layouts), and calls outside the tuned range go to stock. A full example is in
[examples/quickstart.py](examples/quickstart.py).

## Results (NVIDIA H200, BF16)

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

**Where the gain comes from.** Three separate things, measured separately in our own static-cache loop:

- **CUDA graph:** most of the gain at batch 1, and most of it on Qwen (60.31 to 10.60 ms at batch 1 without our
  kernels). It removes the CPU's launching work.
- **Expert kernels:** 1.28-1.61x over stock with the graph on Mixtral at prompt 128. On Qwen 1.26x at batch 1 and
  1.16x at batch 32; nothing at batch 64 and above, where stock's experts run. `patch()` alone is 3-5% slower
  than `generate()` as shipped on Qwen at batch 1-16.
- **Folded KV cache:** Transformers copies the cache 4x (Mixtral) or 8x (Qwen) at every step. Not copying it
  takes Mixtral at prompt 512, batch 128 from 88.28 to 31.54 ms.

Our kernels read expert weights at 84-85% of peak memory bandwidth, stock at 42-52%. Energy per token on Mixtral:
0.53-0.94x of stock.

### Against vLLM and SonicMoE

**The vLLM engine is faster end to end at every point we measured.** Time per token, ours / vLLM:

| | our folded KV cache | our normal static cache |
|---|---|---|
| Mixtral, real text, prompt 128, batch 1-128 | 1.07-1.29x | 1.10-1.75x (up to 2.88x at longer prompts) |
| Qwen3, filler text, prompt 128, batch 1-128 | 1.78-2.21x | 1.95-3.85x |

vLLM is a serving engine with its own attention and scheduler, and it does not reproduce stock's bits. Use
MoEHotspot when you need Transformers itself.

**One expert layer**, the kernels alone, on the same real decode calls (µs, mean of 3 layers, 3 processes). SonicMoE
and vLLM's CuteDSL kernel (its default on an H200) ran with their own tuning, checked for every call:

| batch | Mixtral: ours | stock | SonicMoE | vLLM, better kernel | Qwen3: ours | stock | SonicMoE | vLLM, better kernel |
|---|---|---|---|---|---|---|---|---|
| 1 | **174** | 345 | 409 | 178 | 39 | 84 | 101 | **30** |
| 4 | **486** | 900 | 879 | 507 | 84 | 163 | 212 | **79** |
| 16 | **617** | 1085 | 1110 | 633 | 181 | 301 | 374 | **177** |
| 32 | **648** | 1094 | 1155 | 677 | 258 | 361 | 434 | **201** |
| 64 | 698 | 1067 | 1203 | **673** | 402 | 401 | 479 | **240** |
| 128 | 706 | 1069 | 1172 | **686** | 429 | 429 | 517 | **256** |

- **vLLM's kernels** are within 5% of ours on Mixtral: slower up to batch 32, faster from 48. On Qwen3 they are level
  at batch 8 and faster elsewhere, by 1.7x at batch 64 and above, where our kernels hand over to stock.
- **SonicMoE** takes 1.6-2.7x our time per layer up to batch 32. Decoding the whole model in the same CUDA-graph loop
  with the folded cache it takes 1.53-1.65x our time on Mixtral and 1.10-1.49x on Qwen3. Its prefill is faster than
  stock's at larger batches, and ours is stock's. It was designed for training,
  which is not compared here.
- Only ours equals stock bit for bit (162 of 162 calls here; the others 0 of 162).

Tables: [results/fair_27138100/fair.md](results/fair_27138100/fair.md), log section 142.

## The same bits in one pass and in decoding

Scoring a finished sequence in one forward pass does not give the log-probs that decoding it token by token gave.
In reinforcement learning that is the gap between sampler and trainer. Measured on 64 GSM8K sequences with attention
pinned, on Mixtral-8x7B, Qwen3-30B-A3B and OLMoE-1B-7B. The log-prob of the most likely token differs by 0.025 on
average and 2.9 at worst on Mixtral, 0.007 and 0.67 on Qwen, 0.002 and 0.81 on OLMoE.

```python
moehotspot.patch_invariant(model)                # can be combined with moehotspot.patch(model)
```

Sequences whose logits and router logits are all bit-equal to the same model's own one-pass forward:

| computed as | Mixtral, stock | Qwen, stock | OLMoE, stock | each with `patch_invariant` |
|---|---|---|---|---|
| decoding, one sequence at a time | 0/64 | 0/64 | 26/64 | 64/64 |
| decoding in batches of 16, shuffled, or with a static cache | 0/64 | 0/64 | 4/64 | 64/64 |
| one pass in padded batches of 16 | 0/64 | 5/64 | 4/64 | 64/64 |
| prompt in two chunks | 0/64 | 0/64 | 64/64 | 64/64 |
| decoding in batches with our expert kernels | 0/64 | 0/64 | 4/64 | 64/64 |

Batches of 64 give the same result, and so do 8 sequences of about 2,050 tokens in batches of 4.

Time against stock (below 1 is faster; 3 processes on Mixtral and OLMoE, 2 on Qwen; OLMoE's context ends at 4,096):

| | Mixtral | Qwen | OLMoE |
|---|---|---|---|
| one pass, 256 / 1,024 / 4,096 / 8,192 tokens | 1.02x / 1.01x / 1.02x / 1.06x | 1.04x / 1.02x / 1.01x / 1.12x | 1.03x / 1.03x / 0.94x / - |
| decoding from a CUDA graph, batch 1 / 16 / 64 | 1.11x / 0.98x / 0.89x | 1.09x / 0.89x / 0.73x | 1.06x / 0.97x / 0.98x |
| the same with our expert kernels | 0.82x / 0.65x / 0.63x | 0.88x / 0.69x / 0.73x | 0.84x / 0.71x / 0.98x |

The mean error against FP64 is the same as stock's.

Two operations cause the difference: the attention projections, where the matrix library picks its algorithm from
the shape, and RMSNorm, where PyTorch splits the sum over a row differently for different numbers of rows. With the
decode arithmetic in both, one sequence at a time, the one pass equals decoding on 64 of 64 sequences of every model;
with it in attention, router and experts instead, nothing changes (all 38 combinations:
[Mixtral](results/consistency_mixtral/components.md), [Qwen](results/consistency_qwen/components.md),
[OLMoE](results/consistency_olmoe/components.md)). On Qwen only the output projection matters, not q, k and v. On
OLMoE RMSNorm is the whole cause. `patch_invariant(model, "minimal")` changes only these; it is enough for one
sequence at a time, not for padded batches (4/64 on Mixtral and OLMoE, 5/64 on Qwen).

### Does it matter in training?

We trained OLMoE with GRPO on GSM8K in four ways, 5 seeds each, 200 steps ([moe_grpo.py](moe_grpo.py); the design and
the analysis were fixed before these runs). **In this setting, removing the mismatch did not change accuracy
measurably.**

| | tokens with equal log-prob in sampler and trainer | test accuracy, before → after | minus stock, points [98.3% interval] | s per step |
|---|---|---|---|---|
| stock | 23% | 45.0% → 54.3% | | 5.09 |
| stock, importance-corrected | 23% | 45.0% → 52.7% | -1.5 [-7.4, +2.4] | 5.07 |
| stock, sampler's expert choices replayed | 30% | 45.0% → 54.3% | +0.1 [-1.7, +1.8] | 5.08 |
| `patch_invariant` | 100% of 14.3 million | 44.1% → 54.4% | +0.1 [-1.6, +1.9] | 4.65 |

With our forward each step was 8-10% faster in every seed (6% per token; its answers were a little shorter). The gain
is in sampling (2.47 s against 3.15 s per step); the training pass is slower (1.97 s against 1.74 s). So exact
agreement costs nothing here, and the two log-probs can be compared with `==` while training. One importance-corrected
run lost 8 points in its last 20 steps and is included.
Not covered: larger models, longer training, several updates per batch, a separate serving engine as sampler.
[Table and figure](results/grpo_olmoe/grpo.md).

Limits: only the forward is changed; gradients are stock's. The results are equal to each other, not to stock's.
Batch-invariant forwards exist in other projects ([docs/references.md](docs/references.md)).

## What is bit-exact

| Claim | Evidence |
|---|---|
| Each expert call equals stock | Mixtral: 0 of 72,640 stress cases (34.4 billion output elements) differ in any bit; Qwen: 0 of 27,840; OLMoE: 0 of 21,184. All row counts, cancellation, subnormal, Inf and NaN inputs, and real calls |
| Whole-model decoding equals stock | With one attention backend pinned: tokens equal stock's in every Mixtral run (batch 1-128, prompt 128-8192: 36 of 36 with the normal and the folded KV cache, 27 of 27 with the expanded one, which runs out of memory in the rest); Qwen: the gate at batch 1, 8, 32 |
| Generated tokens with default settings | Often differ from stock at larger batches, with or without our kernels, because PyTorch's default attention choice is not repeatable. In the runs of the tables above, `patch()` gave `generate()`'s tokens at batch 1-4 on both models; `moehotspot.generate` did on Qwen3 and did not on Mixtral at batch 1 (0 of 1 sequence, in all 3 processes) |

These are tests on an H200 and one set of versions, not a proof. On an A100 or L40S nothing can equal stock: PyTorch's
`grouped_mm` has no kernel of its own there, and a token's bits depend on how many tokens share its expert. What holds on
those two (OLMoE) is that `patch_invariant` gives a token the same bits in one pass, in decoding and in any batch tested.

## How it works

| rows per expert call | path |
|---|---|
| 1-2 | one program per route, gate+up+SwiGLU and down+combine in two kernels |
| 3-128 | stable route sort, then one program per expert and tile, so each expert's weights are read once |
| above 128 | stock Transformers |

Exactness comes from keeping stock's rounding points: BF16 after each projection and after SiLU, and an FP32
combine. With two experts per token the order of the two additions cannot matter. With more, the kernel stores
each expert's output and stock's own operations do the sum.

**KV cache.** Transformers copies the KV cache at every static-cache step, once per query head of a group.
[kv_cache.py](moehotspot/kv_cache.py) has two ways to avoid it: `expanded` (store the copies, more memory) and
`folded` (no copies; equal to stock when attention is pinned to one backend).

## Limits

- Tuned and timed end to end on two models and one GPU type (H200). OLMoE runs with the same code, untuned.
- Prefill is not accelerated. `moehotspot.generate` is greedy and needs prompts of equal length.
- On an H200, calls the kernels do not take run stock's experts: more than 128 rows or 256 routes (top-8: more than 32 rows),
  tensors that are not BF16 or not contiguous, and calls that need gradients.

## Tests

```bash
pip install -e ".[test]" && python -m pytest
```

Without a GPU the real kernels run in Triton's CPU interpreter and are compared with stock bit for bit on inputs
whose sums are exact: Mixtral- and Qwen3-shaped layers (8 and 128 experts, top-2 and top-8, FP32 and BF16 gates),
other expert counts and top-1, small tiles so every K loop runs several blocks, sizes that are not a multiple of
any tile, both route sorts (also against `torch.sort`), and every fallback boundary (128/129 rows, 256/264
routes). Twelve deliberately broken kernels must be caught, each by the path it breaks. On a GPU, whole patched
models must also give stock's logits and tokens bit for bit, against both `grouped_mm` and `batched_mm`; GPU
arithmetic on real weights is checked by `moehotspot_stress.py` and `moe_kv_exact_check.py`.

## Repository

| path | role |
|---|---|
| `moehotspot/` | the package: kernels, Transformers plug-in, CUDA-graph decoding, KV caches |
| `mixtral_cuda_graph_decode_benchmark.py`, `mixtral_generate_benchmark.py` | speed and energy on our loop; speed of ordinary `generate()` |
| `moe_exact_stress.py`, `moe_kv_exact_check.py`, `moe_batch_invariance.py` | exactness checks on the real model |
| `moehotspot_stress.py`, `moehotspot_tune.py` | exactness stress test and launch tuning for any supported model (Qwen3-MoE) |
| `moe_layer_fair_bench.py`, `mixtral_vllm_e2e.py` | comparisons with tuned SonicMoE and vLLM, per layer and end to end (`moe_layer_capture_bench.py`, `moe_layer_vllm_bench.py`: the earlier ones) |
| `moe_*_tune.py`, `moe_step_profile.py`, `moe_path_timing.py`, `moe_cost_model.py` | launch tuning, profiling, a descriptive fit of kernel time (it does not drive any choice) |
| `moe_rl_*.py` | sampler vs trainer mismatch study (log section 127) |
| `tools/` | tables and figures from the raw results |
| `results/`, `jobs/` | raw results and the Slurm scripts that made them (`jobs/README.md`) |
| [docs/experiment_log.md](docs/experiment_log.md) | full experiment log with every command and caveat; corrections in section 128 |
| [docs/references.md](docs/references.md) | related work |

## Reproducing

Versions: PyTorch 2.15, Transformers 5.22.2, Triton 3.9; vLLM 0.35 in a separate environment. Mixtral in BF16
needs about 100 GB of GPU memory. Weights are not stored here.

```bash
python mixtral_cuda_graph_decode_benchmark.py \
  --implementations stock-default,stock-grouped_mm+graph,hybrid@adaptive-all-fused/128+graph \
  --batch-sizes 1,4,16 --prompt-length 128 --new-tokens 64 --repeats 3
```
