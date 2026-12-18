# MoEHotspot

Faster Mixture-of-Experts decoding for Hugging Face Transformers, with the same arithmetic as stock.

MoEHotspot replaces the expert layer with Triton kernels chosen by the number of token rows in each call, and
can replay decoding from a CUDA graph. Each expert call is bit-identical to stock Transformers on an H200 with
the versions below. It was developed and measured on Mixtral-8x7B in BF16.

## Use

```bash
pip install -e .
```

```python
import moehotspot

moehotspot.patch(model)                          # model.generate() now uses our expert kernels
out = moehotspot.generate(model, input_ids)      # faster: greedy decoding from a CUDA graph
moehotspot.unpatch(model)
```

`patch` selects our kernels through Transformers' own experts registry. It refuses models it cannot run exactly
(other activations, weight types or layouts), and calls outside the tuned range go to stock. A full example is in
[examples/quickstart.py](examples/quickstart.py).

## Results (NVIDIA H200, Mixtral-8x7B-Instruct, BF16)

Prompt 128 tokens, 64 new tokens, greedy, median of 5 processes. All final numbers are in
[results/NUMBERS.md](results/NUMBERS.md).

| batch | stock, static cache ms/token | stock + CUDA graph | MoEHotspot | speedup vs stock | vs stock + graph | energy/token vs stock |
|---|---|---|---|---|---|---|
| 1 | 32.93 | 14.61 | 9.73 | 3.38x | 1.50x | 0.53x |
| 2 | 32.97 | 21.81 | 13.69 | 2.41x | 1.59x | 0.63x |
| 4 | 32.71 | 28.07 | 18.10 | 1.81x | 1.55x | 0.66x |
| 8 | 38.43 | 35.88 | 22.92 | 1.68x | 1.57x | 0.68x |
| 16 | 42.63 | 39.97 | 26.31 | 1.62x | 1.52x | 0.70x |
| 32 | 46.20 | 43.31 | 30.64 | 1.51x | 1.41x | 0.74x |
| 64 | 50.60 | 47.60 | 35.60 | 1.42x | 1.34x | 0.84x |
| 96 | 55.50 | 52.86 | 40.47 | 1.37x | 1.31x | 0.87x |
| 128 | 59.90 | 57.08 | 45.85 | 1.31x | 1.24x | 0.88x |

**What "stock" means here.** It is our own greedy loop over unmodified Transformers modules with a *static* KV
cache, not `model.generate()`, which uses a dynamic cache. At batch 1, most of the 3.38x comes from the CUDA graph
(2.25x) and the rest from the kernels (1.50x). From older timings we estimate that `generate()` without its
`batched_mm` switch takes about 40 ms per token at batch 96 and 128, so it **may match or beat us there**. The
script that measures this (`mixtral_generate_benchmark.py`) is ready and has not been run.

- **Longer prompts:** 1.16-3.34x vs stock at 512-2048 tokens and 1.22-2.11x at 8192. All prompts here are padded
  with one repeated sentence, and at 512 and 1024 tokens every saved output only copies it. Speed on real text is
  not measured yet (`--real-text`).
- **Above 128 rows** stock's experts run, so batch 192 and 256 equal stock + CUDA graph.
- **Energy per token:** 0.53-0.94x of stock at prompts 128-2048 and batch 1-128.
- **Why it is faster:** our kernels read expert weights at 84-85% of peak memory bandwidth, stock at 42-52%.

### Against vLLM

- **The vLLM engine is faster end to end at every point:** we take 1.12-3.17x its time per token. At larger batches
  and longer contexts most of that gap is Transformers' KV-cache handling, not the expert layer.
- **Per expert layer** we compared with vLLM's *Triton* kernel, which takes 2-8% longer than ours at batch 1-32,
  2-5% less at 48-64 and 14-17% longer at 96. On an H200 vLLM picks a different kernel by default (FlashInfer
  CuteDSL), which we have not timed. Nor have we timed SonicMoE, which Transformers ships.

## What is bit-exact

| Claim | Evidence |
|---|---|
| Each expert call equals stock | 0 of 72,640 stress cases differ in any bit (all 32 layers, every row count, cancellation, subnormal, Inf and NaN inputs), and 256 of 256 replayed real calls |
| Whole-model decoding equals stock | Shown in eager decoding with one attention backend pinned: tokens, log-probabilities and router logits, 7 of 7 configurations |
| Generated tokens with default settings | Equal to stock at batch 1-4. Not at batch 8 and above, where stock does not repeat itself either, because PyTorch's default attention choice is not repeatable |

These are tests on one GPU type and one set of versions, not a proof. The kernel file has since moved and gained
support for more than two experts per token; the stress test has to be repeated on it (`jobs/queue7/`).

## How it works

| rows per expert call | path |
|---|---|
| 1-2 | one program per route, gate+up+SwiGLU and down+combine in two kernels |
| 3-128 | stable route sort, then one program per expert and tile, so each expert's weights are read once |
| above 128 | stock Transformers |

Exactness comes from keeping stock's rounding points: BF16 after each projection and after SiLU, and an FP32
combine. With two experts per token the order of the two additions cannot matter. With more, the kernel stores
each expert's output and stock's own operations do the sum.

**KV cache.** Transformers copies the KV cache 4x at every static-cache step. [kv_cache.py](moehotspot/kv_cache.py)
has two ways to avoid it. Neither has been run on a GPU yet.

## Limits

- Tuned on one model and one GPU. Top-8 models such as Qwen3-MoE are supported in the code and tested only on tiny
  models on a CPU; they have no measurements and no tuning.
- Prefill is not accelerated. `moehotspot.generate` is greedy and needs prompts of equal length.
- Calls the kernels do not take run stock's experts: more than 128 rows or 256 routes (top-8: more than 32 rows),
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
| `moe_layer_capture_bench.py`, `moe_layer_vllm_bench.py`, `mixtral_vllm_e2e.py` | comparisons with vLLM, per layer and end to end |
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
