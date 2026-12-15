# MoEHotspot

Faster, bit-exact Mixture-of-Experts decoding for Mixtral-8x7B in Hugging Face Transformers.

MoEHotspot replaces the expert (MoE) layer of stock Transformers with Triton kernels chosen by the
number of token rows in each call, and runs decode inside a CUDA graph. Every output is bit-identical
to stock Transformers (BF16): this is checked by a bitwise kernel test and by replaying 256 real expert
calls through our kernels with locked routes, at every batch size reported.

## Headline results (NVIDIA H200, Mixtral-8x7B-Instruct BF16)

End to end, prompt 128 tokens, 64 new tokens, greedy; median of 5 processes (log section 107; batch 96/128 re-measured with the counting route sort default, section 121).
Energy: 256 new tokens, 3 processes (sections 108, 114, 118). Every final number is in [results/NUMBERS.md](results/NUMBERS.md).

| batch | stock Transformers ms/token | stock + CUDA graph | MoEHotspot | speedup vs stock | vs stock + graph | energy/token vs stock |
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

- Longer prompts (512-2048 tokens, batch 1-128): 1.16-3.34x vs stock, 1.13-1.56x vs stock + CUDA graph. Long context: prompt 8192 1.22-2.11x vs stock, prompt 32768 1.24x (sections 107, 113, 121).
- Batch 192/256: above the 128-row hand-over ours runs stock's MoE, so it equals stock + CUDA graph (1.00x).
- Time to first token is within 2.1% of stock everywhere (prefill above 64 rows uses stock kernels).
- Energy per generated token, measured at all 37 points that fit in memory (sections 108, 114, 118, 121): 0.53-0.94x of stock at prompts 128-2048 × batch 1-128 (30 points), 0.67-0.89x at prompts 8192-32768 (5 points), and 1.00x at batch 192/256, where ours hands over to stock.
- Per MoE layer, our kernels read expert weights at 75-81% of HBM peak at batch 1-16 (stock 44-46%; section 103).
- Against vLLM's fused MoE kernel on the same real layer calls: vLLM takes 2-8% longer at batch 1-32 (section 110) and 14-17% longer at batch 96 with the counting sort (section 116); at batch 128 it ranges from 2% faster to 7% slower, and at 48-64 it is 2-5% faster. vLLM is not bit-exact.
- Exactness stress test (section 119): 0 of 72,640 cases differ from stock in any bit: every row count, all 32 layers, cancellation/subnormal/Inf/NaN inputs, both stock paths. Also 0 of 8,256 with Triton FP fusion off.
- Batch invariance (section 120): a row's MoE output never changed with batch size (1-128) or position, in 2,880 placements. vLLM's MoE kernel is batch-invariant too, but equals stock in neither its default nor its batch-invariant mode (1 of 384 rows bit-identical); the batch-invariant mode takes 1.24-1.87x our time per call (section 122).
- The vLLM engine end to end (section 117) is faster than ours: ours takes 1.12-3.17x vLLM's time per token. It is a whole re-engineered serving engine and not bit-exact; ours is an exact drop-in MoE layer for Transformers.
- Route sort: an O(experts × routes) counting sort is the default above 64 rows (sections 116, 121). Exact (same stable order, all gates pass), and 3.3-5.6% faster per output token at batch 96/128.
- Memory-bound (section 123): per MoE call our kernels read expert weights at 84-85% of HBM peak (stock 42-52%, vLLM 79-87%) and use 0.16-0.17 J per GB (stock 0.25-0.27).
- Lossless compression headroom (section 124, CPU analysis; prior work DFloat11, ZipNN, ZipServ in [docs/references.md](docs/references.md)): only the exponent is compressible (2.56 of 8 bits); expert weights need about 10.6 bits/weight losslessly, and a fixed 12-bit format leaves 0.007% escapes. Upper bound if decoding were free: 1.17-1.24x faster at batch 1. A kernel for it is future work.
- RL sampler vs trainer (section 127, 128 GSM8K prompts, one H200): stock token-by-token decode is not bitwise repeatable under PyTorch's default attention-backend choice; pinning one SDPA backend fixes it at no cost (memory-efficient attention is even 10% faster). With it pinned, our sampler is bitwise identical to stock end to end (tokens, log-probs, router logits) and has zero log-prob mismatch against a decode-mode trainer, where vLLM (default or batch-invariant) differs by 2.8e-2 per token on average. Against a one-pass trainer every sampler differs (prefill vs decode numerics), and 1.8% of routing decisions change, rising with depth.
- Limit: batch × prompt >= 131k tokens runs out of memory in stock's one-shot prefill for every implementation (section 113).

![speedup](results/plots/refresh_speed_all_h200.png)

## How it works

`moe_fixed_triton_baseline.py`, `fixed_grouped_moe(..., execution="adaptive-all-fused")`:

| rows per MoE call | path |
|---|---|
| 1-2 | `small-tc-fused`: one program per route, gate+up+SwiGLU and down+combine in two kernels |
| 3-128 | `grouped-small-fused`: route sort (all-pairs up to 64 rows, counting sort above; same stable order), expert-grouped gate+up+SwiGLU, down + FP32 combine; tall calls (33-128) use a tile-parallel grid with tuned 64-row tiles |
| above 128 (decode) or above 64 (prefill) | stock Transformers experts (hybrid dispatch) |

Exactness comes from keeping the stock arithmetic: the same BF16 rounding points, the same SiLU
rounding, and an FP32 top-2 combine whose two additions onto zero are order independent.

## Repository map

| file | role |
|---|---|
| `moe_fixed_triton_baseline.py` | all kernels, tuned launch settings, dispatch |
| `mixtral_cuda_graph_decode_benchmark.py` | end-to-end benchmark (TTFT, TPOT, energy), hybrid dispatch, CUDA-graph decode |
| `mixtral_triton_generation_benchmark.py` | exactness gate: route-locked replay of real expert calls |
| `moe_fused_check.py` | bitwise kernel check against the unfused reference |
| `moe_layer_capture_bench.py`, `moe_layer_vllm_bench.py` | per-layer time and energy: stock, ours, vLLM on the same captured calls |
| `mixtral_vllm_e2e.py` | vLLM engine end to end on the same prompts (reference) |
| `mixtral_decode_quality_check.py`, `mixtral_serving_sim.py` | teacher-forced quality; serving simulation |
| `moe_step_profile.py`, `moe_cost_model.py`, `moe_path_timing.py` | step profile, per-path cost model, path timing |
| `moe_*_tune.py`, `pick_launch_configs.py` | launch-config tuners (bitwise-checked candidates only) |
| `analyze_e2e.py`, `plot_step_profile.py` | tables and figures from the result CSVs |
| `moe_exact_stress.py`, `moe_batch_invariance.py`, `moe_batch_invariance_vllm.py` | exactness stress test (section 119), batch-invariance test (section 120) and its vLLM run (section 122) |
| `moe_rl_mismatch.py`, `moe_rl_study.py`, `moe_rl_sampler_vllm.py` | RL sampler vs trainer mismatch: pilot (sections 125, 126) and research-scale study (section 127) |
| `moe_route_sort_check.py`, `moe_planA_diag.py` | route-sort check (section 116); per-layer kernel diagnosis vs vLLM (section 115) |
| `tools/` | table and figure scripts: `make_numbers.py` (results/NUMBERS.md), `energy_complete.py`, `vllm_compare.py`, `routesort_report.py`, `stress_report.py`, `counting_report.py`, `vllm_batchinv_report.py`, `roofline.py` (section 123), `weight_entropy.py` + `weight_entropy_report.py` (section 124), `rl_report.py` (sections 125-126), `make_gsm8k_prompts.py` + `rl_study_report.py` (section 127) |
| `docs/references.md`, `docs/references.bib` | references for the report, with how each was checked |
| `MoEHotspot_Torch_Setup.md` | full experiment log: every command, result and caveat (sections 1-127; final numbers in 107-122, analyses and experiments in 123-127) |
| `results/` | raw results per GPU job, indexed in `results/README.md` (superseded runs in `results/archive/`) |
| `jobs/` | Slurm scripts, one per experiment |
| `tools/diagnostics/` | early correctness and profiling diagnostics |

## Reproducing

Needs a CUDA GPU with about 100 GB of memory for the BF16 model, a local Mixtral-8x7B checkpoint,
and PyTorch, Transformers and Triton (versions used: torch 2.15, Transformers 5.22.2, Triton 3.9;
vLLM 0.35 in a separate environment for the vLLM comparisons). Model weights and environments are not
stored here. Cluster paths and allocation commands are in the log.

```bash
# bitwise kernel check (synthetic Mixtral shapes)
python moe_fused_check.py --tokens 1,2,4,8,16,32,64,128
# exactness on the real model: all 256 expert calls must match stock
python mixtral_triton_generation_benchmark.py --execution adaptive-all-fused --adaptive-threshold 128 \
  --batch-sizes 1,4,16 --prompt-length 128 --new-tokens 8 --time-on-route-variation
# end to end: stock vs stock + CUDA graph vs MoEHotspot
python mixtral_cuda_graph_decode_benchmark.py \
  --implementations stock-default,stock-grouped_mm+graph,hybrid@adaptive-all-fused/128+graph \
  --batch-sizes 1,4,16 --prompt-length 128 --new-tokens 64 --repeats 3
```

All tuned launch settings are code defaults: the short-call fused configs from section 94, the tall-call
settings from section 104 and the 1-2 row configs from section 105. Nothing needs to be set by hand.
Each can still be overridden with its `MOE_FUSED_*` environment variable (see `moe_fixed_triton_baseline.py`).
