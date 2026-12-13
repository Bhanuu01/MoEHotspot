# MoEHotspot

Faster, bit-exact Mixture-of-Experts decoding for Mixtral-8x7B in Hugging Face Transformers.

MoEHotspot replaces the expert (MoE) layer of stock Transformers with Triton kernels chosen by the
number of token rows in each call, and runs decode inside a CUDA graph. Every output is bit-identical
to stock Transformers (BF16): this is checked by a bitwise kernel test and by replaying 256 real expert
calls through our kernels with locked routes, at every batch size reported.

## Headline results (NVIDIA H200, Mixtral-8x7B-Instruct BF16)

End to end, prompt 128 tokens, 64 new tokens, greedy; median of 3 processes (log section 106).
These numbers are being refreshed with all prompt lengths and 5 processes (section 107 onward).

| batch | stock Transformers ms/token | stock + CUDA graph | MoEHotspot | speedup vs stock | vs stock + graph |
|---|---|---|---|---|---|
| 1 | 34.00 | 14.62 | 9.64 | 3.53x | 1.52x |
| 4 | 33.57 | 28.11 | 17.87 | 1.88x | 1.57x |
| 16 | 42.61 | 40.07 | 26.00 | 1.64x | 1.54x |
| 64 | 50.67 | 47.83 | 35.11 | 1.44x | 1.36x |
| 128 | 60.56 | 57.59 | 48.44 | 1.25x | 1.19x |

- Time to first token is within 0.8% of stock (prefill above 64 rows uses stock kernels).
- Per MoE layer, our kernels read expert weights at 75-81% of HBM peak at batch 1-16 (stock 44-46%; section 103).
- Against vLLM's fused MoE kernel on the same real layer calls, ours is faster at batch 1-32 and 96, and vLLM is 0-3% faster at 48-64 and 3-11% at 128 (sections 99, 104, 105). vLLM is not bit-exact.
- Energy per generated token was 0.55-0.70x of stock in section 101 (refresh pending).

## How it works

`moe_fixed_triton_baseline.py`, `fixed_grouped_moe(..., execution="adaptive-all-fused")`:

| rows per MoE call | path |
|---|---|
| 1-2 | `small-tc-fused`: one program per route, gate+up+SwiGLU and down+combine in two kernels |
| 3-128 | `grouped-small-fused`: route sort, expert-grouped gate+up+SwiGLU, down + FP32 combine; tall calls (33-128) use a tile-parallel grid with tuned 64-row tiles |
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
| `MoEHotspot_Torch_Setup.md` | full experiment log: every command, result and caveat (sections 1-106+) |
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
