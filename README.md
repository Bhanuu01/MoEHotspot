# MoEHotspot

MoEHotspot studies adaptive GPU execution for the expert layers in Mixtral 8x7B. The project compares grouped GEMM for larger routed-token workloads with small-workload Triton kernels, while checking outputs and routing against the standard Transformers implementation.

## Project files

- `moe_fixed_triton_baseline.py` — Triton expert execution paths and route-combine implementations.
- `mixtral_triton_generation_benchmark.py` — stock-versus-Triton generation benchmark, route and output tracing, and route-locked expert replay.
- `mixtral_cuda_graph_decode_benchmark.py` — static-cache greedy decoding with optional CUDA-graph decode, reporting TTFT and TPOT for stock Transformers experts implementations and the Triton path.
- `mixtral_prefill_expert_profile.py` — fixed-input prefill replay profiler for comparing stock and grouped Triton expert execution, packing modes, and GEMM tile configurations.
- `mixtral_one_block_forward_check.py` — full-model forward comparison with one or all MoE layers patched.
- `mixtral_stage_parity_check.py` — stage-by-stage numerical comparison for a real Mixtral layer.
- `mixtral_real_layer_triton_check.py`, `moe_mixtral_layer_correctness.py`, `moe_correctness_smoke.py` — focused layer and correctness diagnostics.
- `mixtral_batch_baseline.py` — baseline workloads and prompt preparation.
- `MoEHotspot_Torch_Setup.md` — detailed experiment history, commands, results, and limitations.

## Current status

See the progress log for the full evidence and caveats. The latest H200 diagnostic replayed 256 captured stock expert calls through the adaptive-TC Triton paths with identical inputs, routes, and gates; all 256 outputs matched exactly after the BF16 model boundary. End-to-end generation can still show stock-to-stock route variation, so generation route parity and performance are reported separately. No general speedup claim is established for long-prompt batch-1 inference.

## Running on NYU Torch HPC

The scripts expect a local Mixtral checkpoint and a CUDA environment with PyTorch, Transformers, Triton, and the associated dependencies installed. Use the paths and allocation commands documented in `MoEHotspot_Torch_Setup.md`; model weights and runtime environments are intentionally not stored in this repository.
