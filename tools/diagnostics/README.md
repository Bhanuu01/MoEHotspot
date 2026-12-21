# Early diagnostics

Scripts from the first weeks of the project (log sections up to about 90), used to find and fix the
exactness problems and to profile prefill. They are not part of the final pipeline but document the method.
They import the kernels from the repository root, so run them from there with the root on the path:

```bash
PYTHONPATH=. python tools/diagnostics/mixtral_stage_parity_check.py --help
```

| script | purpose |
|---|---|
| `mixtral_stage_parity_check.py` | stage-by-stage numerical comparison of one real Mixtral MoE layer |
| `mixtral_one_block_forward_check.py` | full-model forward with one or all MoE layers patched |
| `mixtral_real_layer_triton_check.py` | real-layer Triton vs stock check |
| `moe_mixtral_layer_correctness.py`, `moe_correctness_smoke.py` | focused layer correctness tests |
| `mixtral_prefill_expert_profile.py` | prefill replay profiler (packing modes, GEMM tiles) |
| `plot_step_profile.py` | the decode-step profile figure of section 103 (was in the root) |
| `roofline_estimate.py`, `plot_cuda_graph_results.py` | roofline estimate and plots for the section 85-90 runs (`results/archive/`) |
