21 files

### prompt 128, batch 1
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 33.284 (32.784-33.745) | - | 2.140 (2.108-2.169) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 14.613 (14.612-14.620) | -56.1% | 0.964 (0.964-0.965) | 2.28x | 3/3 |
| + Triton grouped experts (prefill too) | 3 | 18.197 (18.197-18.207) | +24.5% | 1.195 (1.194-1.196) | 1.83x | 3/3 |
| + stock prefill (hybrid) | 3 | 18.204 (18.199-18.205) | +0.0% | 1.190 (1.190-1.191) | 1.83x | 3/3 |
| + small-batch kernels | 3 | 10.421 (10.413-10.421) | -42.8% | 0.700 (0.700-0.700) | 3.19x | 3/3 |
| + fused SwiGLU/combine (untuned) | 3 | 10.419 (10.417-10.420) | -0.0% | 0.700 (0.699-0.700) | 3.19x | 3/3 |
| + launch tuning (section 99 configuration) | 3 | 10.419 (10.417-10.422) | -0.0% | 0.700 (0.700-0.700) | 3.19x | n/a (separate process) |
| + fused kernel for 33-128 rows (A, s104) | 3 | 10.420 (10.415-10.422) | +0.0% | 0.700 (0.700-0.700) | 3.19x | n/a (separate process) |
| + fused 1-2 row path (B, s105) = final | 3 | 9.730 (9.716-9.737) | -6.6% | 0.657 (0.655-0.657) | 3.42x | n/a (separate process) |

### prompt 128, batch 4
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 32.756 (32.374-33.117) | - | 2.121 (2.098-2.144) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 28.070 (28.066-28.077) | -14.3% | 1.827 (1.827-1.828) | 1.17x | 3/3 |
| + Triton grouped experts (prefill too) | 3 | 23.544 (23.535-23.545) | -16.1% | 1.557 (1.557-1.558) | 1.39x | 3/3 |
| + stock prefill (hybrid) | 3 | 23.522 (23.511-23.525) | -0.1% | 1.540 (1.539-1.540) | 1.39x | 3/3 |
| + small-batch kernels | 3 | 19.338 (19.338-19.340) | -17.8% | 1.277 (1.276-1.277) | 1.69x | 3/3 |
| + fused SwiGLU/combine (untuned) | 3 | 18.845 (18.839-18.847) | -2.5% | 1.246 (1.246-1.246) | 1.74x | 3/3 |
| + launch tuning (section 99 configuration) | 3 | 18.093 (18.092-18.098) | -4.0% | 1.198 (1.198-1.198) | 1.81x | n/a (separate process) |
| + fused kernel for 33-128 rows (A, s104) | 3 | 18.100 (18.092-18.101) | +0.0% | 1.199 (1.198-1.199) | 1.81x | n/a (separate process) |
| + fused 1-2 row path (B, s105) = final | 3 | 18.096 (18.095-18.100) | -0.0% | 1.199 (1.198-1.199) | 1.81x | n/a (separate process) |

### prompt 128, batch 16
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 42.504 (42.494-42.504) | - | 2.797 (2.797-2.798) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 39.979 (39.954-39.995) | -5.9% | 2.639 (2.637-2.640) | 1.06x | 0/3 |
| + Triton grouped experts (prefill too) | 3 | 30.619 (30.612-30.630) | -23.4% | 2.163 (2.163-2.165) | 1.39x | 0/3 |
| + stock prefill (hybrid) | 3 | 30.604 (30.584-30.606) | -0.1% | 2.049 (2.048-2.050) | 1.39x | 0/3 |
| + small-batch kernels | 3 | 27.597 (27.594-27.616) | -9.8% | 1.859 (1.858-1.860) | 1.54x | 0/3 |
| + fused SwiGLU/combine (untuned) | 3 | 26.745 (26.743-26.759) | -3.1% | 1.805 (1.805-1.806) | 1.59x | 0/3 |
| + launch tuning (section 99 configuration) | 3 | 26.313 (26.303-26.318) | -1.6% | 1.779 (1.777-1.780) | 1.62x | n/a (separate process) |
| + fused kernel for 33-128 rows (A, s104) | 3 | 26.306 (26.291-26.323) | -0.0% | 1.778 (1.777-1.779) | 1.62x | n/a (separate process) |
| + fused 1-2 row path (B, s105) = final | 3 | 26.295 (26.295-26.297) | -0.0% | 1.778 (1.777-1.778) | 1.62x | n/a (separate process) |

### prompt 128, batch 64
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 50.466 (50.217-50.496) | - | 3.599 (3.586-3.599) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 47.537 (47.527-47.569) | -5.8% | 3.415 (3.413-3.416) | 1.06x | 0/3 |
| + Triton grouped experts (prefill too) | 3 | 39.465 (39.461-39.469) | -17.0% | 3.430 (3.428-3.432) | 1.28x | 3/3 |
| + stock prefill (hybrid) | 3 | 39.434 (39.407-39.452) | -0.1% | 2.907 (2.907-2.908) | 1.28x | 0/3 |
| + small-batch kernels | 3 | 39.441 (39.418-39.457) | +0.0% | 2.908 (2.906-2.909) | 1.28x | 0/3 |
| + fused SwiGLU/combine (untuned) | 3 | 39.447 (39.419-39.452) | +0.0% | 2.908 (2.904-2.909) | 1.28x | 0/3 |
| + launch tuning (section 99 configuration) | 3 | 39.444 (39.437-39.464) | -0.0% | 2.907 (2.906-2.908) | 1.28x | n/a (separate process) |
| + fused kernel for 33-128 rows (A, s104) | 3 | 35.566 (35.552-35.580) | -9.8% | 2.670 (2.668-2.672) | 1.42x | n/a (separate process) |
| + fused 1-2 row path (B, s105) = final | 3 | 35.569 (35.543-35.579) | +0.0% | 2.667 (2.666-2.668) | 1.42x | n/a (separate process) |

### prompt 128, batch 128
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 60.116 (59.854-60.252) | - | 4.642 (4.623-4.644) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 57.132 (57.112-57.196) | -5.0% | 4.458 (4.455-4.459) | 1.05x | 0/3 |
| + Triton grouped experts (prefill too) | 3 | 52.342 (52.340-52.404) | -8.4% | 5.180 (5.179-5.181) | 1.15x | 3/3 |
| + stock prefill (hybrid) | 3 | 52.411 (52.349-52.478) | +0.1% | 4.162 (4.158-4.167) | 1.15x | 0/3 |
| + small-batch kernels | 3 | 52.394 (52.362-52.425) | -0.0% | 4.162 (4.160-4.163) | 1.15x | 0/3 |
| + fused SwiGLU/combine (untuned) | 3 | 52.393 (52.368-52.398) | -0.0% | 4.163 (4.161-4.164) | 1.15x | 0/3 |
| + launch tuning (section 99 configuration) | 3 | 52.343 (52.329-52.391) | -0.1% | 4.161 (4.159-4.164) | 1.15x | n/a (separate process) |
| + fused kernel for 33-128 rows (A, s104) | 3 | 48.500 (48.493-48.548) | -7.3% | 3.913 (3.912-3.913) | 1.24x | n/a (separate process) |
| + fused 1-2 row path (B, s105) = final | 3 | 48.520 (48.495-48.521) | +0.0% | 3.914 (3.913-3.915) | 1.24x | n/a (separate process) |

### prompt 512, batch 8
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 36.376 (36.338-36.699) | - | 2.512 (2.509-2.532) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 33.626 (33.608-33.649) | -7.6% | 2.337 (2.336-2.339) | 1.08x | 3/3 |
| + Triton grouped experts (prefill too) | 3 | 27.609 (27.608-27.613) | -17.9% | 2.205 (2.204-2.205) | 1.32x | 3/3 |
| + stock prefill (hybrid) | 3 | 27.584 (27.582-27.595) | -0.1% | 1.958 (1.957-1.958) | 1.32x | 3/3 |
| + small-batch kernels | 3 | 23.798 (23.784-23.815) | -13.7% | 1.719 (1.719-1.721) | 1.53x | 3/3 |
| + fused SwiGLU/combine (untuned) | 3 | 23.141 (23.119-23.148) | -2.8% | 1.678 (1.676-1.679) | 1.57x | 3/3 |
| + launch tuning (section 99 configuration) | 3 | 22.522 (22.511-22.524) | -2.7% | 1.639 (1.637-1.639) | 1.62x | n/a (separate process) |
| + fused kernel for 33-128 rows (A, s104) | 3 | 22.519 (22.517-22.524) | -0.0% | 1.638 (1.638-1.639) | 1.62x | n/a (separate process) |
| + fused 1-2 row path (B, s105) = final | 3 | 22.516 (22.511-22.528) | -0.0% | 1.639 (1.638-1.639) | 1.62x | n/a (separate process) |
Saved results/plots/refresh_ablation_h200.png
