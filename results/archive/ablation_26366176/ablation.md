12 files

### prompt 128, batch 1
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 34.158 (33.685-34.295) | - | 2.195 (2.171-2.205) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 14.636 (14.633-14.639) | -57.2% | 0.965 (0.965-0.966) | 2.33x | 3/3 |
| + Triton grouped experts (prefill too) | 3 | 18.170 (18.144-18.175) | +24.1% | 1.193 (1.191-1.194) | 1.88x | 3/3 |
| + stock prefill (hybrid) | 3 | 18.145 (18.141-18.148) | -0.1% | 1.186 (1.186-1.187) | 1.88x | 3/3 |
| + small-batch kernels | 3 | 10.426 (10.424-10.427) | -42.5% | 0.700 (0.700-0.700) | 3.28x | 3/3 |
| + fused SwiGLU/combine (untuned) | 3 | 10.425 (10.423-10.425) | -0.0% | 0.700 (0.700-0.700) | 3.28x | 3/3 |
| + launch tuning (final) | 3 | 10.427 (10.422-10.428) | +0.0% | 0.700 (0.700-0.700) | 3.28x | n/a (separate process) |

### prompt 128, batch 4
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 33.813 (33.667-33.829) | - | 2.188 (2.179-2.189) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 28.077 (28.072-28.080) | -17.0% | 1.827 (1.827-1.827) | 1.20x | 3/3 |
| + Triton grouped experts (prefill too) | 3 | 23.525 (23.516-23.527) | -16.2% | 1.556 (1.556-1.556) | 1.44x | 3/3 |
| + stock prefill (hybrid) | 3 | 23.502 (23.494-23.503) | -0.1% | 1.539 (1.538-1.539) | 1.44x | 3/3 |
| + small-batch kernels | 3 | 19.340 (19.335-19.341) | -17.7% | 1.276 (1.276-1.277) | 1.75x | 3/3 |
| + fused SwiGLU/combine (untuned) | 3 | 18.843 (18.830-18.848) | -2.6% | 1.245 (1.245-1.245) | 1.79x | 3/3 |
| + launch tuning (final) | 3 | 18.099 (18.098-18.103) | -3.9% | 1.199 (1.198-1.199) | 1.87x | n/a (separate process) |

### prompt 128, batch 16
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 42.554 (42.176-42.555) | - | 2.802 (2.777-2.802) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 39.972 (39.963-39.981) | -6.1% | 2.639 (2.638-2.639) | 1.06x | 0/3 |
| + Triton grouped experts (prefill too) | 3 | 30.591 (30.555-30.606) | -23.5% | 2.163 (2.163-2.163) | 1.39x | 0/3 |
| + stock prefill (hybrid) | 3 | 30.585 (30.559-30.590) | -0.0% | 2.047 (2.047-2.047) | 1.39x | 0/3 |
| + small-batch kernels | 3 | 27.586 (27.566-27.595) | -9.8% | 1.859 (1.857-1.860) | 1.54x | 0/3 |
| + fused SwiGLU/combine (untuned) | 3 | 26.749 (26.733-26.753) | -3.0% | 1.805 (1.805-1.807) | 1.59x | 0/3 |
| + launch tuning (final) | 3 | 26.288 (26.283-26.304) | -1.7% | 1.777 (1.776-1.778) | 1.62x | n/a (separate process) |

### prompt 512, batch 8
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 36.653 (36.385-36.657) | - | 2.532 (2.511-2.534) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 33.645 (33.638-33.653) | -8.2% | 2.340 (2.340-2.341) | 1.09x | 3/3 |
| + Triton grouped experts (prefill too) | 3 | 27.582 (27.579-27.617) | -18.0% | 2.211 (2.205-2.211) | 1.33x | 3/3 |
| + stock prefill (hybrid) | 3 | 27.554 (27.551-27.561) | -0.1% | 1.958 (1.957-1.959) | 1.33x | 3/3 |
| + small-batch kernels | 3 | 23.807 (23.802-23.817) | -13.6% | 1.721 (1.720-1.722) | 1.54x | 3/3 |
| + fused SwiGLU/combine (untuned) | 3 | 23.153 (23.122-23.158) | -2.7% | 1.680 (1.678-1.680) | 1.58x | 3/3 |
| + launch tuning (final) | 3 | 22.511 (22.511-22.521) | -2.8% | 1.639 (1.639-1.640) | 1.63x | n/a (separate process) |
Saved results/archive/plots/ablation_h200.png
