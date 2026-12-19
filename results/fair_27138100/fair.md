# Tuned SonicMoE and tuned vLLM kernels against ours

Reads <model>_transformers_r<n>.json and <model>_vllm_r<n>.json (moe_layer_fair_bench.py), and
<model>_generate_r<n>.csv and <model>_loop_r<n>.csv (the two decode benchmarks); writes fair.md there.
A ratio is the other kernel's time over ours from the same numbered process, so above 1 ours is
faster. Per layer it is the median over the processes; the table gives the range over the layers.

## Mixtral-8x7B: one expert layer, real decode calls

| batch | ours, us | stock, us (ratio) | SonicMoE, tuned, us (ratio) | vLLM Triton, us (ratio) | vLLM CuteDSL, tuned, us (ratio) | vLLM CuteDSL, untuned, us (ratio) |
|---|---|---|---|---|---|---|
| 1 | 174.2 | 344.8 (1.97-1.99, ours faster) | 409.4 (2.32-2.38, ours faster) | 184.2 (1.05-1.07, ours faster) | 178.4 (1.02-1.03, ours faster) | 213.3 (1.22-1.23, ours faster) |
| 2 | 304.1 | 580.8 (1.89-1.95, ours faster) | 676.1 (2.20-2.26, ours faster) | 320.4 (1.04-1.07, ours faster) | 318.4 (1.04-1.06, ours faster) | 398.3 (1.30-1.32, ours faster) |
| 4 | 485.6 | 900.1 (1.84-1.87, ours faster) | 878.8 (1.72-1.97, ours faster) | 507.2 (1.02-1.07, ours faster) | 519.8 (1.05-1.09, ours faster) | 662.4 (1.32-1.38, ours faster) |
| 8 | 614.5 | 1101.1 (1.79-1.79, ours faster) | 1083.2 (1.66-1.82, ours faster) | 629.5 (1.02-1.03, ours faster) | 646.6 (1.05-1.05, ours faster) | 835.6 (1.33-1.38, ours faster) |
| 16 | 617.3 | 1084.8 (1.74-1.78, ours faster) | 1110.1 (1.69-1.89, ours faster) | 632.9 (1.02-1.03, ours faster) | 649.9 (1.05-1.06, ours faster) | 846.4 (1.34-1.39, ours faster) |
| 32 | 648.0 | 1094.3 (1.64-1.75, ours faster) | 1154.6 (1.68-1.85, ours faster) | 688.0 (1.06-1.06, ours faster) | 676.9 (1.04-1.05, ours faster) | 885.2 (1.34-1.38, ours faster) |
| 48 | 692.4 | 1056.6 (1.52-1.54, ours faster) | 1185.9 (1.69-1.73, ours faster) | 668.1 (0.96-0.97, ours slower) | 678.5 (0.98-0.98, ours slower) | 893.7 (1.26-1.31, ours faster) |
| 64 | 697.5 | 1067.4 (1.48-1.57, ours faster) | 1203.3 (1.67-1.78, ours faster) | 672.7 (0.96-0.96, ours slower) | 679.2 (0.97-0.98, ours slower) | 905.0 (1.29-1.30, ours faster) |
| 96 | 700.8 | 1088.3 (1.52-1.60, ours faster) | 1178.2 (1.66-1.70, ours faster) | 775.0 (1.10-1.11, ours faster) | 682.1 (0.97-0.97, ours slower) | 919.4 (1.31-1.32, ours faster) |
| 128 | 706.4 | 1068.7 (1.49-1.54, ours faster) | 1171.7 (1.64-1.67, ours faster) | 703.4 (0.99-1.00, mixed) | 685.6 (0.97-0.97, ours slower) | 913.7 (1.27-1.31, ours faster) |

SonicMoE: 20 tunings, 0 of 310 candidates failed; its slowest candidate takes 2.85x the chosen one (median).
vllm-cutedsl-engine: 390 lookups found a tuned setting, 0 did not.
vllm-cutedsl-tuned: 390 lookups found a tuned setting, 0 did not.

## Mixtral-8x7B: `model.generate()`

Median of 2 processes, ms per output token after the first:

| batch | generate+grouped | generate+sonicmoe | generate+moehotspot | moehotspot+fkv |
|---|---|---|---|---|
| 1 | 36.09 | 55.64 | 28.01 | 10.88 |
| 4 | 37.13 | 56.57 | 30.68 | 19.08 |
| 16 | 41.80 | 56.19 | 30.03 | 25.65 |
| 32 | 43.18 | 56.66 | 30.92 | 27.37 |
| 64 | 43.90 | 56.39 | 31.19 | 28.44 |
| 128 | 45.26 | 57.22 | 32.49 | 30.61 |

## Mixtral-8x7B: our static-cache loop, CUDA graph

Median of 3 processes, ms per output token after the first:

| batch | stock-grouped_mm+graph | stock-sonicmoe+graph | moehotspot+graph | stock-grouped_mm+fkv+graph | stock-sonicmoe+fkv+graph | moehotspot+fkv+graph |
|---|---|---|---|---|---|---|
| 1 | 14.61 | 15.97 | 9.72 | 14.65 | 15.96 | 9.71 |
| 4 | 28.82 | 28.43 | 18.51 | 28.44 | 28.45 | 18.08 |
| 16 | 40.85 | 41.29 | 26.82 | 38.87 | 39.29 | 24.84 |
| 32 | 43.95 | 45.85 | 30.78 | 39.80 | 41.77 | 26.60 |
| 64 | 48.16 | 51.97 | 35.96 | 39.90 | 43.63 | 27.83 |
| 128 | 57.58 | 61.93 | 45.62 | 41.25 | 45.79 | 29.85 |

## Qwen3-30B-A3B: one expert layer, real decode calls

| batch | ours, us | stock, us (ratio) | SonicMoE, tuned, us (ratio) | vLLM Triton, us (ratio) | vLLM CuteDSL, tuned, us (ratio) | vLLM CuteDSL, untuned, us (ratio) |
|---|---|---|---|---|---|---|
| 1 | 38.6 | 83.6 (2.17-2.17, ours faster) | 100.8 (2.59-2.62, ours faster) | 30.2 (0.78-0.79, ours slower) | 30.3 (0.78-0.79, ours slower) | 38.3 (0.99-1.00, mixed) |
| 2 | 53.3 | 112.8 (2.10-2.13, ours faster) | 141.5 (2.61-2.73, ours faster) | 47.0 (0.88-0.89, ours slower) | 49.2 (0.91-0.93, ours slower) | 56.7 (1.05-1.08, ours faster) |
| 4 | 83.9 | 163.2 (1.92-1.98, ours faster) | 212.1 (2.48-2.56, ours faster) | 78.7 (0.93-0.94, ours slower) | 81.4 (0.97-0.97, ours slower) | 101.1 (1.20-1.22, ours faster) |
| 8 | 125.7 | 226.9 (1.78-1.82, ours faster) | 299.5 (2.37-2.40, ours faster) | 125.5 (0.99-1.01, mixed) | 129.7 (0.99-1.05, mixed) | 156.3 (1.23-1.25, ours faster) |
| 16 | 180.5 | 301.3 (1.66-1.68, ours faster) | 374.0 (2.04-2.12, ours faster) | 176.6 (0.97-0.98, ours slower) | 176.5 (0.96-0.99, ours slower) | 212.3 (1.17-1.19, ours faster) |
| 32 | 257.8 | 361.3 (1.39-1.42, ours faster) | 433.5 (1.64-1.71, ours faster) | 200.7 (0.77-0.80, ours slower) | 204.6 (0.78-0.81, ours slower) | 247.4 (0.94-0.99, ours slower) |
| 64 | 402.1 | 400.9 (1.00-1.00, mixed) | 479.3 (1.14-1.22, ours faster) | 253.8 (0.62-0.64, ours slower) | 240.1 (0.59-0.60, ours slower) | 287.9 (0.71-0.73, ours slower) |
| 128 | 428.9 | 428.7 (1.00-1.00, mixed) | 517.4 (1.18-1.22, ours faster) | 258.7 (0.60-0.60, ours slower) | 255.8 (0.58-0.60, ours slower) | 312.7 (0.71-0.74, ours slower) |

SonicMoE: 36 tunings, 0 of 558 candidates failed; its slowest candidate takes 3.08x the chosen one (median).
vllm-cutedsl-engine: 312 lookups found a tuned setting, 0 did not.
vllm-cutedsl-tuned: 312 lookups found a tuned setting, 0 did not.

## Qwen3-30B-A3B: `model.generate()`

One process, ms per output token after the first:

| batch | generate+grouped | generate+sonicmoe | generate+moehotspot | moehotspot+fkv |
|---|---|---|---|---|
| 1 | 58.33 | 90.17 | 51.30 | 10.80 |
| 4 | 61.42 | 89.79 | 52.26 | 12.87 |
| 16 | 60.47 | 90.52 | 51.33 | 17.15 |
| 32 | 60.51 | 90.96 | 51.83 | 21.58 |
| 64 | 61.23 | 91.64 | 61.64 | 28.41 |
| 128 | 61.03 | 91.22 | 61.03 | 31.02 |

## Qwen3-30B-A3B: our static-cache loop, CUDA graph

Median of 3 processes, ms per output token after the first:

| batch | stock-grouped_mm+graph | stock-sonicmoe+graph | moehotspot+graph | stock-grouped_mm+fkv+graph | stock-sonicmoe+fkv+graph | moehotspot+fkv+graph |
|---|---|---|---|---|---|---|
| 1 | 10.63 | 11.13 | 8.44 | 10.75 | 11.16 | 8.42 |
| 4 | 14.57 | 16.04 | 11.20 | 14.10 | 15.57 | 10.59 |
| 16 | 22.75 | 25.08 | 17.99 | 19.78 | 22.04 | 14.98 |
| 32 | 29.95 | 31.77 | 25.89 | 23.56 | 25.41 | 19.52 |
| 64 | 38.76 | 41.09 | 38.74 | 26.13 | 28.81 | 26.14 |
| 128 | 53.65 | 57.66 | 53.68 | 28.81 | 32.75 | 28.81 |
