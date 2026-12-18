#### Qwen3-30B-A3B, real text, our static-cache loop

ms per output token after the first; processes per cell: 3.

| prompt | batch | stock | stock + graph | ours | ours, expanded KV | ours, folded KV | fastest stock / fastest ours |
|---|---|---|---|---|---|---|---|
| 128 | 1 | 60.31 | 10.60 | 8.44 | 8.09 | 8.43 | 1.31x |
| 128 | 2 | 61.40 | 12.29 | 9.53 | 9.09 | 9.31 | 1.35x |
| 128 | 4 | 61.88 | 14.55 | 11.20 | 10.43 | 10.60 | 1.39x |
| 128 | 8 | 60.77 | 17.87 | 13.71 | 12.24 | 12.32 | 1.46x |
| 128 | 16 | 61.14 | 22.74 | 17.92 | 15.28 | 14.92 | 1.52x |
| 128 | 32 | 61.36 | 29.95 | 25.84 | 20.49 | 19.45 | 1.54x |
| 128 | 64 | 62.10 | 38.68 | 38.68 | 28.21 | 26.15 | 1.48x |
| 128 | 128 | 61.81 | 53.59 | 53.58 | 32.97 | 28.79 | 1.86x |

Runs whose tokens equal stock's (default attention backend): stock 24/24, stock + graph 9/24, ours 10/24, ours, expanded KV 10/24, ours, folded KV 9/24.

#### Qwen3-30B-A3B, filler text, our static-cache loop

ms per output token after the first; processes per cell: 3.

| prompt | batch | stock | stock + graph | ours | ours, expanded KV | ours, folded KV | fastest stock / fastest ours |
|---|---|---|---|---|---|---|---|
| 128 | 1 | 60.26 | 10.62 | 8.47 | 8.11 | 8.46 | 1.31x |
| 128 | 2 | 61.18 | 12.12 | 9.46 | 9.03 | 9.24 | 1.34x |
| 128 | 4 | 61.48 | 13.95 | 10.87 | 10.11 | 10.27 | 1.38x |
| 128 | 8 | 60.10 | 16.01 | 12.60 | 11.13 | 11.21 | 1.44x |
| 128 | 16 | 60.71 | 18.89 | 15.60 | 12.94 | 12.57 | 1.50x |
| 128 | 32 | 59.34 | 26.20 | 23.59 | 18.27 | 16.95 | 1.55x |
| 128 | 64 | 61.40 | 34.93 | 35.03 | 24.63 | 22.48 | 1.55x |
| 128 | 128 | 61.06 | 49.68 | 49.65 | 29.00 | 24.80 | 2.00x |

Runs whose tokens equal stock's (default attention backend): stock 24/24, stock + graph 15/24, ours 15/24, ours, expanded KV 16/24, ours, folded KV 15/24.

#### Qwen3-30B-A3B, ordinary `generate()`, real text

ms per output token after the first; processes per cell: 3.

| prompt | batch | `generate()` as shipped | `generate()`, grouped_mm kept | `generate()`, SonicMoE (untuned) | `generate()` after `patch()` | `moehotspot.generate` | `moehotspot.generate`, folded KV | fastest stock / fastest ours |
|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 48.99 | 59.78 | 89.31 | 51.01 | 10.73 | 10.69 | 4.58x |
| 128 | 4 | 49.66 | 60.39 | 90.32 | 52.15 | 13.46 | 12.82 | 3.87x |
| 128 | 16 | 50.39 | 59.95 | 88.21 | 51.90 | 20.05 | 17.06 | 2.95x |
| 128 | 32 | 81.79 | 60.04 | 88.27 | 52.22 | 27.75 | 21.47 | 2.80x |
| 128 | 64 | 148.28 | 60.38 | 90.19 | 60.23 | 40.32 | 28.19 | 2.14x |
| 128 | 128 | 280.08 | 59.95 | 90.19 | 60.71 | 54.92 | 30.85 | 1.94x |

#### Qwen3-30B-A3B, ordinary `generate()`, filler text

ms per output token after the first; processes per cell: 3.

| prompt | batch | `generate()` as shipped | `generate()`, grouped_mm kept | `generate()`, SonicMoE (untuned) | `generate()` after `patch()` | `moehotspot.generate` | `moehotspot.generate`, folded KV | fastest stock / fastest ours |
|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 48.81 | 59.46 | 88.91 | 51.21 | 10.78 | 10.74 | 4.54x |
| 128 | 4 | 50.10 | 60.39 | 90.29 | 51.91 | 13.13 | 12.47 | 4.02x |
| 128 | 16 | 50.35 | 60.01 | 89.52 | 51.36 | 17.78 | 14.78 | 3.41x |
| 128 | 32 | 79.78 | 60.14 | 89.54 | 51.99 | 25.55 | 19.05 | 3.16x |
| 128 | 64 | 145.28 | 60.39 | 90.10 | 60.85 | 36.89 | 24.75 | 2.44x |
| 128 | 128 | 274.23 | 60.32 | 89.59 | 60.56 | 51.26 | 27.09 | 2.23x |

#### Against the vLLM engine, filler text, same prompt token ids

ms per output token after the first, median over processes (vLLM: lowest-highest process).

| prompt | batch | ours | ours, folded KV | vLLM 0.35 | ours / vLLM | ours, folded KV / vLLM |
|---|---|---|---|---|---|---|
| 128 | 1 | 8.47 | 8.46 | 3.83 (3.83-3.83) | 2.21x | 2.21x |
| 128 | 4 | 10.87 | 10.27 | 5.57 (5.52-5.58) | 1.95x | 1.84x |
| 128 | 16 | 15.60 | 12.57 | 7.07 (6.52-7.08) | 2.21x | 1.78x |
| 128 | 32 | 23.59 | 16.95 | 9.29 (9.28-9.29) | 2.54x | 1.82x |
| 128 | 64 | 35.03 | 22.48 | 11.04 (11.02-11.06) | 3.17x | 2.04x |
| 128 | 128 | 49.65 | 24.80 | 12.88 (12.87-12.95) | 3.85x | 1.92x |
