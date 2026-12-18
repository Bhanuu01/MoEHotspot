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
