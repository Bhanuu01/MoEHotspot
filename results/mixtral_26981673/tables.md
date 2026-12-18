#### Mixtral, real text (GSM8K), our static-cache loop

ms per output token after the first; processes per cell: 3.

| prompt | batch | stock | stock + graph | ours | fastest stock / fastest ours |
|---|---|---|---|---|---|
| 128 | 1 | 34.67 | 14.62 | 9.62 | 1.52x |
| 128 | 2 | 34.94 | 22.08 | 13.69 | 1.61x |
| 128 | 4 | 34.35 | 28.82 | 18.26 | 1.58x |
| 128 | 8 | 39.31 | 36.51 | 22.97 | 1.59x |
| 128 | 16 | 43.58 | 40.85 | 26.48 | 1.54x |
| 128 | 32 | 46.97 | 44.00 | 30.44 | 1.45x |
| 128 | 64 | 51.33 | 48.38 | 35.43 | 1.37x |
| 128 | 96 | 56.61 | 53.70 | 40.38 | 1.33x |
| 128 | 128 | 61.00 | 58.01 | 45.42 | 1.28x |
| 512 | 1 | 34.73 | 14.20 | 10.01 | 1.42x |
| 512 | 4 | 34.54 | 30.27 | 19.42 | 1.56x |
| 512 | 16 | 47.76 | 45.90 | 30.91 | 1.49x |
| 512 | 64 | 67.75 | 65.08 | 52.01 | 1.25x |
| 512 | 128 | 93.90 | 90.88 | 78.34 | 1.16x |
| 2048 | 1 | 35.78 | 15.13 | 11.11 | 1.36x |
| 2048 | 8 | 50.00 | 47.18 | 33.61 | 1.40x |
| 2048 | 32 | 87.29 | 84.68 | 71.26 | 1.19x |

Runs whose tokens equal stock's (default attention backend): stock 51/51, stock + graph 13/51, ours 15/51.

#### Mixtral, KV caches, filler text, attention pinned to one backend

ms per output token after the first; processes per cell: 3.

| prompt | batch | stock | stock, dynamic KV | stock + graph | stock + graph, expanded KV | ours | ours, expanded KV | ours, folded KV | fastest stock / fastest ours |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 35.53 | 29.94 | 14.71 | 15.88 | 9.90 | 9.77 | 9.74 | 1.51x |
| 128 | 4 | 35.84 | 31.17 | 28.34 | 27.91 | 18.13 | 17.64 | 17.55 | 1.59x |
| 128 | 16 | 43.08 | 40.48 | 40.57 | 38.68 | 26.61 | 24.69 | 24.01 | 1.61x |
| 128 | 64 | 52.82 | 44.68 | 50.00 | 42.59 | 37.28 | 29.86 | 26.81 | 1.59x |
| 128 | 96 | 59.29 | 47.42 | 56.59 | 45.51 | 43.42 | 32.33 | 27.83 | 1.64x |
| 128 | 128 | 64.90 | 49.22 | 61.94 | 47.23 | 50.01 | 35.24 | 29.26 | 1.61x |
| 512 | 128 | 101.45 | 59.22 | 98.59 | out of memory | 88.28 | out of memory | 31.54 | 1.88x |
| 2048 | 1 | 33.75 | 29.42 | 17.73 | 16.50 | 13.72 | 12.44 | 12.37 | 1.33x |
| 2048 | 8 | 46.43 | 37.14 | 43.38 | 33.96 | 32.67 | 23.26 | 21.99 | 1.54x |
| 2048 | 32 | 92.67 | 55.63 | 89.91 | out of memory | 80.04 | out of memory | 30.31 | 1.84x |
| 8192 | 1 | 33.15 | 28.82 | 30.38 | 25.76 | 25.44 | 20.80 | 20.60 | 1.25x |
| 8192 | 8 | 82.95 | 49.09 | 80.67 | out of memory | 69.43 | out of memory | 30.08 | 1.63x |

Runs whose tokens equal stock's: stock 36/36, stock, dynamic KV 36/36, stock + graph 36/36, stock + graph, expanded KV 27/27, ours 36/36, ours, expanded KV 27/27, ours, folded KV 36/36.

#### Mixtral, KV caches, filler text, default attention backend

ms per output token after the first; processes per cell: 3.

| prompt | batch | stock | stock, dynamic KV | stock + graph | ours | ours, expanded KV | ours, folded KV | fastest stock / fastest ours |
|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 34.93 | 31.09 | 14.54 | 9.61 | 9.48 | 9.59 | 1.53x |
| 128 | 4 | 35.27 | 31.83 | 28.07 | 17.87 | 17.33 | 17.59 | 1.62x |
| 128 | 16 | 42.33 | 39.44 | 40.01 | 25.98 | 24.09 | 23.92 | 1.65x |
| 128 | 64 | 50.67 | 41.70 | 47.88 | 35.09 | 27.63 | 26.68 | 1.56x |
| 128 | 96 | 55.84 | 43.01 | 53.25 | 40.14 | 28.97 | 27.63 | 1.56x |
| 128 | 128 | 60.27 | 43.43 | 57.47 | 45.61 | 30.82 | 28.95 | 1.50x |
| 512 | 128 | 91.28 | 45.96 | 88.18 | 77.88 | out of memory | 30.39 | 1.51x |
| 2048 | 1 | 34.80 | 30.81 | 15.13 | 11.11 | 9.82 | 10.92 | 1.54x |
| 2048 | 8 | 44.28 | 34.00 | 41.72 | 30.49 | 20.87 | 20.44 | 1.66x |
| 2048 | 32 | 84.19 | 44.38 | 81.44 | 71.70 | out of memory | 29.13 | 1.52x |
| 8192 | 1 | 35.19 | 30.98 | 20.61 | 15.14 | 10.57 | 14.91 | 1.95x |
| 8192 | 8 | 75.21 | 38.43 | 72.49 | 61.53 | out of memory | 24.30 | 1.58x |

Runs whose tokens equal stock's: stock 36/36, stock, dynamic KV 24/36, stock + graph 24/36, ours 24/36, ours, expanded KV 15/27, ours, folded KV 21/36.

#### Mixtral, ordinary `generate()`, filler text

ms per output token after the first; processes per cell: 3.

| prompt | batch | `generate()` as shipped | `generate()`, grouped_mm kept | `generate()`, SonicMoE (untuned) | `generate()` after `patch()` | `moehotspot.generate` | `moehotspot.generate`, folded KV | fastest stock / fastest ours |
|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 28.29 | 35.66 | 52.69 | 27.31 | 10.71 | 10.69 | 2.65x |
| 128 | 2 | 38.71 | 35.00 | 53.83 | 27.83 | 14.57 | 14.33 | 2.44x |
| 128 | 4 | 66.21 | 35.32 | 53.47 | 29.27 | 18.90 | 18.58 | 1.90x |
| 128 | 8 | 123.91 | 38.19 | 53.65 | 28.93 | 23.53 | 22.53 | 1.70x |
| 128 | 16 | 240.42 | 41.25 | 56.27 | 30.60 | 26.82 | 24.76 | 1.67x |
| 128 | 32 | 466.17 | 42.27 | 54.21 | 29.80 | 30.98 | 26.69 | 1.58x |
| 128 | 64 | 931.49 | 42.98 | 53.86 | 31.27 | 36.17 | 27.71 | 1.55x |
| 128 | 96 | out of memory | 44.71 | 54.20 | 31.22 | 41.20 | 28.46 | 1.57x |
| 128 | 128 | out of memory | 44.65 | 54.01 | 32.01 | 46.48 | 29.70 | 1.50x |

#### Mixtral, ordinary `generate()`, real text

ms per output token after the first; processes per cell: 3.

| prompt | batch | `generate()` as shipped | `generate()`, grouped_mm kept | `generate()`, SonicMoE (untuned) | `generate()` after `patch()` | `moehotspot.generate` | `moehotspot.generate`, folded KV | fastest stock / fastest ours |
|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 27.93 | 34.57 | 52.92 | 27.53 | 10.67 | 10.63 | 2.63x |
| 128 | 2 | 39.02 | 34.79 | 53.24 | 27.77 | 14.82 | 14.50 | 2.40x |
| 128 | 4 | 66.68 | 34.90 | 53.41 | 29.63 | 19.20 | 18.81 | 1.86x |
| 128 | 8 | 124.26 | 38.94 | 53.62 | 29.18 | 23.82 | 22.80 | 1.71x |
| 128 | 16 | 240.94 | 41.98 | 55.84 | 30.24 | 27.23 | 25.25 | 1.66x |
| 128 | 32 | 468.17 | 43.10 | 53.95 | 29.63 | 31.10 | 26.81 | 1.61x |
| 128 | 64 | 936.36 | 43.86 | 55.05 | 30.79 | 36.51 | 28.04 | 1.56x |
| 128 | 96 | out of memory | 45.50 | 56.60 | 31.41 | 41.46 | 28.66 | 1.59x |
| 128 | 128 | out of memory | 45.39 | 54.24 | 31.92 | 46.32 | 29.49 | 1.54x |
