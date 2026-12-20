# Energy of whole generations

## olmoe

| batch | arm | J per token | against the fastest stock | without idle | mean W | s per run | processes |
|---|---|---|---|---|---|---|---|
| 1 | generate (fastest stock) | 2.7992 | 1.00x (1.00-1.00) | 1.00x | 162 | 1.11 | 3 |
| 1 | generate+grouped | 2.9677 | 1.06x (1.05-1.06) | 0.71x | 146 | 1.30 | 3 |
| 1 | generate+moehotspot | 2.6457 | 0.95x (0.94-0.96) | 0.55x | 142 | 1.19 | 3 |
| 1 | moehotspot | 0.8265 | 0.29x (0.29-0.30) | 0.52x | 220 | 0.24 | 3 |
| 16 | generate | 0.7048 | 2.37x (2.37-2.41) | 3.88x | 533 | 1.36 | 3 |
| 16 | generate+grouped (fastest stock) | 0.2972 | 1.00x (1.00-1.00) | 1.00x | 233 | 1.28 | 3 |
| 16 | generate+moehotspot | 0.2445 | 0.84x (0.81-0.84) | 0.76x | 214 | 1.16 | 3 |
| 16 | moehotspot | 0.1523 | 0.51x (0.50-0.53) | 0.74x | 387 | 0.40 | 3 |
| 64 | generate | 0.6377 | 6.25x (6.25-6.47) | 8.51x | 631 | 4.14 | 3 |
| 64 | generate+grouped (fastest stock) | 0.1020 | 1.00x (1.00-1.00) | 1.00x | 299 | 1.35 | 3 |
| 64 | generate+moehotspot | 0.1007 | 0.98x (0.97-1.03) | 0.96x | 302 | 1.34 | 3 |
| 64 | moehotspot | 0.0756 | 0.74x (0.74-0.77) | 0.92x | 467 | 0.66 | 3 |
| 128 | generate | 0.6307 | 10.11x (9.91-10.11) | 12.32x | 659 | 7.84 | 3 |
| 128 | generate+grouped (fastest stock) | 0.0625 | 1.00x (1.00-1.00) | 1.00x | 367 | 1.40 | 3 |
| 128 | generate+moehotspot | 0.0624 | 0.98x (0.97-1.02) | 0.97x | 358 | 1.42 | 3 |
| 128 | moehotspot | 0.0485 | 0.78x (0.77-0.78) | 0.89x | 517 | 0.77 | 3 |

## qwen

| batch | arm | J per token | against the fastest stock | without idle | mean W | s per run | processes |
|---|---|---|---|---|---|---|---|
| 1 | generate (fastest stock) | 7.6951 | 1.00x (1.00-1.00) | 1.00x | 157 | 3.13 | 3 |
| 1 | generate+grouped | 8.5102 | 1.10x (1.09-1.11) | 0.72x | 143 | 3.79 | 3 |
| 1 | generate+moehotspot | 7.5237 | 0.97x (0.95-0.98) | 0.60x | 141 | 3.42 | 3 |
| 1 | moehotspot | 2.5147 | 0.33x (0.32-0.33) | 0.61x | 213 | 0.76 | 3 |
| 1 | moehotspot+fkv | 2.4169 | 0.31x (0.31-0.31) | 0.56x | 205 | 0.75 | 3 |
| 16 | generate (fastest stock) | 1.6486 | 1.00x (1.00-1.00) | 1.00x | 514 | 3.26 | 3 |
| 16 | generate+grouped | 0.8458 | 0.51x (0.50-0.52) | 0.31x | 226 | 3.83 | 3 |
| 16 | generate+moehotspot | 0.7077 | 0.43x (0.41-0.43) | 0.24x | 208 | 3.44 | 3 |
| 16 | moehotspot | 0.5264 | 0.32x (0.32-0.32) | 0.29x | 389 | 1.38 | 3 |
| 16 | moehotspot+fkv | 0.4275 | 0.26x (0.26-0.26) | 0.23x | 367 | 1.19 | 3 |
| 64 | generate+grouped (fastest stock) | 0.2837 | 1.00x (1.00-1.00) | 1.00x | 295 | 3.94 | 3 |
| 64 | generate+moehotspot | 0.2846 | 1.01x (1.00-1.02) | 1.00x | 290 | 4.02 | 3 |
| 64 | moehotspot | 0.3346 | 1.18x (1.17-1.21) | 1.51x | 495 | 2.77 | 3 |
| 64 | moehotspot+fkv | 0.2254 | 0.80x (0.79-0.80) | 0.99x | 459 | 2.02 | 3 |
| 128 | generate+grouped (fastest stock) | 0.1748 | 1.00x (1.00-1.00) | 1.00x | 344 | 4.17 | 3 |
| 128 | generate+moehotspot | 0.1752 | 1.00x (0.99-1.01) | 1.00x | 343 | 4.18 | 3 |
| 128 | moehotspot | 0.2549 | 1.46x (1.44-1.47) | 1.74x | 538 | 3.88 | 3 |
| 128 | moehotspot+fkv | 0.1467 | 0.84x (0.83-0.85) | 0.99x | 511 | 2.35 | 3 |

## mixtral

| batch | arm | J per token | against the fastest stock | without idle | mean W | s per run | processes |
|---|---|---|---|---|---|---|---|
| 1 | generate (fastest stock) | 12.8093 | 1.00x (1.00-1.00) | 1.00x | 404 | 2.02 | 3 |
| 1 | generate+grouped | 9.5316 | 0.74x (0.74-0.75) | 0.55x | 251 | 2.42 | 3 |
| 1 | generate+moehotspot | 7.2911 | 0.57x (0.56-0.57) | 0.39x | 230 | 2.02 | 3 |
| 1 | moehotspot | 4.9756 | 0.39x (0.38-0.39) | 0.40x | 428 | 0.74 | 3 |
| 1 | moehotspot+fkv | 4.9394 | 0.39x (0.38-0.39) | 0.39x | 427 | 0.74 | 3 |
| 16 | generate+grouped (fastest stock) | 1.5133 | 1.00x (1.00-1.00) | 1.00x | 561 | 2.76 | 3 |
| 16 | generate+moehotspot | 1.0883 | 0.72x (0.71-0.72) | 0.70x | 509 | 2.20 | 3 |
| 16 | moehotspot | 1.1113 | 0.73x (0.73-0.74) | 0.75x | 605 | 1.87 | 3 |
| 16 | moehotspot+fkv | 1.0413 | 0.69x (0.69-0.70) | 0.71x | 610 | 1.75 | 3 |
| 64 | generate+grouped (fastest stock) | 0.4683 | 1.00x (1.00-1.00) | 1.00x | 607 | 3.16 | 3 |
| 64 | generate+moehotspot | 0.3877 | 0.83x (0.82-0.84) | 0.84x | 630 | 2.52 | 3 |
| 64 | moehotspot | 0.4471 | 0.96x (0.95-0.96) | 0.98x | 668 | 2.74 | 3 |
| 64 | moehotspot+fkv | 0.3716 | 0.79x (0.78-0.80) | 0.81x | 681 | 2.24 | 3 |
| 128 | generate+grouped (fastest stock) | 0.2862 | 1.00x (1.00-1.00) | 1.00x | 633 | 3.70 | 3 |
| 128 | generate+moehotspot | 0.2460 | 0.86x (0.86-0.86) | 0.87x | 677 | 2.98 | 3 |
| 128 | moehotspot | 0.3150 | 1.10x (1.08-1.11) | 1.12x | 680 | 3.79 | 3 |
| 128 | moehotspot+fkv | 0.2349 | 0.82x (0.81-0.82) | 0.84x | 689 | 2.79 | 3 |
