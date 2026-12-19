### Experts chosen from BF16 or FP32 router logits

One pass against decoding on the same tokens, up to the first EOS. Intervals: 95% bootstrap over prompts.

| router | expert choices that differ % | mean abs log-prob difference | ratio outside 0.8-1.2 % | decisions with a tie % | flips with a tie % | gap left with replayed choices | equal with dense layers and norms switched | with everything switched |
|---|---|---|---|---|---|---|---|---|
| stock | 14.58 [14.05, 15.09] | 1.20e-02 [1.04e-02, 1.37e-02] | 1.75 | 11.87 | 59.7 | 0.50 [0.45, 0.55]x | 64/64 | 64/64 |
| fp32 | 12.50 [11.94, 13.05] | 1.08e-02 [9.44e-03, 1.22e-02] | 1.44 | 0.00 | 0.0 | 0.54 [0.49, 0.61]x | 0/64 | 64/64 |

Log-prob difference with the FP32 router, relative to stock's: 0.90 [0.80, 1.02]x.
Decoding with the FP32 router against stock's decoding: 1.27e-02 [1.11e-02, 1.45e-02].

| greedy answers | batch | right | answers with other tokens than stock | questions won / lost against stock |
|---|---|---|---|---|
| stock | 128 | 1245 of 1319 (94.39%) | 0 | 0 / 0 |
| stock, other batches | 96 | 1246 of 1319 (94.47%) | 286 | 3 / 2 |
| fp32 | 128 | 1253 of 1319 (95.00%) | 767 | 16 / 8 |
