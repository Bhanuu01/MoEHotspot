### Section 125: sampler vs trainer log-prob mismatch (file `score.pt`)

16 prompts of 512 tokens, 128 generated tokens each (2,048 tokens per row). Trainer = stock Transformers, one forward pass over prompt + completion, batch 1. Delta = trainer log-prob - sampler log-prob of the chosen token. Log ratio = per-sequence sum of delta (the log importance weight an RL correction applies).

#### Against the one-pass trainer

| mode | batch | sampler | mean abs delta | median | max | tokens with delta != 0 | log ratio mean | p5 | p95 | max abs |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy | 1 | stock | 3.69e-04 | 7.15e-06 | 5.00e-02 | 98.0% | +0.008 | -0.036 | +0.048 | 0.058 |
| greedy | 1 | ours | 3.55e-04 | 7.27e-06 | 5.11e-02 | 98.2% | +0.006 | -0.069 | +0.055 | 0.082 |
| greedy | 1 | vllm | 6.19e-04 | 1.49e-05 | 5.95e-02 | 99.7% | -0.006 | -0.083 | +0.085 | 0.141 |
| greedy | 1 | vllm_bi | 4.80e-04 | 1.34e-05 | 5.68e-02 | 99.8% | -0.002 | -0.109 | +0.067 | 0.188 |
| greedy | 16 | stock | 5.05e-04 | 1.17e-05 | 6.76e-02 | 99.4% | +0.017 | -0.089 | +0.090 | 0.140 |
| greedy | 16 | ours | 5.84e-04 | 1.12e-05 | 6.78e-02 | 99.6% | +0.021 | -0.067 | +0.099 | 0.139 |
| greedy | 16 | vllm | 5.17e-04 | 1.37e-05 | 5.20e-02 | 99.7% | -0.017 | -0.118 | +0.085 | 0.141 |
| greedy | 16 | vllm_bi | 4.80e-04 | 1.34e-05 | 5.68e-02 | 99.8% | -0.002 | -0.109 | +0.067 | 0.188 |
| sample | 1 | stock | 1.09e-02 | 1.97e-05 | 6.27e-01 | 95.2% | -0.098 | -1.159 | +0.587 | 1.359 |
| sample | 1 | ours | 1.08e-02 | 2.04e-05 | 5.68e-01 | 95.3% | -0.095 | -0.611 | +0.501 | 1.177 |
| sample | 1 | vllm | 1.79e-02 | 6.87e-05 | 6.50e-01 | 97.5% | -0.090 | -1.375 | +0.917 | 1.798 |
| sample | 1 | vllm_bi | 1.63e-02 | 5.56e-05 | 5.57e-01 | 96.8% | -0.176 | -1.376 | +0.695 | 1.514 |
| sample | 16 | stock | 1.27e-02 | 2.90e-05 | 7.42e-01 | 96.5% | +0.115 | -0.608 | +0.793 | 0.905 |
| sample | 16 | ours | 1.29e-02 | 3.39e-05 | 4.50e-01 | 98.1% | +0.012 | -0.502 | +0.715 | 0.982 |
| sample | 16 | vllm | 1.73e-02 | 5.74e-05 | 7.31e-01 | 97.0% | -0.022 | -1.120 | +0.818 | 1.346 |
| sample | 16 | vllm_bi | 1.63e-02 | 5.56e-05 | 5.57e-01 | 96.8% | -0.176 | -1.376 | +0.695 | 1.514 |

#### Against stock's decode path (prefill + token by token, batch 1)

| mode | batch | sampler | mean abs delta | max | tokens with delta != 0 | log ratio p5 | p95 |
|---|---|---|---|---|---|---|---|
| greedy | 1 | stock | 3.03e-04 | 2.98e-02 | 85.3% | -0.045 | +0.024 |
| greedy | 1 | ours | 2.89e-04 | 2.95e-02 | 85.8% | -0.046 | +0.053 |
| greedy | 1 | vllm | 6.64e-04 | 5.63e-02 | 99.8% | -0.089 | +0.084 |
| greedy | 1 | vllm_bi | 5.31e-04 | 5.68e-02 | 99.6% | -0.091 | +0.066 |
| greedy | 16 | stock | 5.62e-04 | 5.61e-02 | 99.7% | -0.094 | +0.061 |
| greedy | 16 | ours | 6.15e-04 | 5.77e-02 | 99.4% | -0.091 | +0.100 |
| greedy | 16 | vllm | 5.95e-04 | 5.51e-02 | 99.1% | -0.164 | +0.050 |
| greedy | 16 | vllm_bi | 5.30e-04 | 3.27e-02 | 99.6% | -0.095 | +0.071 |
| sample | 1 | stock | 8.04e-03 | 1.64e-01 | 87.5% | -0.316 | +0.666 |
| sample | 1 | ours | 8.19e-03 | 3.59e-01 | 84.1% | -0.625 | +0.434 |
| sample | 1 | vllm | 1.85e-02 | 7.27e-01 | 97.6% | -2.235 | +0.703 |
| sample | 1 | vllm_bi | 1.74e-02 | 6.81e-01 | 97.1% | -1.639 | +0.943 |
| sample | 16 | stock | 1.21e-02 | 1.04e+00 | 96.1% | -0.601 | +0.523 |
| sample | 16 | ours | 1.39e-02 | 1.29e+00 | 97.5% | -1.148 | +0.897 |
| sample | 16 | vllm | 1.83e-02 | 7.26e-01 | 97.3% | -0.871 | +0.590 |
| sample | 16 | vllm_bi | 1.69e-02 | 5.56e-01 | 97.2% | -1.607 | +0.670 |

#### Sanity checks

- ours vs stock sampler, batch 1, greedy: identical tokens in 16/16 sequences; log-probs bitwise equal: False
- ours vs stock sampler, batch 16, greedy: identical tokens in 16/16 sequences; log-probs bitwise equal: False
- ours vs stock sampler, batch 1, sample: identical tokens in 11/16 sequences; log-probs bitwise equal: False
- ours vs stock sampler, batch 16, sample: identical tokens in 8/16 sequences; log-probs bitwise equal: False
- stock sampler batch 1 greedy vs stock decode path: 0/16 sequences bitwise equal
- ours sampler batch 1 greedy vs stock decode path: 0/16 sequences bitwise equal
- stock sampler batch 1 sample vs stock decode path: 0/16 sequences bitwise equal
- ours sampler batch 1 sample vs stock decode path: 0/16 sequences bitwise equal
- stock decode path run twice on the same tokens (16 sequences of the batch-1 greedy set, batch 1, same process): bitwise equal False; |delta| mean 2.94e-04, max 2.95e-02, 85.8% of tokens differ. For comparison ours vs stock sampler on the same sequences: mean 2.91e-04, max 2.98e-02, 88.3%
- stock decode path run twice on the same tokens (16 sequences of the batch-16 greedy set, batch 1, same process): bitwise equal False; |delta| mean 3.19e-04, max 4.16e-02, 88.5% of tokens differ. For comparison ours vs stock sampler on the same sequences: mean 3.33e-04, max 5.05e-02, 95.9%
- stock decode path run twice on the same tokens (11 sequences of the batch-1 sample set, batch 1, same process): bitwise equal False; |delta| mean 5.69e-03, max 1.75e-01, 85.6% of tokens differ. For comparison ours vs stock sampler on the same sequences: mean 6.49e-03, max 2.80e-01, 86.5%
- stock decode path run twice on the same tokens (8 sequences of the batch-16 sample set, batch 1, same process): bitwise equal False; |delta| mean 4.54e-03, max 2.49e-01, 82.7% of tokens differ. For comparison ours vs stock sampler on the same sequences: mean 6.19e-03, max 3.97e-01, 93.6%
- one-pass trainer run twice (stock b1 greedy sequences): bitwise equal: True
- vllm batch 1 greedy: tokens equal to stock's in 16/16 sequences
- vllm_bi batch 1 greedy: tokens equal to stock's in 16/16 sequences
- vllm batch 16 greedy: tokens equal to stock's in 16/16 sequences
- vllm_bi batch 16 greedy: tokens equal to stock's in 16/16 sequences

### Section 126: router near-ties (stock greedy batch-1 sequences: 16 x 127 positions x 32 layers)

Margin = 2nd minus 3rd largest router logit (BF16 router output), and the same in softmax probability.

| quantile | logit margin | probability margin |
|---|---|---|
| 0.01 | 0.0039 | 0.00066 |
| 0.05 | 0.0234 | 0.00343 |
| 0.10 | 0.0469 | 0.00711 |
| 0.25 | 0.1250 | 0.01890 |
| 0.50 | 0.2891 | 0.04494 |

Share of (token, layer) with logit margin below 0.01 / 0.05 / 0.1: 2.30% / 10.48% / 20.11%.

Noise = change in (logit of the reference's 2nd expert - logit of its 3rd) between the two runs (table: its absolute value). Predicted flips = mean over (token, layer) of P(change < -that token's margin), using the pair's own change distribution in the same layer (assumes the change does not depend on the margin). Actual = share of (token, layer) whose top-2 expert set differs.

| pair | logits bitwise equal | noise median | noise p99 | predicted flips | actual flips | layers with any flip |
|---|---|---|---|---|---|---|
| one-pass run twice (repeatability) | True | 0.00e+00 | 0.00e+00 | 0.000% | 0.000% | 0/32 |
| stock decode b1 vs one pass (decode vs full-sequence path) | False | 9.77e-03 | 4.30e-01 | 2.858% | 3.529% | 32/32 |
| stock decode b8 vs b1 (batch size) | False | 9.77e-03 | 4.39e-01 | 3.062% | 3.763% | 30/32 |
| ours vs stock, decode b1 | False | 3.91e-03 | 2.77e-01 | 1.633% | 2.015% | 30/32 |
| ours vs stock, decode b8 | False | 7.81e-03 | 3.75e-01 | 2.515% | 3.037% | 30/32 |
