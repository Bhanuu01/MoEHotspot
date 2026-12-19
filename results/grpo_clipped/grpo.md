### GRPO on OLMoE-1B-7B-0924-Instruct, 200 steps

16 questions x 8 samples per step, learning rate 1e-06, 1319 held-out test questions, greedy.
Clipped objective, ratio 1 +- 0.2, 4 updates per batch on separate questions. Log-prob gap, equal tokens and expert choices: first part of each batch, before any update.

Accuracy after the last step, in points; brackets: seeds and questions resampled.

| arm | seeds | before training | after, each seed | gain [95%] | minus stock [98.3%] | minus stock, each seed |
| --- | --- | --- | --- | --- | --- | --- |
| stock | 5 | 45.03 | 51.40 / 52.08 / 52.16 / 51.86 / 52.54 | +6.97 [+4.67, +9.31] | - | - |
| direct | 5 | 45.03 | 52.62 / 53.07 / 53.68 / 52.08 / 53.22 | +7.90 [+5.56, +10.25] | +0.92 [-0.99, +2.84] | +1.21 / +0.99 / +1.52 / +0.23 / +0.68 |
| invariant | 5 | 44.12 | 50.49 / 52.24 / 53.75 / 51.78 / 52.39 | +8.01 [+5.55, +10.54] | +0.12 [-1.93, +2.21] | -0.91 / +0.15 / +1.59 / -0.08 / -0.15 |
| replay | 5 | 45.03 | 54.51 / 52.46 / 52.16 / 54.74 / 52.84 | +8.31 [+5.84, +10.80] | +1.33 [-1.05, +3.78] | +3.11 / +0.38 / +0.00 / +2.88 / +0.30 |

Secondary: `invariant` minus `direct` -0.80 [-2.46, +0.88] (95%); each seed -2.12 / -0.83 / +0.08 / -0.30 / -0.83.

Per training step, mean over steps and seeds.

| arm | reward | log-prob gap, mean | largest | tokens with equal log-prob | expert choices changed | gradient norm | tokens per answer | sampling, s | training, s | update, s | peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stock | 0.7154 | 0.009089 | 7.5 | 27.81% | 4.19% | 3.17 | 110 | 3.1 | 1.7 | 0.81 | 130 |
| direct | 0.7079 | 0.009082 | 7.28 | 24.18% | 4.17% | 2.46 | 113 | 3.1 | 1.7 | 0.81 | 130 |
| invariant | 0.7114 | 0 | 0 | 100.00% | 0.00% | 2.53 | 113 | 2.4 | 2.0 | 0.81 | 128 |
| replay | 0.7145 | 0.003853 | 1.19 | 34.06% | 2.18% | 2.69 | 114 | 3.1 | 1.7 | 0.81 | 130 |

Ratios. Outside: p_trainer / p_sampler out of the clip range before any update. Clipped: p_now / p_old out of it.

| arm | tokens outside | tokens clipped, each update | ratio exactly 1 at the first update | updates without a signal | recompute, s | all, s per step | tokens checked for equal bits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stock | 0.987% | 0.000% / 1.431% / 1.518% / 1.589% | 100.00% | 8.8% | 0.43 | 6.02 | 0 |
| direct | 0.936% | 0.936% / 1.346% / 1.469% / 1.558% | 24.18% | 7.6% | 0.00 | 5.65 | 0 |
| invariant | 0.000% | 0.000% / 1.420% / 1.507% / 1.606% | 100.00% | 8.0% | 0.00 | 5.22 | 4,134,476 |
| replay | 0.123% | 0.000% / 0.212% / 0.293% / 0.414% | 100.00% | 8.8% | 0.44 | 6.09 | 0 |

How large the mismatch is: p_now against the sampler's log-probs, rounding alone (`direct`, before its first update) and real updates alone (`invariant`).

| change since sampling | steps | KL, mean | KL, median | KL / one update | ratio exactly 1 | tokens clipped |
| --- | --- | --- | --- | --- | --- | --- |
| no update: rounding only | 1000 | 0.000999 | 0.00092 | 0.60 | 24.2% | 0.94% |
| 1 update | 1000 | 0.00167 | 0.00151 | 1.00 | 17.2% | 1.42% |
| 2 updates | 1000 | 0.00188 | 0.0016 | 1.13 | 17.0% | 1.51% |
| 3 updates | 1000 | 0.00208 | 0.0018 | 1.25 | 16.7% | 1.61% |

In 31.5% of the steps rounding changed the probabilities at least as much (KL) as one update.

