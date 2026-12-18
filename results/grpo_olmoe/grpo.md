### GRPO on OLMoE-1B-7B-0924-Instruct, 200 steps

16 questions x 8 samples per step, learning rate 1e-06, 1319 held-out test questions, greedy.

Accuracy after the last step, in points; brackets: seeds and questions resampled.

| arm | seeds | before training | after, each seed | gain [95%] | minus stock [98.3%] | minus stock, each seed |
| --- | --- | --- | --- | --- | --- | --- |
| stock | 5 | 45.03 | 55.34 / 54.06 / 54.28 / 53.45 / 54.13 | +9.22 [+6.81, +11.66] | - | - |
| corrected | 5 | 45.03 | 54.44 / 55.80 / 55.88 / 53.75 / 43.75 | +7.69 [+2.59, +11.75] | -1.53 [-7.35, +2.35] | -0.91 / +1.74 / +1.59 / +0.30 / -10.39 |
| invariant | 5 | 44.12 | 54.74 / 55.04 / 53.60 / 54.13 / 54.44 | +10.27 [+7.87, +12.63] | +0.14 [-1.61, +1.94] | -0.61 / +0.99 / -0.68 / +0.68 / +0.30 |
| replay | 5 | 45.03 | 55.95 / 53.22 / 54.36 / 54.13 / 53.98 | +9.29 [+6.81, +11.78] | +0.08 [-1.67, +1.79] | +0.61 / -0.83 / +0.08 / +0.68 / -0.15 |

Per training step, mean over steps and seeds.

| arm | reward | log-prob gap, mean | largest | tokens with equal log-prob | expert choices changed | gradient norm | tokens per answer | sampling, s | training, s | update, s | peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stock | 0.7084 | 0.01046 | 9.86 | 23.17% | 4.25% | 1.48 | 115 | 3.1 | 1.7 | 0.20 | 130 |
| corrected | 0.7076 | 0.01042 | 9.82 | 23.16% | 4.22% | 1.49 | 113 | 3.1 | 1.7 | 0.20 | 130 |
| invariant | 0.7130 | 0 | 0 | 100.00% | 0.00% | 1.43 | 111 | 2.5 | 2.0 | 0.20 | 128 |
| replay | 0.7089 | 0.004279 | 1.37 | 30.02% | 2.16% | 1.49 | 112 | 3.1 | 1.8 | 0.20 | 130 |

