### GRPO on OLMoE-1B-7B-0924-Instruct, 20 steps

16 questions x 8 samples per step, learning rate 1e-06, 512 held-out test questions, greedy.

Accuracy after the last step, in points; brackets: seeds and questions resampled.

| arm | seeds | before training | after, each seed | gain [95%] | minus stock [95.0%] | minus stock, each seed |
| --- | --- | --- | --- | --- | --- | --- |
| stock | 1 | 47.66 | 50.00 | +2.34 [-1.37, +6.05] | - | - |
| invariant | 1 | 45.12 | 50.78 | +5.66 [+1.76, +9.57] | +0.78 [-2.15, +3.71] | +0.78 |

Per training step, mean over steps and seeds.

| arm | reward | log-prob gap, mean | largest | tokens with equal log-prob | expert choices changed | gradient norm | tokens per answer | sampling, s | training, s | update, s | peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stock | 0.6047 | 0.01483 | 12 | 15.27% | 4.32% | 1.71 | 117 | 3.3 | 1.9 | 0.21 | 130 |
| invariant | 0.6098 | 0 | 0 | 100.00% | 0.00% | 1.72 | 114 | 2.6 | 3.0 | 0.21 | 128 |

