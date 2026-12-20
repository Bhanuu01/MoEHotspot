### vLLM as the sampler

Final greedy accuracy on 1,319 test questions, points; brackets: 98.3% interval, seeds and questions resampled.

| comparison | difference | each seed | collapsed, first / second | by the rule |
| --- | --- | --- | --- | --- |
| vLLM samples, stock - step 4, stock | +0.30 [-1.90, +2.53] | -0.45 / +0.61 / +0.76 | 0 of 3 / 0 of 3 | no signal |
| vLLM samples, stock - step 4, invariant | +0.40 [-1.90, +2.81] | +0.15 / -0.38 / +1.44 | 0 of 3 / 0 of 3 | no signal |
| vLLM samples, corrected - vLLM samples, stock | -1.67 [-4.09, +0.68] | -1.90 / -0.53 / -2.58 | 0 of 3 / 0 of 3 | no signal |

| runs | final accuracy, each seed | log-prob gap, mean | largest mean of a step | seconds per step |
| --- | --- | --- | --- | --- |
| vLLM samples, stock | 54.89 / 54.66 / 55.04 | 0.0157 | 0.0287 | push 0.46, load 0.83, generate 1.07, rest 0.04, sample 2.42, train 1.86, update 0.20 |
| vLLM samples, corrected | 52.99 / 54.13 / 52.46 | 0.0139 | 0.0270 | push 0.47, load 0.83, generate 1.06, rest 0.04, sample 2.42, train 1.85, update 0.20 |
| step 4, stock | 55.34 / 54.06 / 54.28 | 0.0101 | 0.0204 | sample 3.17, train 1.75, update 0.20 |
| step 4, invariant | 54.74 / 55.04 / 53.60 | 0.0000 | 0.0000 | sample 2.47, train 1.98, update 0.20 |
