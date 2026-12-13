## Gates

- Gate 1 (sort check, 2-512 routes): `route sort identical for all cases: True`; `64 cases on the GPU (pairs kernel, counting kernel, torch stable sort)`
- Gate 2 (bitwise kernel check, counting sort): `fused bitwise equal to grouped-small for all cases: True`
- Gate 3 (route-locked replay, counting sort): 8/8 batches 256/256

## Route sort alone (CUDA graph, us per call)

| routes | pairs us | counting us |
|---|---|---|
| 2 | 3.38 | 3.37 |
| 32 | 3.41 | 3.35 |
| 64 | 3.48 | 3.35 |
| 96 | 6.87 | 3.40 |
| 128 | 7.08 | 3.39 |
| 192 | 50.47 | 3.42 |
| 256 | 62.47 | 3.44 |
| 512 | 243.68 | 3.37 |

## Per MoE layer, real calls (CUDA graph us, median of 5 captures)

| batch | layer | pairs us | counting us | counting / pairs | sort us pairs -> counting | vLLM us | vLLM / counting | exact (pairs, counting) |
|---|---|---|---|---|---|---|---|---|
| 48 | 0 | 695.2 | 691.5 | 0.995 | 6.2 -> 1.6 | 664.8 | 0.961 | True, True |
| 48 | 15 | 615.4 | 615.3 | 1.000 | 7.0 -> 2.0 | 596.0 | 0.969 | True, True |
| 48 | 31 | 627.6 | 619.1 | 0.986 | 7.1 -> 1.8 | 595.2 | 0.961 | True, True |
| 64 | 0 | 701.3 | 703.4 | 1.003 | 6.7 -> 1.7 | 671.2 | 0.954 | True, True |
| 64 | 15 | 630.5 | 624.8 | 0.991 | 8.0 -> 1.9 | 600.4 | 0.961 | True, True |
| 64 | 31 | 631.1 | 626.7 | 0.993 | 8.0 -> 1.9 | 612.0 | 0.977 | True, True |
| 96 | 0 | 765.4 | 706.7 | 0.923 | 82.5 -> 2.1 | 805.3 | 1.140 | True, True |
| 96 | 15 | 689.0 | 628.7 | 0.913 | 75.2 -> 2.3 | 735.1 | 1.169 | True, True |
| 96 | 31 | 693.4 | 632.0 | 0.911 | 79.5 -> 2.5 | 720.2 | 1.140 | True, True |
| 128 | 0 | 791.5 | 716.6 | 0.905 | 92.4 -> 2.1 | 703.4 | 0.982 | True, True |
| 128 | 15 | 706.9 | 635.0 | 0.898 | 92.2 -> 2.5 | 636.3 | 1.002 | True, True |
| 128 | 31 | 723.8 | 655.9 | 0.906 | 92.7 -> 2.4 | 700.0 | 1.067 | True, True |

## End to end (TPOT ms, median over processes; stock+graph pooled from both runs)

| prompt | batch | n | stock+graph | final, pairs sort | final, counting sort | counting vs pairs | counting vs stock+graph | tokens counting = pairs | control: stock+graph tokens, run A = run B |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 64 | 3 | 47.55 | 35.58 | 35.43 | 1.004x | 1.34x | 0/3 | 0/3 |
| 128 | 96 | 3 | 52.94 | 42.83 | 40.50 | 1.058x | 1.31x | 0/3 | 0/3 |
| 128 | 128 | 3 | 57.22 | 48.57 | 45.86 | 1.059x | 1.25x | 0/3 | 0/3 |
| 512 | 96 | 3 | 75.05 | 65.93 | 63.60 | 1.037x | 1.18x | 3/3 | 3/3 |
| 512 | 128 | 3 | 87.47 | 80.34 | 77.62 | 1.035x | 1.13x | 3/3 | 3/3 |
| 1024 | 96 | 3 | 107.26 | 97.97 | 95.72 | 1.024x | 1.12x | 3/3 | 3/3 |
