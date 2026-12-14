### Section 122: vLLM 0.35.0 fused_experts, job 26516031

Same real decode rows (prompt 128 x batch 128, layers 0/15/31), targets, placements and seed as section 120. Batch-invariant mode: VLLM_BATCH_INVARIANT=1 (available: True, on: True; default run on: False).

#### Batch invariance and equality with stock Transformers

| implementation | placements | row output changed | largest change | rows bit-identical to stock | max abs vs stock | rel L2 vs stock |
|---|---|---|---|---|---|---|
| ours (section 120) | 2880 | 0 | 0.0e+00 | all (sections 116, 119) | 0 | 0 |
| stock grouped_mm (section 120) | 2880 | 0 | 0.0e+00 | (is stock) | - | - |
| stock batched_mm (section 120) | 1440 | 0 | 0.0e+00 | (is stock) | - | - |
| vLLM default | 2880 | 0 | 0.0e+00 | 1 of 384 | 1.00e+00 | 3.24e-03 |
| vLLM batch-invariant mode | 2880 | 0 | 0.0e+00 | 1 of 384 | 1.00e+00 | 3.24e-03 |

#### CUDA-graph time per MoE expert call (us), same rows

| batch | layer | ours | vLLM default | vLLM batch-invariant | default / ours | batch-invariant / ours | batch-invariant / default |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 169.1 | 180.0 | 315.3 | 1.06 | 1.87 | 1.75 |
| 4 | 0 | 327.8 | 336.0 | 480.5 | 1.02 | 1.47 | 1.43 |
| 16 | 0 | 555.2 | 570.4 | 700.3 | 1.03 | 1.26 | 1.23 |
| 64 | 0 | 662.5 | 653.9 | 842.4 | 0.99 | 1.27 | 1.29 |
| 128 | 0 | 673.4 | 678.5 | 889.3 | 1.01 | 1.32 | 1.31 |
| 1 | 15 | 170.8 | 182.4 | 316.7 | 1.07 | 1.85 | 1.74 |
| 4 | 15 | 398.5 | 426.6 | 598.4 | 1.07 | 1.50 | 1.40 |
| 16 | 15 | 555.1 | 572.1 | 708.2 | 1.03 | 1.28 | 1.24 |
| 64 | 15 | 586.0 | 590.2 | 736.5 | 1.01 | 1.26 | 1.25 |
| 128 | 15 | 603.3 | 605.6 | 803.2 | 1.00 | 1.33 | 1.33 |
| 1 | 31 | 170.8 | 180.6 | 312.8 | 1.06 | 1.83 | 1.73 |
| 4 | 31 | 396.7 | 425.4 | 597.7 | 1.07 | 1.51 | 1.41 |
| 16 | 31 | 476.8 | 499.0 | 647.3 | 1.05 | 1.36 | 1.30 |
| 64 | 31 | 586.6 | 590.6 | 728.4 | 1.01 | 1.24 | 1.23 |
| 128 | 31 | 623.7 | 671.7 | 830.3 | 1.08 | 1.33 | 1.24 |

Ranges: vLLM default / ours 0.99-1.08 (median 1.03); batch-invariant / ours 1.24-1.87 (median 1.33); batch-invariant / default 1.23-1.75 (median 1.31).
