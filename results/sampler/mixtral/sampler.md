| run | batch | our loop, stock arithmetic | `moehotspot.sample`, invariant | vLLM | vLLM, batch-invariant mode | ours / vLLM | ours / vLLM batch-invariant |
|---|---|---|---|---|---|---|---|
| fixed | 1 | 64 (64-64) | 80 (80-80) | 131 (131-131) | 74 (74-74) | 0.61x | 1.08x |
| fixed | 16 | 363 (363-364) | 577 (577-577) | 680 (680-680) | 528 (528-528) | 0.85x | 1.09x |
| fixed | 64 | 1,075 (1,075-1,076) | 1,936 (1,936-1,937) | 2,499 (2,498-2,501) | 1,852 (1,850-1,853) | 0.77x | 1.05x |
| fixed | 128 | 1,594 (1,594-1,594) | 3,328 (3,325-3,328) | 4,548 (4,548-4,551) | 3,224 (3,224-3,227) | 0.73x | 1.03x |
| fixed, tokens only | 1 |  |  | 131 (131-131) | 74 (74-74) |  |  |
| fixed, tokens only | 16 |  |  | 682 (681-682) | 528 (527-528) |  |  |
| fixed, tokens only | 64 |  |  | 2,501 (2,501-2,503) | 1,854 (1,852-1,857) |  |  |
| fixed, tokens only | 128 |  |  | 4,560 (4,558-4,561) | 3,228 (3,227-3,229) |  |  |
| rollouts | 128 | 563 (560-564) | 1,453 (1,452-1,453) | 3,085 (3,084-3,088) | 2,241 (2,240-2,242) | 0.47x | 0.65x |

| sampler | one pass by | tokens | equal | mean difference | largest | ratio outside 0.8-1.2 |
|---|---|---|---|---|---|---|
| `moehotspot.sample`, invariant (ours_r1) | Transformers, stock | 56,223 | 49.29% | 0.0237 | 15.8 | 3.18% |
| `moehotspot.sample`, invariant (ours_r1) | Transformers, invariant | 56,223 | 100.00% | 0 | 0 | 0.00% |
| our loop, stock arithmetic (ours_r1) | Transformers, stock | 55,992 | 49.11% | 0.023 | 13.7 | 3.03% |
| our loop, stock arithmetic (ours_r1) | Transformers, invariant | 55,992 | 48.90% | 0.0242 | 25 | 3.20% |
| vLLM, batch-invariant mode (vllm_bi_r1) | Transformers, stock | 57,116 | 46.86% | 0.0258 | 17.4 | 3.48% |
| vLLM, batch-invariant mode (vllm_bi_r1) | Transformers, invariant | 57,116 | 46.98% | 0.0254 | 7.81 | 3.42% |
| vLLM, batch-invariant mode (vllm_bi_r1) | vLLM itself | 57,116 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r2) | vLLM itself | 57,116 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r3) | vLLM itself | 57,116 | 100.00% | 0 | 0 | 0.00% |
| vLLM (vllm_r1) | Transformers, stock | 55,696 | 48.03% | 0.0244 | 11 | 3.22% |
| vLLM (vllm_r1) | Transformers, invariant | 55,696 | 48.11% | 0.0243 | 15.9 | 3.18% |
| vLLM (vllm_r1) | vLLM itself | 55,696 | 82.42% | 0.00507 | 3.93 | 0.58% |
| vLLM (vllm_r2) | vLLM itself | 55,655 | 77.09% | 0.00656 | 13.1 | 0.76% |
| vLLM (vllm_r3) | vLLM itself | 55,696 | 82.42% | 0.00507 | 3.93 | 0.58% |
