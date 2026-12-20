| run | batch | our loop, stock arithmetic | `moehotspot.sample`, invariant | `moehotspot.sample` with `slots`, invariant | vLLM | vLLM, batch-invariant mode | ours / vLLM | ours / vLLM batch-invariant |
|---|---|---|---|---|---|---|---|---|
| more rollouts | 128 |  |  | 9,795 (9,734-9,804) | 13,109 (13,076-13,170) | 9,960 (9,951-9,968) | 0.75x | 0.98x |
| rollouts | 128 |  | 4,039 (4,038-4,042) | 6,884 (6,880-6,898) | 12,105 (12,077-12,128) | 8,042 (8,027-8,059) | 0.57x | 0.86x |

| sampler | one pass by | tokens | equal | mean difference | largest | ratio outside 0.8-1.2 |
|---|---|---|---|---|---|---|
| `moehotspot.sample`, invariant (ours_r1) | Transformers, stock | 35,965 | 2.31% | 0.0206 | 3.44 | 1.85% |
| `moehotspot.sample`, invariant (ours_r1) | Transformers, invariant | 35,965 | 100.00% | 0 | 0 | 0.00% |
| `moehotspot.sample` with `slots`, invariant (ours_r1) | Transformers, stock | 139,422 | 2.36% | 0.0201 | 5.67 | 1.81% |
| `moehotspot.sample` with `slots`, invariant (ours_r1) | Transformers, invariant | 139,422 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r1) | vLLM itself | 34,836 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r2) | vLLM itself | 34,836 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r3) | vLLM itself | 34,836 | 100.00% | 0 | 0 | 0.00% |
| vLLM (vllm_r1) | vLLM itself | 34,098 | 96.93% | 0.0005 | 1.04 | 0.04% |
| vLLM (vllm_r2) | vLLM itself | 34,098 | 96.93% | 0.000503 | 1.04 | 0.04% |
| vLLM (vllm_r3) | vLLM itself | 34,098 | 96.93% | 0.0005 | 1.04 | 0.04% |
