| run | batch | our loop, stock arithmetic | `moehotspot.sample`, invariant | `moehotspot.sample` with `slots`, invariant | vLLM | vLLM, batch-invariant mode | ours / vLLM | ours / vLLM batch-invariant |
|---|---|---|---|---|---|---|---|---|
| more rollouts | 128 |  |  | 2,786 (2,786-2,786) | 4,072 (4,052-4,144) | 2,985 (2,985-2,986) | 0.68x | 0.93x |
| rollouts | 128 |  | 1,493 (1,493-1,495) | 2,160 (2,155-2,163) | 3,172 (2,987-3,175) | 2,215 (2,214-2,215) | 0.68x | 0.98x |

| sampler | one pass by | tokens | equal | mean difference | largest | ratio outside 0.8-1.2 |
|---|---|---|---|---|---|---|
| `moehotspot.sample`, invariant (ours_r1) | Transformers, stock | 56,525 | 48.98% | 0.0235 | 11.8 | 3.18% |
| `moehotspot.sample`, invariant (ours_r1) | Transformers, invariant | 56,525 | 100.00% | 0 | 0 | 0.00% |
| `moehotspot.sample` with `slots`, invariant (ours_r1) | Transformers, stock | 224,137 | 48.50% | 0.0233 | 19.8 | 3.04% |
| `moehotspot.sample` with `slots`, invariant (ours_r1) | Transformers, invariant | 224,137 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r1) | vLLM itself | 55,430 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r2) | vLLM itself | 55,430 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r3) | vLLM itself | 55,430 | 100.00% | 0 | 0 | 0.00% |
| vLLM (vllm_r1) | vLLM itself | 54,710 | 73.15% | 0.00732 | 14.3 | 0.78% |
| vLLM (vllm_r2) | vLLM itself | 55,341 | 82.75% | 0.00453 | 4.18 | 0.55% |
| vLLM (vllm_r3) | vLLM itself | 54,912 | 74.99% | 0.00672 | 14.3 | 0.74% |
