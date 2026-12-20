| run | batch | our loop, stock arithmetic | `moehotspot.sample`, invariant | `moehotspot.sample` with `slots`, invariant | vLLM | vLLM, batch-invariant mode | ours / vLLM | ours / vLLM batch-invariant |
|---|---|---|---|---|---|---|---|---|
| more rollouts | 128 |  |  | 2,849 (2,844-2,850) | 6,371 (6,170-6,517) | 4,943 (4,917-4,973) | 0.45x | 0.58x |
| rollouts | 128 |  | 1,732 (1,730-1,732) | 2,364 (2,354-2,365) | 5,498 (5,463-5,529) | 3,942 (3,935-3,956) | 0.43x | 0.60x |

| sampler | one pass by | tokens | equal | mean difference | largest | ratio outside 0.8-1.2 |
|---|---|---|---|---|---|---|
| `moehotspot.sample`, invariant (ours_r1) | Transformers, stock | 65,094 | 59.91% | 0.0113 | 1.15 | 1.45% |
| `moehotspot.sample`, invariant (ours_r1) | Transformers, invariant | 65,094 | 100.00% | 0 | 0 | 0.00% |
| `moehotspot.sample` with `slots`, invariant (ours_r1) | Transformers, stock | 265,000 | 59.52% | 0.0113 | 2.69 | 1.46% |
| `moehotspot.sample` with `slots`, invariant (ours_r1) | Transformers, invariant | 265,000 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r1) | vLLM itself | 65,843 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r2) | vLLM itself | 65,843 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r3) | vLLM itself | 65,843 | 100.00% | 0 | 0 | 0.00% |
| vLLM (vllm_r1) | vLLM itself | 65,305 | 91.66% | 0.002 | 1.91 | 0.20% |
| vLLM (vllm_r2) | vLLM itself | 65,304 | 91.70% | 0.002 | 1.91 | 0.20% |
| vLLM (vllm_r3) | vLLM itself | 65,246 | 91.91% | 0.00192 | 1.91 | 0.20% |
