| run | batch | our loop, stock arithmetic | `moehotspot.sample`, invariant | vLLM | vLLM, batch-invariant mode | ours / vLLM | ours / vLLM batch-invariant |
|---|---|---|---|---|---|---|---|
| fixed | 1 | 264 (262-265) | 313 (313-314) | 583 (559-592) | 328 (328-329) | 0.54x | 0.96x |
| fixed | 16 | 2,108 (2,101-2,111) | 2,924 (2,916-2,926) | 4,341 (4,310-4,372) | 2,681 (2,680-2,688) | 0.67x | 1.09x |
| fixed | 64 | 6,591 (6,590-6,593) | 6,953 (6,951-6,957) | 12,712 (12,592-12,727) | 9,006 (8,960-9,029) | 0.55x | 0.77x |
| fixed | 128 | 11,479 (11,476-11,501) | 12,270 (12,236-12,275) | 21,176 (21,019-21,238) | 16,349 (16,326-16,473) | 0.58x | 0.75x |
| fixed, tokens only | 1 |  |  | 629 (615-654) | 332 (332-333) |  |  |
| fixed, tokens only | 16 |  |  | 4,459 (4,406-4,474) | 2,700 (2,697-2,701) |  |  |
| fixed, tokens only | 64 |  |  | 12,848 (12,769-12,908) | 9,090 (9,085-9,123) |  |  |
| fixed, tokens only | 128 |  |  | 21,679 (21,619-21,784) | 16,667 (16,572-16,676) |  |  |
| rollouts | 128 | 3,601 (3,289-3,675) | 3,807 (3,742-3,818) | 12,028 (11,887-12,283) | 8,820 (8,689-8,902) | 0.32x | 0.43x |

| sampler | one pass by | tokens | equal | mean difference | largest | ratio outside 0.8-1.2 |
|---|---|---|---|---|---|---|
| `moehotspot.sample`, invariant (ours_r1) | Transformers, stock | 36,102 | 2.35% | 0.0212 | 5.35 | 1.92% |
| `moehotspot.sample`, invariant (ours_r1) | Transformers, invariant | 36,102 | 100.00% | 0 | 0 | 0.00% |
| our loop, stock arithmetic (ours_r1) | Transformers, stock | 36,108 | 3.02% | 0.0197 | 2.3 | 1.67% |
| our loop, stock arithmetic (ours_r1) | Transformers, invariant | 36,108 | 2.59% | 0.0205 | 3.13 | 1.78% |
| vLLM, batch-invariant mode (vllm_bi_r1) | Transformers, stock | 35,257 | 1.57% | 0.0243 | 4.17 | 2.48% |
| vLLM, batch-invariant mode (vllm_bi_r1) | Transformers, invariant | 35,257 | 1.51% | 0.0241 | 4.17 | 2.45% |
| vLLM, batch-invariant mode (vllm_bi_r1) | vLLM itself | 35,257 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r2) | vLLM itself | 35,257 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r3) | vLLM itself | 35,257 | 100.00% | 0 | 0 | 0.00% |
| vLLM (vllm_r1) | Transformers, stock | 36,665 | 1.70% | 0.0246 | 2.43 | 2.51% |
| vLLM (vllm_r1) | Transformers, invariant | 36,665 | 1.49% | 0.0248 | 3.5 | 2.53% |
| vLLM (vllm_r1) | vLLM itself | 36,665 | 97.49% | 0.000585 | 0.576 | 0.05% |
| vLLM (vllm_r2) | vLLM itself | 36,663 | 97.54% | 0.00058 | 0.576 | 0.05% |
| vLLM (vllm_r3) | vLLM itself | 36,663 | 97.40% | 0.000646 | 0.773 | 0.06% |
