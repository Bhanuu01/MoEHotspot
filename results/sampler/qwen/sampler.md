| run | batch | our loop, stock arithmetic | `moehotspot.sample`, invariant | vLLM | vLLM, batch-invariant mode | ours / vLLM | ours / vLLM batch-invariant |
|---|---|---|---|---|---|---|---|
| fixed | 1 | 85 (84-85) | 100 (100-100) | 250 (250-250) | 109 (109-109) | 0.40x | 0.92x |
| fixed | 16 | 580 (579-581) | 944 (943-945) | 1,594 (1,588-1,597) | 982 (982-983) | 0.59x | 0.96x |
| fixed | 64 | 1,189 (1,188-1,190) | 2,030 (2,028-2,030) | 4,506 (4,502-4,510) | 3,255 (3,253-3,259) | 0.45x | 0.62x |
| fixed | 128 | 1,560 (1,559-1,562) | 3,357 (3,357-3,358) | 7,762 (7,275-7,796) | 5,820 (5,818-5,823) | 0.43x | 0.58x |
| fixed, tokens only | 1 |  |  | 258 (258-259) | 110 (110-110) |  |  |
| fixed, tokens only | 16 |  |  | 1,619 (1,618-1,621) | 991 (990-993) |  |  |
| fixed, tokens only | 64 |  |  | 4,575 (4,572-4,579) | 3,279 (3,279-3,282) |  |  |
| fixed, tokens only | 128 |  |  | 7,895 (7,887-7,911) | 5,858 (5,856-5,860) |  |  |
| rollouts | 128 | 591 (590-594) | 1,729 (1,728-1,730) | 5,584 (5,583-5,586) | 3,944 (3,943-3,950) | 0.31x | 0.44x |

| sampler | one pass by | tokens | equal | mean difference | largest | ratio outside 0.8-1.2 |
|---|---|---|---|---|---|---|
| `moehotspot.sample`, invariant (ours_r1) | Transformers, stock | 66,263 | 59.42% | 0.0115 | 1.96 | 1.51% |
| `moehotspot.sample`, invariant (ours_r1) | Transformers, invariant | 66,263 | 100.00% | 0 | 0 | 0.00% |
| our loop, stock arithmetic (ours_r1) | Transformers, stock | 65,810 | 60.75% | 0.0109 | 1.91 | 1.41% |
| our loop, stock arithmetic (ours_r1) | Transformers, invariant | 65,810 | 60.60% | 0.0112 | 1.95 | 1.49% |
| vLLM, batch-invariant mode (vllm_bi_r1) | Transformers, stock | 65,447 | 59.09% | 0.0114 | 1.45 | 1.49% |
| vLLM, batch-invariant mode (vllm_bi_r1) | Transformers, invariant | 65,447 | 59.07% | 0.0117 | 1.49 | 1.54% |
| vLLM, batch-invariant mode (vllm_bi_r1) | vLLM itself | 65,447 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r2) | vLLM itself | 65,447 | 100.00% | 0 | 0 | 0.00% |
| vLLM, batch-invariant mode (vllm_bi_r3) | vLLM itself | 65,447 | 100.00% | 0 | 0 | 0.00% |
| vLLM (vllm_r1) | Transformers, stock | 64,980 | 59.91% | 0.0112 | 1.4 | 1.44% |
| vLLM (vllm_r1) | Transformers, invariant | 64,980 | 60.04% | 0.0115 | 1.43 | 1.50% |
| vLLM (vllm_r1) | vLLM itself | 64,980 | 91.82% | 0.0019 | 0.762 | 0.20% |
| vLLM (vllm_r2) | vLLM itself | 64,964 | 91.89% | 0.0019 | 0.762 | 0.20% |
| vLLM (vllm_r3) | vLLM itself | 64,950 | 91.86% | 0.00187 | 0.938 | 0.20% |
