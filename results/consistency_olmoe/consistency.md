#### OLMoE-1B-7B-0924-Instruct

Sequences bit-equal to the same mode's one-pass forward (logits and all router logits).

| computed as | stock (control) | minimal | grouped | kernels | kernels, batch 64 | kernels, about 2,050 tokens |
| --- | --- | --- | --- | --- | --- | --- |
| one pass, alone, again | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 8/8 |
| decoding, alone | 26/64 | 64/64 | 64/64 | 64/64 | 64/64 | 8/8 |
| decoding, batched | 4/64 | 4/64 | 4/64 | 64/64 | 64/64 | 8/8 |
| decoding, batched, shuffled | 4/64 | 4/64 | 4/64 | 64/64 | 64/64 | 8/8 |
| decoding, batched, static cache | 4/64 | 4/64 | 4/64 | 64/64 | 64/64 | 8/8 |
| one pass, batched | 4/64 | 4/64 | 4/64 | 64/64 | 64/64 | 8/8 |
| prefill in two chunks | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 8/8 |
| decoding, batched, moehotspot experts | 4/64 | 4/64 | 4/64 | 64/64 | 64/64 | 8/8 |

Distance between forwards: log-prob of the reference's most likely token, and KL.

| run | pair | mean gap | largest gap | mean KL |
| --- | --- | --- | --- | --- |
| stock (control) | stock one pass to this one pass | 0 | 0 | 0 |
| minimal | stock one pass to stock decoding | 0.00236 | 0.807 | 0.000242 |
| minimal | stock one pass to this one pass | 0.0136 | 0.514 | 0.00175 |
| grouped | stock one pass to stock decoding | 0.00236 | 0.807 | 0.000242 |
| grouped | stock one pass to this one pass | 0.0136 | 0.514 | 0.00175 |
| kernels | stock one pass to stock decoding | 0.00185 | 0.217 | 0.000181 |
| kernels | stock one pass to this one pass | 0.0139 | 0.839 | 0.00188 |
| kernels, batch 64 | stock one pass to stock decoding | 0.00236 | 0.807 | 0.000242 |
| kernels, batch 64 | stock one pass to this one pass | 0.0147 | 0.869 | 0.00185 |
| kernels, about 2,050 tokens | stock one pass to stock decoding | 0.0014 | 0.0718 | 4.42e-05 |
| kernels, about 2,050 tokens | stock one pass to this one pass | 0.0382 | 0.686 | 0.00642 |

One pass, ms (processes: 3; in brackets, time / stock's).

| tokens | stock | minimal | grouped | kernels |
| --- | --- | --- | --- | --- |
| 256 | 16.37 | 16.44 (1.00x) | 16.33 (1.00x) | 16.79 (1.03x) |
| 1024 | 17.51 | 17.71 (1.01x) | 17.71 (1.01x) | 18.02 (1.03x) |
| 4096 | 40.21 | 40.37 (1.00x) | 40.52 (1.01x) | 37.89 (0.94x) |

Decoding from a CUDA graph, prompt 128, ms per token (processes: 3).

| batch | stock | minimal | grouped | kernels | stock + our experts | minimal + our experts | grouped + our experts | kernels + our experts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 3.46 | 3.64 (1.05x) | 3.79 (1.10x) | 3.68 (1.06x) | 2.70 (0.78x) | 2.87 (0.83x) | 3.02 (0.87x) | 2.89 (0.84x) |
| 16 | 6.99 | 6.81 (0.97x) | 6.99 (1.00x) | 6.78 (0.97x) | 5.15 (0.74x) | 4.99 (0.71x) | 5.15 (0.74x) | 4.99 (0.71x) |
| 64 | 8.67 | 8.89 (1.03x) | 9.04 (1.04x) | 8.49 (0.98x) | 8.67 (1.00x) | 8.89 (1.03x) | 9.03 (1.04x) | 8.49 (0.98x) |

Relative error of a row against FP64, mean / largest, over three layers.

| operation | stock | grouped_mm | ours |
| --- | --- | --- | --- |
| norm | 2.3330e-03 / 4.3201e-03 | - | 2.3330e-03 / 4.3201e-03 |
| q_proj | 1.6520e-03 / 2.1275e-03 | 1.6520e-03 / 2.1275e-03 | 1.6520e-03 / 2.1275e-03 |
| k_proj | 1.6633e-03 / 2.0642e-03 | 1.6633e-03 / 2.0642e-03 | 1.6633e-03 / 2.0642e-03 |
| v_proj | 1.6601e-03 / 2.0119e-03 | 1.6601e-03 / 2.0119e-03 | 1.6601e-03 / 2.0119e-03 |
| attention | 1.7644e-03 / 7.6809e-03 | - | 1.7639e-03 / 8.5694e-03 |
| o_proj | 1.6500e-03 / 2.5841e-03 | 1.6500e-03 / 2.5841e-03 | 1.6500e-03 / 2.5841e-03 |
| router | 1.6459e-03 / 2.2539e-03 | 1.6459e-03 / 2.2539e-03 | 1.6459e-03 / 2.2539e-03 |
| lm_head | 1.6538e-03 / 1.6981e-03 | 1.6538e-03 / 1.6981e-03 | 1.6538e-03 / 1.6981e-03 |
