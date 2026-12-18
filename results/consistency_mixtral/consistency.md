#### Mixtral-8x7B

Sequences bit-equal to the same mode's one-pass forward (logits and all router logits).

| computed as | stock (control) | minimal | grouped | kernels | kernels, batch 64 | kernels, 276-955 tokens | kernels, about 2,050 tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| one pass, alone, again | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 8/8 | 8/8 |
| decoding, alone | 0/64 | 64/64 | 64/64 | 64/64 | 64/64 | 8/8 | 8/8 |
| decoding, batched | 0/64 | 4/64 | 4/64 | 64/64 | 64/64 | 8/8 | 8/8 |
| decoding, batched, shuffled | 0/64 | 4/64 | 4/64 | 64/64 | 64/64 | 8/8 | 8/8 |
| decoding, batched, static cache | 0/64 | 4/64 | 4/64 | 64/64 | 64/64 | 8/8 | 8/8 |
| one pass, batched | 0/64 | 0/64 | 4/64 | 64/64 | 64/64 | 8/8 | 8/8 |
| prefill in two chunks | 0/64 | 64/64 | 64/64 | 64/64 | 64/64 | 8/8 | 8/8 |
| decoding, batched, moehotspot experts | 0/64 | 4/64 | 4/64 | 64/64 | 64/64 | 8/8 | 8/8 |

Distance between forwards: log-prob of the reference's most likely token, and KL.

| run | pair | mean gap | largest gap | mean KL |
| --- | --- | --- | --- | --- |
| stock (control) | stock one pass to this one pass | 0 | 0 | 0 |
| minimal | stock one pass to stock decoding | 0.0246 | 2.9 | 0.0103 |
| minimal | stock one pass to this one pass | 0.021 | 3.26 | 0.00786 |
| grouped | stock one pass to stock decoding | 0.0246 | 2.9 | 0.0103 |
| grouped | stock one pass to this one pass | 0.0226 | 2.9 | 0.00884 |
| kernels | stock one pass to stock decoding | 0.0246 | 2.9 | 0.0103 |
| kernels | stock one pass to this one pass | 0.0225 | 2.51 | 0.00911 |
| kernels, batch 64 | stock one pass to stock decoding | 0.0246 | 2.9 | 0.0103 |
| kernels, batch 64 | stock one pass to this one pass | 0.0225 | 2.51 | 0.00911 |
| kernels, 276-955 tokens | stock one pass to stock decoding | 0.0106 | 0.147 | 0.000824 |
| kernels, 276-955 tokens | stock one pass to this one pass | 0.0177 | 0.284 | 0.00199 |
| kernels, about 2,050 tokens | stock one pass to stock decoding | 0.038 | 4.48 | 0.015 |
| kernels, about 2,050 tokens | stock one pass to this one pass | 0.0276 | 0.725 | 0.00507 |

One pass, ms (processes: 3; in brackets, time / stock's).

| tokens | stock | minimal | grouped | kernels |
| --- | --- | --- | --- | --- |
| 256 | 42.92 | 45.37 (1.06x) | 45.89 (1.07x) | 43.92 (1.02x) |
| 1024 | 75.88 | 76.83 (1.01x) | 77.63 (1.02x) | 76.30 (1.01x) |
| 4096 | 236.56 | 246.77 (1.04x) | 246.61 (1.04x) | 242.11 (1.02x) |
| 8192 | 466.48 | 519.28 (1.11x) | 519.83 (1.11x) | 494.10 (1.06x) |

Decoding from a CUDA graph, prompt 128, ms per token (processes: 3).

| batch | stock | minimal | grouped | kernels | stock + our experts | minimal + our experts | grouped + our experts | kernels + our experts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 14.63 | 15.58 (1.06x) | 15.85 (1.08x) | 16.17 (1.11x) | 9.74 (0.67x) | 11.20 (0.77x) | 11.64 (0.80x) | 11.96 (0.82x) |
| 16 | 41.32 | 42.00 (1.02x) | 42.41 (1.03x) | 40.60 (0.98x) | 27.11 (0.66x) | 28.27 (0.68x) | 28.69 (0.69x) | 26.98 (0.65x) |
| 64 | 48.08 | 50.59 (1.05x) | 51.02 (1.06x) | 42.73 (0.89x) | 35.96 (0.75x) | 38.53 (0.80x) | 38.93 (0.81x) | 30.45 (0.63x) |

Relative error of a row against FP64, mean / largest, over three layers.

| operation | stock | grouped_mm | ours |
| --- | --- | --- | --- |
| norm | 2.3084e-03 / 4.9855e-03 | - | 2.3084e-03 / 4.9855e-03 |
| q_proj | 1.6621e-03 / 1.8172e-03 | 1.6621e-03 / 1.8172e-03 | 1.6621e-03 / 1.8172e-03 |
| k_proj | 1.6388e-03 / 2.0734e-03 | 1.6388e-03 / 2.0734e-03 | 1.6388e-03 / 2.0734e-03 |
| v_proj | 1.6517e-03 / 2.2268e-03 | 1.6517e-03 / 2.2268e-03 | 1.6517e-03 / 2.2268e-03 |
| attention | 1.7106e-03 / 4.2668e-03 | - | 1.7079e-03 / 4.4472e-03 |
| o_proj | 1.6437e-03 / 3.1765e-03 | 1.6437e-03 / 3.1765e-03 | 1.6437e-03 / 3.1765e-03 |
| router | 1.5850e-03 / 3.3366e-03 | 1.5850e-03 / 3.3366e-03 | 1.5850e-03 / 3.3366e-03 |
| lm_head | 1.6570e-03 / 1.7026e-03 | 1.6570e-03 / 1.7026e-03 | 1.6570e-03 / 1.7026e-03 |
