#### Qwen3-30B-A3B

Sequences bit-equal to the same mode's one-pass forward (logits and all router logits).

| computed as | stock (control) | minimal | grouped | kernels | kernels, batch 64 | kernels, about 2,050 tokens |
| --- | --- | --- | --- | --- | --- | --- |
| one pass, alone, again | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 8/8 |
| decoding, alone | 0/64 | 64/64 | 64/64 | 64/64 | 64/64 | 8/8 |
| decoding, batched | 0/64 | 5/64 | 5/64 | 64/64 | 64/64 | 8/8 |
| decoding, batched, shuffled | 0/64 | 4/64 | 4/64 | 64/64 | 64/64 | 8/8 |
| decoding, batched, static cache | 0/64 | 5/64 | 5/64 | 64/64 | 64/64 | 8/8 |
| one pass, batched | 5/64 | 5/64 | 5/64 | 64/64 | 64/64 | 8/8 |
| prefill in two chunks | 0/64 | 64/64 | 64/64 | 64/64 | 64/64 | 8/8 |
| decoding, batched, moehotspot experts | 0/64 | 5/64 | 5/64 | 64/64 | 64/64 | 8/8 |

Distance between forwards: log-prob of the reference's most likely token, and KL.

| run | pair | mean gap | largest gap | mean KL |
| --- | --- | --- | --- | --- |
| stock (control) | stock one pass to this one pass | 0 | 0 | 0 |
| minimal | stock one pass to stock decoding | 0.0072 | 0.669 | 0.00116 |
| minimal | stock one pass to this one pass | 0.00851 | 1.23 | 0.00151 |
| grouped | stock one pass to stock decoding | 0.0072 | 0.669 | 0.00116 |
| grouped | stock one pass to this one pass | 0.00851 | 1.23 | 0.00151 |
| kernels | stock one pass to stock decoding | 0.0072 | 0.669 | 0.00116 |
| kernels | stock one pass to this one pass | 0.00787 | 0.839 | 0.00134 |
| kernels, batch 64 | stock one pass to stock decoding | 0.0072 | 0.669 | 0.00116 |
| kernels, batch 64 | stock one pass to this one pass | 0.00787 | 0.839 | 0.00134 |
| kernels, about 2,050 tokens | stock one pass to stock decoding | 0.0153 | 0.324 | 0.00332 |
| kernels, about 2,050 tokens | stock one pass to this one pass | 0.0192 | 0.818 | 0.00359 |

One pass, ms (processes: 2; in brackets, time / stock's).

| tokens | stock | minimal | grouped | kernels |
| --- | --- | --- | --- | --- |
| 256 | 52.66 | 53.63 (1.02x) | 53.90 (1.02x) | 54.75 (1.04x) |
| 1024 | 56.32 | 55.78 (0.99x) | 56.49 (1.00x) | 57.36 (1.02x) |
| 4096 | 125.63 | 141.53 (1.13x) | 142.09 (1.13x) | 126.96 (1.01x) |
| 8192 | 247.26 | 327.23 (1.32x) | 327.60 (1.32x) | 277.35 (1.12x) |

Decoding from a CUDA graph, prompt 128, ms per token (processes: 2).

| batch | stock | minimal | grouped | kernels | stock + our experts | minimal + our experts | grouped + our experts | kernels + our experts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10.48 | 11.25 (1.07x) | 11.71 (1.12x) | 11.45 (1.09x) | 8.56 (0.82x) | 9.04 (0.86x) | 9.48 (0.90x) | 9.19 (0.88x) |
| 16 | 22.38 | 22.89 (1.02x) | 23.36 (1.04x) | 19.92 (0.89x) | 17.95 (0.80x) | 18.42 (0.82x) | 18.89 (0.84x) | 15.42 (0.69x) |
| 64 | 38.43 | 41.08 (1.07x) | 41.52 (1.08x) | 28.00 (0.73x) | 38.44 (1.00x) | 41.08 (1.07x) | 41.54 (1.08x) | 28.00 (0.73x) |

Relative error of a row against FP64, mean / largest, over three layers.

| operation | stock | grouped_mm | ours |
| --- | --- | --- | --- |
| norm | 2.3243e-03 / 4.2927e-03 | - | 2.3243e-03 / 4.2927e-03 |
| q_proj | 1.6542e-03 / 1.7991e-03 | 1.6542e-03 / 1.7991e-03 | 1.6542e-03 / 1.7991e-03 |
| k_proj | 1.6632e-03 / 2.1632e-03 | 1.6632e-03 / 2.1632e-03 | 1.6632e-03 / 2.1632e-03 |
| v_proj | 1.6537e-03 / 2.1957e-03 | 1.6537e-03 / 2.1957e-03 | 1.6537e-03 / 2.1957e-03 |
| attention | 1.7489e-03 / 4.3582e-03 | - | 1.7479e-03 / 4.3582e-03 |
| o_proj | 1.5578e-03 / 3.5001e-03 | 1.5578e-03 / 3.5001e-03 | 1.5578e-03 / 3.5001e-03 |
| router | 1.6543e-03 / 2.0191e-03 | 1.6543e-03 / 2.0191e-03 | 1.6543e-03 / 2.0191e-03 |
| lm_head | 1.6606e-03 / 1.6710e-03 | 1.6606e-03 / 1.6710e-03 | 1.6606e-03 / 1.6710e-03 |
