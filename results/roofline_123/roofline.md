### Section 123: bandwidth and energy per GB of expert weights, per kernel path (H200)

Bytes per MoE call = experts touched x 352.3 MB (3 matrices x 4096 x 14336 x BF16); expert weights only. Experts touched: exactly 2 at batch 1; the 32-layer average of section 103 at batch 4/16/64 (4.67, 6.54, 7.24), so those rows are estimates. Time and energy per call: section 110, median over layers 0/15/31. Peak = 4.8 TB/s. 'Dynamic' subtracts the GPU's idle power over the call.

#### Per MoE call

| batch | experts touched | GB read | implementation | us/call | GB/s | % of HBM peak | W | J/GB | dynamic J/GB |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.00 | 0.705 | stock | 348.7 | 2021 | 42% | 524 | 0.259 | 0.201 |
| 1 | 2.00 | 0.705 | ours (final) | 173.8 | 4053 | 84% | 662 | 0.163 | 0.134 |
| 1 | 2.00 | 0.705 | vLLM fused_experts | 183.1 | 3849 | 80% | 635 | 0.165 | 0.134 |
| 4 | 4.67 | 1.645 | stock | 737.6 | 2231 | 46% | 598 | 0.268 | 0.215 |
| 4 | 4.67 | 1.645 | ours (final) | 408.2 | 4030 | 84% | 694 | 0.172 | 0.143 |
| 4 | 4.67 | 1.645 | vLLM fused_experts | 435.5 | 3778 | 79% | 696 | 0.184 | 0.153 |
| 16 | 6.54 | 2.304 | stock | 958.9 | 2403 | 50% | 626 | 0.267 | 0.217 |
| 16 | 6.54 | 2.304 | ours (final) | 568.0 | 4056 | 85% | 698 | 0.172 | 0.143 |
| 16 | 6.54 | 2.304 | vLLM fused_experts | 582.6 | 3955 | 82% | 697 | 0.176 | 0.146 |
| 64 | 7.24 | 2.551 | stock | 1013.7 | 2516 | 52% | 669 | 0.254 | 0.208 |
| 64 | 7.24 | 2.551 | ours (final) | 628.1 | 4061 | 85% | 694 | 0.171 | 0.142 |
| 64 | 7.24 | 2.551 | vLLM fused_experts | 611.6 | 4171 | 87% | 694 | 0.166 | 0.138 |

#### End to end, prompt 128 (J per generated token vs expert bytes per generated token)

Expert GB per token = 32 layers x experts touched x 352.3 MB / batch (estimate as above). J/token: section 2 of NUMBERS.md (sections 108/118/121; whole GPU, not only MoE).

| batch | expert GB / token | stock J/token | ours J/token | stock J per expert GB | ours J per expert GB |
|---|---|---|---|---|---|
| 1 | 22.549 | 8.7481 | 4.6008 | 0.388 | 0.204 |
| 4 | 13.163 | 4.1864 | 2.7516 | 0.318 | 0.209 |
| 16 | 4.608 | 1.5918 | 1.1126 | 0.345 | 0.241 |
| 64 | 1.275 | 0.5358 | 0.4496 | 0.420 | 0.353 |
