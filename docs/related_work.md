# Related work: the sampler/trainer mismatch

Eight papers, full text from arXiv, read on 2026-12-19; numbers below were checked against that text. Values shown only in
figures are left out. "-" means we found no statement about it in the paper.

| paper | models, GPUs | what it changes | equal in every bit? | cost it reports | training result it reports |
|---|---|---|---|---|---|
| VeXact, [2605.14220](https://arxiv.org/abs/2605.14220) | Qwen3-30B-A3B; Qwen3-1.7B, Llama-3.2-1B; H100 | one Hugging Face-based model on both sides, fixed-tile kernels for matmul, RMSNorm, attention and fused MoE | yes: its sampler and the FSDP trainer | no number ("trades performance") | MoE: validation reward 0.534, against 0.067 with vLLM, which degrades after step 280 |
| TBIK, [2511.17826](https://arxiv.org/abs/2511.17826) | four dense models up to 32B; L40S, RTX PRO 6000, H20 | reductions that do not depend on the number of GPUs, on top of batch-invariant kernels | yes: 1 to 8 GPUs, and vLLM against FSDP | 22-63% end to end; its matmul reaches 63% of cuBLAS | GSM8K 0.73, against 0.60 with stock BF16 (Qwen3-1.7B) |
| R3, [2510.11370](https://arxiv.org/abs/2510.11370) | Qwen3-30B-A3B, DeepSeek-V2-Lite, Mixtral, Moonlight | the trainer replays the sampler's expert choices | no | about 3% | plain GRPO collapses without it (best score 48.8), not with it (68.1); one run each |
| Relax, [2604.11554](https://arxiv.org/abs/2604.11554) | Qwen3-30B-A3B; H800 | a faster R3; FP16 as an option | no | +1.9% | the same reward curve with and without R3 |
| Yu et al. (CIS), [2609.32444](https://arxiv.org/abs/2609.32444) | Qwen1.5-MoE, DeepSeek-V2-Lite, Qwen3-30B-A3B; A100 | a capped importance weight | no | +3.2% | +1.3 to +3.8 points over no correction, 3 seeds |
| Li et al., [2610.40945](https://arxiv.org/abs/2610.40945) | dense Qwen3 to 8B | separates rounding from stale weights, corrects each | no | - | helps with stale or quantized samplers |
| Li et al. (Grace), [2612.02058](https://arxiv.org/abs/2612.02058) | dense Qwen3 to 8B | decides when to refresh the sampler and when to reweight | no | - | four seeds; equal to the method above in asynchronous settings (p = 0.28) |
| Zhang et al., [2602.01826](https://arxiv.org/abs/2602.01826) | dense Qwen3 4B, 8B; H100 | a learning-rate schedule | no | - | prevents collapse; FP16 alone does not |

## What is not new here

- A bit-equal sampler and trainer for an MoE model on Hugging Face code: VeXact has it, with its own fused MoE kernels.
- Batch-invariant kernels (He and Thinking Machines Lab, 2025; vLLM and SGLang have such modes). We measured vLLM's: its decoding
  equals its own one pass in every token on all three models, but not a Transformers trainer's (log section 149).
- That replaying expert choices leaves part of the gap. R3's own table leaves 48% of the KL on Mixtral and 51% on
  Qwen3-30B-A3B (29% on DeepSeek-V2-Lite, 52% on Moonlight); Relax removes about 38% of the log-prob difference.

## What we found in none of the eight

- **Which operations cause it.** The papers name causes (kernels, reduction order, precision, routing) and R3 and Yu et al.
  measure routing. None switches attention, norms, projections, router and experts one by one. We do, on three models: two
  operations, the attention projections and RMSNorm, carry the whole difference between one pass and decoding one
  sequence at a time, and routing follows from them. Yu et al. say that such a causal split was outside their scope.
- **That the cause depends on the GPU type.** On an A100 and L40S the expert layer is a third cause, because PyTorch's
  fixed-tile `grouped_mm` kernel exists only for newer GPUs.
- **The price inside plain Transformers:** 0.94-1.12x stock's scoring time on an H200. On an A100 or L40S it was not measured and must be much higher: our expert
  kernels take up to 11.6x and 17.2x stock's time on prompts there (log section 148). VeXact gives no number; TBIK and SGLang report
  slowdowns of 22-63% and 34%, for serving engines and other tasks, so the numbers cannot be compared directly.

## Where our result differs

VeXact and R3 report runs that degrade or collapse without their fix. Our two GRPO experiments (OLMoE-1B-7B, 200 steps, 5 seeds) show no
measurable effect, and Relax shows none either. Ours are shorter, on a smaller model and with sampler and trainer in the same
library, where the mismatch is about 0.6 of one policy update. They do not contradict a collapse at larger scale.
