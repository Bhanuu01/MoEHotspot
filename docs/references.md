# References

BibTeX: [`references.bib`](references.bib). "Checked" = the arXiv abstract page or documentation page was opened on 2026-12-14 and title, authors and venue match. "Standard" = well-known reference, entry written from the published record; re-check page numbers before the final report.

| key | reference | used for | status |
|---|---|---|---|
| `jiang2024mixtral` | Jiang et al., Mixtral of Experts, arXiv:2401.04088, 2024 | the model | standard |
| `kwon2023vllm` | Kwon et al., Efficient Memory Management for LLM Serving with PagedAttention (vLLM), SOSP 2023 | vLLM engine and fused MoE kernel baseline (§110, §117, §122) | standard |
| `vllm2026batchinvariance` | vLLM documentation, "Batch Invariance", docs.vllm.ai/en/stable/features/batch_invariance/ | `VLLM_BATCH_INVARIANT=1`; the page calls it beta and says it may cost performance (§122) | checked |
| `tillet2019triton` | Tillet, Kung, Cox, Triton, MAPL 2019 | our kernels are written in Triton | standard |
| `gale2023megablocks` | Gale et al., MegaBlocks, MLSys 2023, arXiv:2211.15841 | related MoE kernel work | standard |
| `williams2009roofline` | Williams, Waterman, Patterson, Roofline, CACM 52(4), 2009 | the bandwidth-bound view of the MoE layer (§123) | standard |
| `zhang2025dfloat11` | Zhang et al., DFloat11, NeurIPS 2025, arXiv:2504.11651 | prior lossless BF16 compression: entropy-coded exponent, about 70% of original size, bit-identical outputs (§124) | checked |
| `hershcovitch2024zipnn` | Hershcovitch et al., ZipNN, arXiv:2411.05239 (IEEE CLOUD) | prior lossless model compression, often 33% smaller (§124) | checked |
| `fan2026zipserv` | Fan et al., ZipServ, ASPLOS 2026, arXiv:2603.17435 | prior fixed-length lossless format with a fused decompress-GEMM kernel (§124) | checked |
| `ma2026r3` | Ma, Zhang, Zhao, Song, Wang, Sui, Luo, Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers, ICML 2026 (PMLR 306), arXiv:2510.11370 | prior work: routers choose different experts in inference and training; Rollout Routing Replay (R3) replays inference routing in training (§126, §127). The abstract gives no flip rates; no per-layer margin model seen there, so ours is stated "to our knowledge" | checked (abstract page, 2026-12-15) |
| `he2025nondeterminism` | He and Thinking Machines Lab, Defeating Nondeterminism in LLM Inference, Thinking Machines Lab: Connectionism, Sep 2025 | prior work: batch-invariant kernels; bitwise on-policy RL with zero sampler-trainer KL (§125, §127) | checked (blog page, 2026-12-15) |
| `sglang2025deterministic` | The SGLang Team, Towards Deterministic Inference in SGLang and Reproducible RL Training, LMSYS blog, 2025-09-22 | prior work: deterministic inference in SGLang (34.35% average slowdown) and reproducible RL runs (§127) | checked (blog page, 2026-12-15) |
| `zhang2025tbik` | Zhang, Ding, Yuan, Liu, Mao, Xing, Liu, Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch, arXiv:2511.17826 | prior work: tensor-parallel-invariant kernels on both sampler and trainer; bitwise vLLM = FSDP (§127). Our approach changes only the sampler's MoE layer | checked (abstract page, 2026-12-15) |
| `zhong2026vexact` | Zhong, Ling, Pi, Wei, Yu, Fox, Wu, Yu, Diagnosing Training Inference Mismatch in LLM Reinforcement Learning via a Zero-Mismatch Reference, arXiv:2605.14220 | prior work: zero-mismatch reference (VeXact); small token-level mismatch alone can collapse training (§127) | checked (abstract page, 2026-12-15) |
| `yao2025mismatch` | Yao, Liu, Zhang, Dong, Shang, Gao, On the Rollout-Training Mismatch in Modern RL Systems, NeurIPS 2025 Workshop on Efficient Reasoning (poster), openreview.net/forum?id=8MHqvb4lK9 | prior work: rollout engine vs training backend token-probability mismatch makes on-policy RL off-policy; truncated importance sampling (TIS) (§125, §127) | checked (NeurIPS virtual page, 2026-12-15) |
| `zhang2026lr` | Zhang, Li, Liu, Xu, Li, Liu, Li, Beyond Precision: Training-Inference Mismatch is an Optimization Problem and Simple LR Scheduling Fixes It, arXiv:2602.01826 | related work: calls the mismatch an optimization problem; a learning-rate schedule prevents collapse ([related_work.md](related_work.md)) | checked (full text and arXiv record, 2026-12-19) |
| `zhang2026relax` | Zhang, Ning, Yang, Yu, Li, Wu, Liu, Li, Chen, Hu, Zhang, Relax: An Asynchronous Reinforcement Learning Engine for Omni-Modal Post-Training at Scale, arXiv:2604.11554 | related work: a faster replay of expert choices; the same reward curve with and without it ([related_work.md](related_work.md)) | checked (full text and arXiv record, 2026-12-19) |
| `yu2026rethinking` | Yu, Zhao, Li, Yang, Jenkins, Zhang, Killian, Rethinking Training-Inference Mismatch in LLM Reinforcement Learning: Where It Arises and How to Correct It, arXiv:2609.32444 | related work: measures routing in three MoE models; corrects with a capped importance weight ([related_work.md](related_work.md)) | checked (full text and arXiv record, 2026-12-19) |
| `li2026origin` | Li, Zhou, Lan, On the Origin and Evolution of Training-Inference Mismatch in LLM Reinforcement Learning, arXiv:2610.40945 | related work: separates rounding from stale weights, dense models ([related_work.md](related_work.md)) | checked (full text and arXiv record, 2026-12-19) |
| `li2026refresh` | Li, Lu, Gao, Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning, arXiv:2612.02058 | related work: when to refresh the sampler and when to reweight, dense models ([related_work.md](related_work.md)) | checked (full text and arXiv record, 2026-12-19) |
| `muennighoff2024olmoe` | Muennighoff et al., OLMoE: Open Mixture-of-Experts Language Models, arXiv:2409.02060 | the model OLMoE-1B-7B | standard |
| `yang2025qwen3` | Yang et al., Qwen3 Technical Report, arXiv:2505.09388 | the model Qwen3-30B-A3B | standard |
| `cobbe2021gsm8k` | Cobbe et al., Training Verifiers to Solve Math Word Problems (GSM8K), arXiv:2110.14168 | prompts and the training task | standard |
| `shao2024deepseekmath` | Shao et al., DeepSeekMath, arXiv:2402.03300 | GRPO, the training objective (§141, §145) | standard |
| `wolf2020transformers` | Wolf et al., Transformers: State-of-the-Art Natural Language Processing, EMNLP 2020 System Demonstrations, pp. 38-45 | the library the package plugs into | standard |
| `guo2026sonicmoe` | Guo, Mishra, Cheng, Stoica, Dao, SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations, ICLR 2026, arXiv:2512.14080 | MoE kernel baseline, as loaded by Transformers 5.22.2 (§142) | checked (arXiv record and ICLR page, 2026-12-21) |

Other papers named only in the untracked `reports/` note are not checked; check each before any use.
