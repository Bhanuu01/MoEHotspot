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
| `yao2025offpolicy` | Yao et al., "Your Efficient RL Framework Secretly Brings You Off-Policy RL Training", blog, 2025, fengyao.notion.site/off-policy-rl; reportedly also "On the Rollout-Training Mismatch in Modern RL Systems", NeurIPS 2025 workshop | prior work: rollout-training log-prob gap, truncated importance sampling (§125, §127) | **not verified** (the page did not render and the OpenReview search returned nothing readable; the URL is linked from the Thinking Machines and LMSYS posts). Verify title, authors and venue before citing |

Other papers named only in the untracked `reports/` note are not checked; check each before any use.
