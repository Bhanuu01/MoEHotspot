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

Not cited (named only in the untracked `reports/` note, not checked): the deterministic-inference and MoE-RL papers listed there. Check each before any use.
