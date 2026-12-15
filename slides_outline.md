# MoEHotspot: final presentation outline (draft)

NYU SAI Lab final presentation, 2026-12-16, about 20 min plus 5 min Q&A. Rubric order: introduction, background, methodology, evaluation, conclusion. Every number below is taken from `MoEHotspot_Torch_Setup.md` (final numbers: sections 107-120, collected in `results/NUMBERS.md`); the section is given in brackets. All measurements are on one NVIDIA H200 with Mixtral-8x7B-Instruct in BF16.

This is a draft for review. Wording and layout are still to be decided with the presenter.

---

## 1. Title (0:30)
- MoEHotspot: exact, fast decoding for Mixture-of-Experts models on one GPU
- Name, course, date

## 2. Problem and motivation (1:30)
- MoE models (Mixtral-8x7B: 47B parameters, 2 of 8 experts per token) are cheap per token in FLOPs but expensive to serve. Each decode step must read the selected experts' weights from GPU memory.
- On one H200, stock Transformers decodes at 32.93 ms per token at batch 1 [§107]; its MoE layer reads expert weights at only 42-52% of the 4.8 TB/s memory-bandwidth limit [§123].
- Goal: make decode faster **without changing a single output bit**, so that it is a drop-in replacement.

## 3. Why decode MoE is slow (background) (1:30)
- Decode makes each MoE call tiny: rows = batch size (1-16 typically), and 256+ rows only in prefill.
- Stock grouped_mm and padded GEMM tiles waste work at 1-16 rows. Per-step kernel launches and host syncs dominate at batch 1.
- Figure idea: rows per MoE call, decode vs prefill.

## 4. Related work (1:00)
- vLLM fused MoE kernel (Triton): fast, but not bit-exact (relative L2 error 2.1e-3 to 3.3e-3) [§110].
- MegaBlocks (block-sparse MoE training), CUDA graphs, Triton.
- Deterministic / batch-invariant inference: vLLM's batch-invariant mode is consistent with itself but not equal to Transformers, and 1.24-1.87x slower than ours per MoE call [§122].
- Lossless BF16 weight compression (context for future work): DFloat11 (NeurIPS 2025), ZipNN (IEEE CLOUD), ZipServ (ASPLOS 2026) [§124].
- Our angle: exact at the BF16 boundary, single GPU, works inside stock Transformers.

## 5. Method overview: the hybrid (1:30)
- Prefill stays on stock (cuBLAS grouped_mm). Decode runs on our Triton kernels, and every decode step is captured once into a CUDA graph.
- Diagram: router → dispatch on row count → kernel → combine.

## 6. Method: kernels and adaptive dispatch (2:00)
- 1-2 rows: fused per-route small kernel (small-tc-fused) [§105].
- 3-128 rows: fused kernel. It sorts routes by expert, computes gate+up with SwiGLU in the epilogue, then down-projection with FP32 combine [§93]; above 64 routes it uses a tall tile-parallel grid [§104]. Route sort: O(routes²) all-pairs at ≤ 64 rows, O(experts × routes) counting sort above (same stable order, so exact) [§116, §121].
- Above 128 rows in decode (and above 64 rows in prefill): stock.
- The choice depends only on the row count, which is known before launch, so dispatch is graph-safe with no GPU→CPU sync.
- The thresholds are measured [§96 rows sweep] and explained by a cost model [§97].

## 7. Method: how exactness is kept and checked (1:30)
- Same rounding points as stock (BF16 after each GEMM, FP32 combine), so every path gives identical bits.
- Checks:
  1. All of our paths are bitwise equal to each other at 1-2048 rows [§96].
  2. Route-locked replay: all 256 real stock expert calls are reproduced bit for bit at batch 1-128 [§107, §116].
  3. Stress test: 0 of 72,640 cases differ from stock in any bit (every row count, all 32 layers, cancellation/subnormal/Inf/NaN inputs); 0 of 8,256 with Triton FP fusion off [§119].
  4. Batch invariance: a row's output never changed with batch size or position, 0 of 2,880 placements [§120].
     - vLLM's MoE kernel is batch-invariant too, but not equal to stock in either mode (1 of 384 rows bit-identical, rel. error 3e-3); its batch-invariant mode costs 1.24-1.87x our time per call [§122].
     - 2×2 for the slide: batch-invariant? ours yes, stock yes, vLLM default yes, vLLM BI mode yes. Equal to stock Transformers? only ours.
  5. Teacher-forced quality: 100% top-1 agreement, with KL at the stock-vs-stock noise level [§99].
- Equality with cuBLAS is verified empirically, not proven (cuBLAS is closed source).

## 8. Evaluation setup (0:45)
- One H200 (143 GB), torch 2.15, Transformers 5.22.2, Triton 3.9.
- Baselines: stock Transformers; stock + CUDA graph (fair, graph-captured); vLLM's MoE kernel (per layer).
- Each point is the median of 5 fresh processes (3 for the extension points), with min-max shown [§107, §113].

## 9. Headline result: end to end (2:00)
- Figures: `results/plots/refresh_e2e_errorbars_h200.png`, `results/plots/refresh_speed_all_h200.png`.
- Prompt 128, batch 1-128: time per output token 1.31-3.38x lower than stock and 1.24-1.59x lower than graph-captured stock [§107, §121].
- Prompts 512-2048: 1.16-3.34x vs stock; prompt 8192: 1.22-2.11x; prompt 32768: 1.24x [§107, §113, §121].
- Batch 192/256: ours hands over to stock above 128 rows, so it equals stock + CUDA graph (1.00x) [§113].
- Time to first token within 2.1% of stock [§107].

## 10. Ablation: what each idea contributes (1:30)
- Figure: `results/plots/refresh_ablation_h200.png` [§109].
- CUDA graphs: −56% TPOT at batch 1. Small-batch kernels: −43% at batch 1, −10 to −18% at batch 4-16. Fusion: −2.5 to −3.1% and launch tuning a further −1.6 to −4.0% at batch 4-16. Fused kernel for 33-128 rows: −9.8% / −7.3% at batch 64 / 128. Fused 1-2 row path: −6.6% at batch 1. Stock prefill: no TPOT change, lower total time at longer prompts.

## 11. Versus vLLM's MoE kernel (1:30)
- Per layer, real Mixtral calls, 5 captures each [§110]:
  - **batch 1-32 and 96: ours is faster** (vLLM takes 1.02-1.08x our time; 1.14-1.17x at batch 96 with the counting sort [§116]);
  - batch 48-64: vLLM is faster (0.95-0.98x our time); batch 128: 0.88-0.96x with the old sort, 0.98-1.07x with the counting sort [§110, §116].
- Ours is bit-exact; vLLM is not.
- vLLM's whole engine end to end is faster than ours at every point (ours takes 1.12-3.17x its time per token), and not bit-exact [§117].

## 12. Serving and energy (1:30)
- Serving simulation, Poisson arrivals: throughput 1.06x / 1.17x / 1.17x / 1.37x of stock at 0.5 / 1 / 2 / 4 req/s; median end-to-end latency 2.18 s vs 8.59 s (stock) at 1 req/s [§111].
- Energy per generated token at all 37 points that fit in memory: 0.53-0.94x of stock at prompts 128-2048 × batch 1-128, 0.67-0.89x at prompts 8192-32768 [§108, §114, §118]. Figure: `results/plots/refresh_energy_all_h200.png`.

- Why it is fast: per MoE call ours reads expert weights at 84-85% of peak bandwidth (stock 42-52%, vLLM 79-87%) and uses 0.16-0.17 J per GB (stock 0.25-0.27). Figure: `results/plots/roofline_h200.png` [§123].

## 13. Scaling limits and the cost model (1:00)
- Rows sweep to 2048: our kernels win up to 128 rows; stock wins from 256 (prefill sizes) [§96].
- Cost model (bytes + fixed + per-route terms): its predicted switch to stock is 161-196 rows, inside the measured 129-256; its policy is within 3.6% of the oracle on held-out sizes [§97].
- Figure: `results/plots/cost_model_rows_train1024_h200.png`.

## 14. Limitations and conclusion (1:00)
- Limitations:
  - One model, one GPU type.
  - Static batching only.
  - vLLM's engine is faster end to end; ours is a drop-in MoE layer for Transformers, not a serving engine [§117].
  - Prefill is not accelerated (best Triton tiling reaches 0.92-0.96x of stock) [§98].
  - Stock's own tokens vary at large batches, so the replay check is the exactness evidence there.
- Future work: the layer is memory-bound, so the next gain is fewer bytes. Expert weights compress losslessly to about 10.6 bits (12-bit fixed format: 0.0073% escapes); bound if decoding were free: 1.17-1.24x at batch 1. A compressed-weight kernel that stays bit-exact [§124].
- Conclusion: an exact, drop-in MoE decode path. It is 1.31-3.38x faster than stock per output token at prompt 128 × batch 1-128, beats vLLM's MoE kernel at batch 1-32 and 96, and uses 0.53-0.94x of stock's energy per token [§107, §110, §118].

---

## Backup slides (for Q&A)
- Measured MoE bandwidth: ours 75-81% of HBM peak at batch 1-16, stock 44-46% [§103].
- Bandwidth and energy per GB per kernel path, table [§123]; weight entropy table [§124].
- Why batched_mm OOMs at batch 128: stock copies expert weights per route (56 GiB) [§96].
- Prefill tile sweep table [§98].
- Quality table (KL, NLL) [§99].
- Per-layer vLLM table with min-max ranges [§110].
- Counting route sort (default above 64 rows): exact, 3.3-5.6% faster per output token at batch 96/128 [§116, §121].
- Why exactness matters for RL [§127]: stock's own decode is not repeatable under PyTorch's default attention choice; with one SDPA backend pinned (no cost), our sampler = stock bitwise end to end on 128 GSM8K prompts and has zero mismatch vs a decode-mode trainer (vLLM default / batch-invariant: 2.8e-2 mean per token). Vs a one-pass trainer all samplers differ; 1.8% of routing decisions flip, 0.7% in layers 0-9 to 3.0-3.1% in 22-31. Figure: `results/plots/rl_study_h200.png`.
- Out-of-memory points (prompt 1024 × 128, prompt 2048 × 64/128): stock's one-shot prefill [§113].
