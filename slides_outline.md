# MoEHotspot: final presentation outline (draft)

NYU SAI Lab final presentation, 2026-12-16, about 20 min plus 5 min Q&A. Rubric order: introduction, background, methodology, evaluation, conclusion. Every number below is taken from `MoEHotspot_Torch_Setup.md`; the section is given in brackets. All measurements are on one NVIDIA H200 with Mixtral-8x7B-Instruct in BF16.

This is a draft for review. Wording and layout are still to be decided with the presenter.

---

## 1. Title (0:30)
- MoEHotspot: exact, fast decoding for Mixture-of-Experts models on one GPU
- Name, course, date

## 2. Problem and motivation (1:30)
- MoE models (Mixtral-8x7B: 47B parameters, 2 of 8 experts per token) are cheap per token in FLOPs but expensive to serve. Each decode step must read the selected experts' weights from GPU memory.
- On one H200, stock Transformers decodes at 32 ms per token at batch 1, using about 17% of the memory-bandwidth limit [§91, estimate].
- Goal: make decode faster **without changing a single output bit**, so that it is a drop-in replacement.

## 3. Why decode MoE is slow (background) (1:30)
- Decode makes each MoE call tiny: rows = batch size (1-16 typically), and 256+ rows only in prefill.
- Stock grouped_mm and padded GEMM tiles waste work at 1-16 rows. Per-step kernel launches and host syncs dominate at batch 1.
- Figure idea: rows per MoE call, decode vs prefill.

## 4. Related work (1:00)
- vLLM fused MoE kernel (Triton): fast, but not bit-exact (relative error ~3e-3) [§92, §99].
- MegaBlocks (block-sparse MoE training), CUDA graphs, Triton.
- Our angle: exact at the BF16 boundary, single GPU, works inside stock Transformers.

## 5. Method overview: the hybrid (1:30)
- Prefill stays on stock (cuBLAS grouped_mm). Decode runs on our Triton kernels, and every decode step is captured once into a CUDA graph.
- Diagram: router → dispatch on row count → kernel → combine.

## 6. Method: kernels and adaptive dispatch (2:00)
- 1-2 rows: per-route small kernel (small-tc).
- 3-32 rows: fused kernel. It sorts routes by expert, computes gate+up with SwiGLU in the epilogue, then down-projection with FP32 combine, in 4 launches [§93].
- 33-128 rows: grouped kernel. Above 128 rows: stock.
- The choice depends only on the row count, which is known before launch, so dispatch is graph-safe with no GPU→CPU sync.
- The thresholds are measured [§96 rows sweep] and explained by a cost model [§97].

## 7. Method: how exactness is kept and checked (1:30)
- Same rounding points as stock (BF16 after each GEMM, FP32 combine), so every path gives identical bits.
- Three checks:
  1. All paths are bitwise equal at 1-2048 rows [§96].
  2. Route-locked replay: all 256 real stock expert calls are reproduced bit for bit at batch 1-128 [§96, §99].
  3. Teacher-forced quality: 100% top-1 agreement, with KL at the stock-vs-stock noise level [§99].

## 8. Evaluation setup (0:45)
- One H200 (143 GB), torch 2.15, Transformers 5.22.2, Triton 3.9.
- Baselines: stock Transformers; stock + CUDA graph (fair, graph-captured); vLLM's MoE kernel (per layer).
- Each point is the median of 5 fresh processes, with min-max shown [§99].

## 9. Headline result: end to end (2:00)
- Figure: `results/plots/report_e2e_errorbars_h200.png`.
- 1.31-2.96x faster than stock and 1.23-1.54x faster than graph-captured stock, in end-to-end time, at every point (prompts 128/512/2048, batch 1-16) [§99].
- Run-to-run spread of our TPOT is at most 0.41%, so the smallest win (1.23x) is far outside noise.
- Larger batches: 1.50x / 1.27x / 1.15x vs stock at batch 32 / 64 / 128 [§96].

## 10. Ablation: what each idea contributes (1:30)
- Figure: `results/plots/ablation_h200.png` [§100].
- CUDA graphs: −57% TPOT at batch 1. Small-batch kernels: −43% at batch 1, −10 to −18% at batch 4-16. Fusion plus tuning: a further −4 to −6% at batch 4-16. Stock prefill: TTFT up to 2.1x better than Triton prefill.

## 11. Versus vLLM's MoE kernel (1:30)
- Per layer, real Mixtral calls, 5 captures each [§99, §96]:
  - batch 1: vLLM is 6-7% faster;
  - batch 2: tie;
  - **batch 4-32: ours is 2-6% faster**, with ranges that do not overlap;
  - batch 64-128: vLLM is faster.
- Ours is bit-exact; vLLM is not.

## 12. Serving and energy (1:30)
- Serving simulation, Poisson arrivals: p99 latency at 1 req/s is 4.2 s vs 11.0 s (stock+graph) and 16.0 s (stock); throughput at 4 req/s is +23% / +37% [§95].
- Energy: 30-45% less GPU energy per generated token than stock, and 28-32% less than stock+graph [§101]. Figure: `results/plots/energy_h200.png`.

## 13. Scaling limits and the cost model (1:00)
- Rows sweep to 2048: our kernels win up to 128 rows; stock wins from 256 (prefill sizes) [§96].
- Cost model (bytes + fixed + per-route terms): its predicted switch to stock is 161-196 rows, inside the measured 129-256; its policy is within 3.6% of the oracle on held-out sizes [§97].
- Figure: `results/plots/cost_model_rows_train1024_h200.png`.

## 14. Limitations and conclusion (1:00)
- Limitations:
  - One model, one GPU type.
  - Static batching only.
  - vLLM compared per layer, not end to end.
  - Prefill is not accelerated (best Triton tiling reaches 0.92-0.96x of stock) [§98].
  - Stock's own tokens vary at large batches, so the replay check is the exactness evidence there.
- Conclusion: an exact, drop-in MoE decode path. It is 1.31-2.96x faster end to end at batch 1-16 (1.15x at batch 128), beats vLLM's kernel at batch 4-32, and uses 30-45% less energy per token.

---

## Backup slides (for Q&A)
- Roofline estimate: our decode reaches 45-74% of the bandwidth floor vs 16-48% for stock [§91].
- Why batched_mm OOMs at batch 128: stock copies expert weights per route (56 GiB) [§96].
- Prefill tile sweep table [§98].
- Quality table (KL, NLL) [§99].
- Per-layer vLLM table with min-max ranges [§99].
