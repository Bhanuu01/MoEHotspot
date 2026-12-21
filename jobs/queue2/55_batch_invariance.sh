#!/bin/bash
# Section 120 (owner's request 2026-12-13): batch invariance of a row's MoE output, ours vs stock
# grouped_mm vs stock batched_mm, real decode rows, layers 0/15/31, batches 2-128, random placements.
set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
nvidia-smi --query-gpu=name,memory.total --format=csv
P=logs/batchinv_${J}
mkdir -p $P
python experiments/moe_batch_invariance.py --json $P/batch_invariance.json 2>&1 | tee $P/batch_invariance.log
