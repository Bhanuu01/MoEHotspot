#!/bin/bash
# Section 119 (owner's request 2026-12-13): exactness stress test, ours vs stock bitwise, rows 1-256,
# all 32 layers, both route sorts, 8 input kinds, 4 routings, real prefill/decode calls, grouped_mm and
# batched_mm. Second pass: Triton FP fusion off (TRITON_DEFAULT_FP_FUSION=0), layer 15, rows <= 32,
# in its own Triton cache so no fused build is reused.
set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
nvidia-smi --query-gpu=name,memory.total --format=csv
P=logs/stress_${J}
mkdir -p $P
python experiments/moe_exact_stress.py --json $P/stress_main.json 2>&1 | tee $P/stress_main.log
TRITON_DEFAULT_FP_FUSION=0 TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_nofusion \
  python experiments/moe_exact_stress.py --full-layers 15 --max-rows 32 --real-batches 1,2,8 \
  --json $P/stress_nofusion.json 2>&1 | tee $P/stress_nofusion.log
