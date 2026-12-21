#!/bin/bash
# Section 102 follow-up (runs inside the worker allocation): hybrid limit 128 for decode
# and 64 for prefill ("split") vs limit 64 and limit 128 for both. 3 processes each.
set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
for R in 1 2 3; do
  for V in "L64 64 0" "L128 128 0" "split 128 64"; do
    set -- $V
    echo "### repeat $R variant $1"
    python experiments/mixtral_cuda_graph_decode_benchmark.py \
      --implementations stock-default,hybrid@adaptive-mix-fused/32+graph \
      --hybrid-max-rows $2 --hybrid-prefill-max-rows $3 \
      --batch-sizes 1,128 --prompt-length 128 --new-tokens 64 --repeats 3 \
      --output-csv "logs/limitsplit_${1}_r${R}_${J}.csv" || true
  done
done
