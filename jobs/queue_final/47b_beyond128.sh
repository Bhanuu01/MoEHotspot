#!/bin/bash
# Batches above the hand-over (128 rows): prompt 128 at batch 192 and 256, where the final
# configuration runs stock's MoE in decode. Expect final = stock+graph. 3 processes.
set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
if nvidia-smi --query-gpu=power.draw.instant --format=csv,noheader,nounits >/dev/null 2>&1; then
  export MOE_POWER_FIELD=power.draw.instant; else export MOE_POWER_FIELD=power.draw; fi
FINAL=hybrid@adaptive-all-fused/128+graph
IMPLS=stock-default,stock-grouped_mm+graph,$FINAL
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
for R in 1 2 3; do
  echo "### Process repeat $R"
  SAVE=""; [ "$R" -eq 1 ] && SAVE="--save-tokens logs/tokens_${J}"
  python mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" $SAVE \
    --batch-sizes 192,256 --prompt-length 128 --new-tokens 64 --repeats 3 \
    --output-csv "logs/refresh_ext_p128_b192-256_r${R}_${J}.csv" || true
done
