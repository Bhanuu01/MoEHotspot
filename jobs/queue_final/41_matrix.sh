#!/bin/bash
# Final-numbers refresh: end-to-end matrix, stock / stock+graph / final, 5 processes.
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
for R in 1 2 3 4 5; do
  echo "### Process repeat $R"
  SAVE=""; [ "$R" -eq 1 ] && SAVE="--save-tokens logs/tokens_${J}"
  for spec in "128 1,2,4,8,16" "512 1,2,4,8,16" "1024 1,2,4,8,16" "2048 1,2,4,8" "128 32,64,96,128"; do
    set -- $spec
    tag=p$1; [ "$2" = "32,64,96,128" ] && tag=p${1}big
    python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" $SAVE \
      --batch-sizes "$2" --prompt-length $1 --new-tokens 64 --repeats 3 \
      --output-csv "logs/refresh_e2e_${tag}_r${R}_${J}.csv" || true
  done
done
