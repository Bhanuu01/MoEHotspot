#!/bin/bash
# Extension requested 2026-12-12: prompt 1024, batches up to 128 at prompts 512/1024/2048,
# long context (8192 at batch 1-8, 32768 at batch 1), and prompt 128 at batch 192/256 (above the
# 128-row hand-over; merged from the former 47b_beyond128). Stock / stock+graph / final, 3 processes.
# Each large prefill is in its own process, so an out-of-memory failure stays local.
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
  for spec in "512 32,64" "512 128" "1024 32,64" "1024 128" \
              "2048 16,32" "2048 64" "2048 128" "8192 1,2,4,8" "32768 1" "128 192,256"; do
    set -- $spec
    python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" $SAVE \
      --batch-sizes "$2" --prompt-length $1 --new-tokens 64 --repeats 3 \
      --output-csv "logs/refresh_ext_p${1}_b${2//,/-}_r${R}_${J}.csv" || true
  done
done
