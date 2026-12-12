#!/bin/bash
# Serving simulation (section 95 setup) with the final configuration. Batches are <=16, so
# --hybrid-max-rows 64 keeps every prefill (>=128 rows) on stock, as in the final config.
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
python mixtral_serving_sim.py --hybrid-max-rows 64 \
  --implementations "$IMPLS" --rates 0.5,1,2,4 --requests 64 --output-csv "logs/refresh_serving_${J}.csv"
touch queue/STOP
