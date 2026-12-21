#!/bin/bash
# Energy extension: the speed-table points not covered by 42_energy, same method, 3 processes.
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
  for spec in "128 8,32,96" "512 1,2,4,16" "1024 2,8,16" "2048 1,2,4,8"; do
    set -- $spec
    tag=p$1
    python experiments/mixtral_cuda_graph_decode_benchmark.py --energy --implementations "$IMPLS" \
      --batch-sizes "$2" --prompt-length $1 --new-tokens 256 --repeats 3 \
      --output-csv "logs/refresh_energyext_${tag}_r${R}_${J}.csv" || true
  done
done
