#!/bin/bash
# Final-numbers refresh, step 0: exactness gates for the final configuration (section 107).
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
python experiments/moe_fused_check.py --tokens 1,2,4,8,16,32,33,48,64,96,128 | tee "logs/refresh_check_${J}.log"
grep -q "for all cases: True" "logs/refresh_check_${J}.log" || { echo "GATE 1 FAILED"; touch queue/STOP; exit 1; }
for spec in "1,2,4,16,64 " "96,128 --keep-grouped-mm-decode"; do
  set -- $spec
  python experiments/mixtral_triton_generation_benchmark.py ${2:-} \
    --execution adaptive-all-fused --adaptive-threshold 128 \
    --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 \
    --batch-sizes "$1" --prompt-length 128 --new-tokens 8 --repeats 1 \
    --time-on-route-variation --output-csv "logs/refresh_validate_b${1//,/-}_${J}.csv"
done | tee "logs/refresh_validate_${J}.log"
passes=$(grep -c "exact BF16-boundary outputs=256/256" "logs/refresh_validate_${J}.log")
echo "Exactness gate: ${passes}/7 batches passed"
[ "$passes" -eq 7 ] || { echo "GATE 2 FAILED"; touch queue/STOP; exit 1; }
