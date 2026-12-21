#!/bin/bash
# Final configuration after sections 102/104/105, in the worker allocation:
# hybrid@adaptive-all-fused/128+graph (small-tc-fused 1-2 rows, fused 3-128, stock above;
# prefill above 64 rows on stock), tuned defaults in code. Gates, then end to end.
set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
cp staged/moe_fixed_triton_baseline.py experiments/moe_fixed_triton_baseline.py

echo "### Gate 1: bitwise, fused vs grouped-small 1-128 tokens (1-2 row path: gate 2 and section 105)"
python experiments/moe_fused_check.py --tokens 1,2,4,8,16,32,33,48,64,96,128 | tee "logs/final_check_${J}.log"
grep -q "for all cases: True" "logs/final_check_${J}.log" || { echo "GATE 1 FAILED"; exit 1; }

echo "### Gate 2: route-locked replay, adaptive-all-fused threshold 128"
for spec in "1,2,4,16,64 " "96,128 --keep-grouped-mm-decode"; do
  set -- $spec
  python experiments/mixtral_triton_generation_benchmark.py ${2:-} \
    --execution adaptive-all-fused --adaptive-threshold 128 \
    --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 \
    --batch-sizes "$1" --prompt-length 128 --new-tokens 8 --repeats 1 \
    --time-on-route-variation --output-csv "logs/final_validate_b${1//,/-}_${J}.csv"
done | tee "logs/final_validate_${J}.log"
passes=$(grep -c "exact BF16-boundary outputs=256/256" "logs/final_validate_${J}.log")
echo "Exactness gate: ${passes}/7 batches passed"
[ "$passes" -eq 7 ] || { echo "GATE 2 FAILED"; exit 1; }

echo "### End to end: final vs section-99 configuration and stock, 3 processes"
IMPLS=stock-default,stock-grouped_mm+graph,hybrid@adaptive-mix-fused/16+graph,hybrid@adaptive-all-fused/128+graph
for R in 1 2 3; do
  echo "### Process repeat $R"
  python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
    --batch-sizes 1,4,16,64,128 --prompt-length 128 --new-tokens 64 --repeats 3 \
    --output-csv "logs/final_e2e_p128_r${R}_${J}.csv" || true
done
