#!/bin/bash
# Section 121 (owner's request 2026-12-13): counting route sort becomes the default above 64 rows
# (MOE_ROUTE_SORT=auto). Gates, then re-measure only the final-table rows with more than 64 decode
# rows that reach our kernels: speed at p128 b96/b128 (5 processes, as section 107) and p512 b128
# (3 processes, as section 113); energy at the same three points (3 processes, as sections 108/114/118).
# Same commands and settings as the original steps (41, 47, 42/48b/51). A failed gate stops the step.
set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
unset MOE_ROUTE_SORT   # the code default ("auto") is what is measured
if nvidia-smi --query-gpu=power.draw.instant --format=csv,noheader,nounits >/dev/null 2>&1; then
  export MOE_POWER_FIELD=power.draw.instant; else export MOE_POWER_FIELD=power.draw; fi
FINAL=hybrid@adaptive-all-fused/128+graph
IMPLS=stock-default,stock-grouped_mm+graph,$FINAL
P=logs/counting_${J}
mkdir -p $P
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
# Gate 1: pairs, counting and auto all equal the stable sort (2-512 routes)
python experiments/moe_route_sort_check.py | tee $P/sort_check.log
grep -q "identical for all cases: True" $P/sort_check.log || { echo "GATE 1 FAILED"; exit 1; }
# Gate 2: fused kernels bitwise equal, all row counts up to 128
python experiments/moe_fused_check.py --tokens 1,2,4,8,16,32,33,48,64,65,96,128 | tee $P/fused_check.log
grep -q "for all cases: True" $P/fused_check.log || { echo "GATE 2 FAILED"; exit 1; }
# Gate 3: route-locked all-layer replay vs stock, around and above the switch
for spec in "1,16,64 " "96,128 --keep-grouped-mm-decode"; do
  set -- $spec
  python experiments/mixtral_triton_generation_benchmark.py ${2:-} \
    --execution adaptive-all-fused --adaptive-threshold 128 \
    --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 \
    --batch-sizes "$1" --prompt-length 128 --new-tokens 8 --repeats 1 \
    --time-on-route-variation --output-csv "$P/validate_b${1//,/-}.csv"
done 2>&1 | tee $P/validate.log
passes=$(grep -c "exact BF16-boundary outputs=256/256" $P/validate.log)
echo "Replay gate: ${passes}/5 batches passed"
[ "$passes" -eq 5 ] || { echo "GATE 3 FAILED"; exit 1; }
# Gate 4: batch invariance across the 64 -> 65 row switch (as section 120)
python experiments/moe_batch_invariance.py --json $P/batch_invariance.json 2>&1 | tee $P/batch_invariance.log
# Speed (64 new tokens)
for R in 1 2 3 4 5; do
  echo "### Process repeat $R"
  SAVE="--save-tokens $P/tokens_r${R}"
  python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" $SAVE \
    --batch-sizes 96,128 --prompt-length 128 --new-tokens 64 --repeats 3 \
    --output-csv "$P/speed_p128_b96-128_r${R}.csv" || true
  if [ "$R" -le 3 ]; then
    python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" $SAVE \
      --batch-sizes 128 --prompt-length 512 --new-tokens 64 --repeats 3 \
      --output-csv "$P/speed_p512_b128_r${R}.csv" || true
  fi
done
# Energy (256 new tokens), one process per point
for R in 1 2 3; do
  echo "### Energy process repeat $R"
  for spec in "128 96" "128 128" "512 128"; do
    set -- $spec
    python experiments/mixtral_cuda_graph_decode_benchmark.py --energy --implementations "$IMPLS" \
      --batch-sizes "$2" --prompt-length $1 --new-tokens 256 --repeats 3 \
      --output-csv "$P/energy_p${1}_b${2}_r${R}_${J}.csv" || true
  done
done
