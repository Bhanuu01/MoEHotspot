#!/bin/bash
# Section 116: counting route sort (MOE_ROUTE_SORT=counting) vs the all-pairs sort (default).
# Section 115 found the all-pairs sort takes 75-94 us per layer at 192-256 routes (batch 96-128).
# Gates first; each failure stops this script (the default stays the all-pairs sort).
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
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
P=logs/routesort_${J}
mkdir -p $P

echo "### Gate 1: counting sort = all-pairs sort = torch stable sort (2-512 routes)"
python experiments/moe_route_sort_check.py | tee $P/sort_check.log
grep -q "identical for all cases: True" $P/sort_check.log || { echo "GATE 1 FAILED"; exit 1; }

export MOE_ROUTE_SORT=counting
echo "### Gate 2: bitwise kernel check with the counting sort"
python experiments/moe_fused_check.py --tokens 1,2,4,8,16,32,33,48,64,96,128 | tee $P/fused_check.log
grep -q "for all cases: True" $P/fused_check.log || { echo "GATE 2 FAILED"; exit 1; }

echo "### Gate 3: route-locked replay, 256 real calls per batch, counting sort"
for spec in "1,2,4,16,48,64 " "96,128 --keep-grouped-mm-decode"; do
  set -- $spec
  python experiments/mixtral_triton_generation_benchmark.py ${2:-} \
    --execution adaptive-all-fused --adaptive-threshold 128 \
    --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 \
    --batch-sizes "$1" --prompt-length 128 --new-tokens 8 --repeats 1 \
    --time-on-route-variation --output-csv "$P/validate_b${1//,/-}.csv"
done | tee $P/validate.log
passes=$(grep -c "exact BF16-boundary outputs=256/256" $P/validate.log)
echo "Gate 3: ${passes}/8 batches passed"
[ "$passes" -eq 8 ] || { echo "GATE 3 FAILED"; exit 1; }

echo "### Per layer: real calls b48-128, ours with each sort vs vLLM"
CAP=/scratch/$USER/moehotspot/routesort_capture_${J}.pt
unset MOE_ROUTE_SORT
python experiments/moe_layer_capture_bench.py --batch-sizes 48,64,96,128 --threshold 16 \
  --fused-execution adaptive-all-fused --fused-threshold 128 --captures 5 --save "$CAP" || exit 1
MOE_ROUTE_SORT=pairs python experiments/moe_planA_diag.py --load "$CAP" --impl ours --json "$P/diag_pairs.json"
MOE_ROUTE_SORT=counting python experiments/moe_planA_diag.py --load "$CAP" --impl ours --json "$P/diag_counting.json"
deactivate
source venv_vllm/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/moehotspot/cache_home XDG_CONFIG_HOME=/scratch/$USER/moehotspot/config_home
TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm HOME=/scratch/$USER/moehotspot/home_vllm \
  python experiments/moe_planA_diag.py --load "$CAP" --impl vllm --json "$P/diag_vllm.json"
deactivate
rm -f "$CAP"
source venv/bin/activate

echo "### End to end: stock+graph and final with each sort, 3 processes"
for R in 1 2 3; do
  echo "### Process repeat $R"
  for spec in "128 64,96,128" "512 96,128" "1024 96"; do
    set -- $spec
    MOE_ROUTE_SORT=pairs python experiments/mixtral_cuda_graph_decode_benchmark.py \
      --implementations "stock-grouped_mm+graph,$FINAL" --batch-sizes "$2" --prompt-length $1 \
      --new-tokens 64 --repeats 3 --save-tokens "$P/tokens_pairs_r$R" \
      --output-csv "$P/e2e_pairs_p$1_r$R.csv" || true
    MOE_ROUTE_SORT=counting python experiments/mixtral_cuda_graph_decode_benchmark.py \
      --implementations "stock-grouped_mm+graph,$FINAL" --batch-sizes "$2" --prompt-length $1 \
      --new-tokens 64 --repeats 3 --save-tokens "$P/tokens_counting_r$R" \
      --output-csv "$P/e2e_counting_p$1_r$R.csv" || true
  done
done
