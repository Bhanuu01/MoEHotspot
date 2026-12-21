#!/bin/bash
# Section 102: hybrid row limit 64 -> 128 (calls of more than 128 rows go to stock) and
# fused threshold 32. Gates first, then only the measurement points the change affects,
# with the old limit (64) side by side in the same job.
#SBATCH --job-name=moe-limit128
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/limit128_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total --format=csv
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
echo "Fused configs: $MOE_FUSED_GATE_UP_CONFIG / $MOE_FUSED_DOWN_CONFIG"

echo "### Gate 1: synthetic bitwise check, 1-128 tokens"
python experiments/moe_fused_check.py --tokens 1,2,4,8,16,32,48,64,96,128 | tee "logs/limit128_check_${J}.log"
grep -q "for all cases: True" "logs/limit128_check_${J}.log" || { echo "GATE 1 FAILED"; exit 1; }

echo "### Gate 2: route-locked replay, adaptive-mix-fused threshold 32, batch 1/4/16/64/128"
for spec in "1,4,16,64 " "128 --keep-grouped-mm-decode"; do
  set -- $spec
  python experiments/mixtral_triton_generation_benchmark.py ${2:-} \
    --execution adaptive-mix-fused --adaptive-threshold 32 \
    --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 \
    --batch-sizes "$1" --prompt-length 128 --new-tokens 8 --repeats 1 \
    --time-on-route-variation --output-csv "logs/limit128_validate_b${1//,/-}_${J}.csv"
done | tee "logs/limit128_validate_${J}.log"
passes=$(grep -c "exact BF16-boundary outputs=256/256" "logs/limit128_validate_${J}.log")
echo "Exactness gate: ${passes}/5 batches passed"
[ "$passes" -eq 5 ] || { echo "GATE 2 FAILED"; exit 1; }

echo "### Step 3: end to end, limit 64 vs 128, 5 independent processes"
OURS=hybrid@adaptive-mix-fused/32+graph
for R in 1 2 3 4 5; do
  echo "### Process repeat $R"
  for L in 64 128; do
    # prompt 128 at batch 1 is the only section-99 point whose prefill (128 rows) changes
    # path; batch 4 and 16 (512 and 2048 prefill rows) are controls that must not change.
    python experiments/mixtral_cuda_graph_decode_benchmark.py --hybrid-max-rows $L \
      --implementations "stock-default,stock-grouped_mm+graph,$OURS" \
      --batch-sizes 1,4,16 --prompt-length 128 --new-tokens 64 --repeats 3 \
      --output-csv "logs/limit128_L${L}_p128_r${R}_${J}.csv" || true
    python experiments/mixtral_cuda_graph_decode_benchmark.py --hybrid-max-rows $L \
      --implementations "stock-default,stock-grouped_mm+graph,$OURS" \
      --batch-sizes 64,128 --prompt-length 128 --new-tokens 64 --repeats 3 \
      --output-csv "logs/limit128_L${L}_big_r${R}_${J}.csv" || true
  done
done
