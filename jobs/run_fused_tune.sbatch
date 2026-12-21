#!/bin/bash
# Section 94: launch-config sweep for the fused decode kernels, then gates and timing
# with the best exact configs (adaptive-mix-fused: small-tc <=2 rows, fused 3-16).
#SBATCH --job-name=moe-fused-tune
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=logs/fused_tune_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total --format=csv
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache

echo "### Step 1: sweep fused launch configs (bitwise vs grouped-small required)"
python experiments/moe_fused_tune.py --output-csv "logs/fused_tune_${J}.csv" | tee "logs/fused_tune_${J}.log"
GU=$(grep "^gate_up: best exact" "logs/fused_tune_${J}.log" | sed -E 's/.*\(([0-9, ]+)\).*/\1/; s/ //g')
DN=$(grep "^down: best exact" "logs/fused_tune_${J}.log" | sed -E 's/.*\(([0-9, ]+)\).*/\1/; s/ //g')
[ -n "$GU" ] && [ -n "$DN" ] || { echo "TUNE FAILED"; exit 1; }
export MOE_FUSED_GATE_UP_CONFIG=$GU MOE_FUSED_DOWN_CONFIG=$DN
printf 'export MOE_FUSED_GATE_UP_CONFIG=%s\nexport MOE_FUSED_DOWN_CONFIG=%s\n' "$GU" "$DN" | tee logs/fused_best.env

echo "### Step 2: synthetic bitwise check with tuned configs"
python experiments/moe_fused_check.py | tee "logs/fused_tuned_check_${J}.log"
grep -q "for all cases: True" "logs/fused_tuned_check_${J}.log" || { echo "GATE 1 FAILED"; exit 1; }

echo "### Step 3: route-locked replay, adaptive-mix-fused (must be 256/256 at every batch)"
python experiments/mixtral_triton_generation_benchmark.py \
  --execution adaptive-mix-fused --adaptive-threshold 16 \
  --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 \
  --batch-sizes 1,2,4,16 --prompt-length 128 --new-tokens 8 --repeats 1 \
  --time-on-route-variation --output-csv "logs/fused_tuned_validate_${J}.csv" | tee "logs/fused_tuned_validate_${J}.log"
passes=$(grep -c "exact BF16-boundary outputs=256/256" "logs/fused_tuned_validate_${J}.log")
echo "Exactness gate: ${passes}/4 batches passed"
[ "$passes" -eq 4 ] || { echo "GATE 2 FAILED"; exit 1; }

echo "### Step 4: end-to-end CUDA-graph benchmark"
IMPLS=stock-default,stock-grouped_mm+graph,hybrid@adaptive-mix/16+graph,hybrid@adaptive-mix-fused/16+graph
for spec in "1,2,4,8,16 128" "1,4,8,16 512"; do
  set -- $spec
  python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
    --batch-sizes "$1" --prompt-length "$2" --new-tokens 64 --repeats 5 \
    --output-csv "logs/fused_tuned_p${2}_${J}.csv"
done
