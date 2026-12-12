#!/bin/bash
# Final refresh for the new default decode path (adaptive-mix-fused, tuned configs):
# quality check and the long-prompt rows that section 94 did not cover.
#SBATCH --job-name=moe-refresh
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=logs/refresh_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total --format=csv
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
env | grep '^MOE_' | sort

echo "### Step 1: teacher-forced quality check, adaptive-mix-fused"
for B in 1 4 16; do
  echo "### quality adaptive-mix-fused/16, batch $B"
  python mixtral_decode_quality_check.py --execution adaptive-mix-fused --adaptive-threshold 16 --batch-size $B
done

echo "### Step 2: p2048 end-to-end"
IMPLS=stock-default,stock-grouped_mm+graph,hybrid@adaptive-mix/16+graph,hybrid@adaptive-mix-fused/16+graph
python mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
  --batch-sizes 1,4,8 --prompt-length 2048 --new-tokens 64 --repeats 3 \
  --output-csv "logs/refresh_p2048_${J}.csv"

echo "### Step 3: p128 with generate() cross-check"
python mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
  --batch-sizes 1,4,16 --prompt-length 128 --new-tokens 64 --repeats 3 --check-generate \
  --output-csv "logs/refresh_p128_${J}.csv"
