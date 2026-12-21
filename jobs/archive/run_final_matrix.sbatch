#!/bin/bash
# Section 90: final configuration (hybrid prefill + adaptive-mix decode with tuned
# launch configs + CUDA graph): exactness gate, quality check, evaluation matrix.
#SBATCH --job-name=moe-final
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH --output=logs/final_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
source /scratch/$USER/moehotspot/venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
export TRITON_DEFAULT_FP_FUSION=1
mkdir -p logs
nvidia-smi --query-gpu=name,memory.total --format=csv
J=${SLURM_JOB_ID}

echo "### Step 1: exactness gate (route-locked replay must be 256/256 at every batch)"
python experiments/mixtral_triton_generation_benchmark.py \
  --execution adaptive-mix --adaptive-threshold 16 \
  --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 \
  --batch-sizes 1,2,4,16 --prompt-length 128 --new-tokens 8 --repeats 1 \
  --time-on-route-variation --output-csv "logs/final_validate_${J}.csv" | tee "logs/final_validate_${J}.log"
passes=$(grep -c "exact BF16-boundary outputs=256/256" "logs/final_validate_${J}.log")
echo "Exactness gate: ${passes}/4 batches passed"
if [ "$passes" -ne 4 ]; then echo "GATE FAILED: stopping before timing"; exit 1; fi

echo "### Step 2: teacher-forced quality check"
for B in 1 4 16; do
  echo "### quality adaptive-mix/16, batch $B"
  python experiments/mixtral_decode_quality_check.py --execution adaptive-mix --adaptive-threshold 16 --batch-size $B
done

echo "### Step 3: evaluation matrix"
IMPLS=stock-default,stock-grouped_mm+graph,hybrid@adaptive-tc/12+graph,hybrid@adaptive-mix/16+graph
python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
  --batch-sizes 1,2,4,8,16 --prompt-length 128 --new-tokens 64 --repeats 5 \
  --check-generate --output-csv "logs/final_p128_${J}.csv"
python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
  --batch-sizes 1,2,4,8,16 --prompt-length 512 --new-tokens 64 --repeats 5 \
  --output-csv "logs/final_p512_${J}.csv"
python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
  --batch-sizes 1,4,8 --prompt-length 2048 --new-tokens 64 --repeats 3 \
  --output-csv "logs/final_p2048_${J}.csv"
