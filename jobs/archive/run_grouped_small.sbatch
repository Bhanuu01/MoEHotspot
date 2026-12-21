#!/bin/bash
# Section 87: expert-grouped small-M decode kernel (adaptive-gs) validation and timing.
# Submit from /scratch/$USER/moehotspot:  sbatch run_grouped_small.sbatch
#SBATCH --job-name=moe-gsmall
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=logs/gsmall_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
source /scratch/$USER/moehotspot/venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
export TRITON_DEFAULT_FP_FUSION=1
mkdir -p logs
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "### Step 1: kernel bitwise check (synthetic)"
python experiments/moe_grouped_small_check.py || exit 1

echo "### Step 2: route-locked replay validation, adaptive-gs threshold 16"
python experiments/mixtral_triton_generation_benchmark.py \
  --execution adaptive-gs --adaptive-threshold 16 \
  --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 \
  --batch-sizes 4,16 --prompt-length 128 --new-tokens 8 --repeats 1 \
  --time-on-route-variation \
  --output-csv "logs/gsmall_validate_${SLURM_JOB_ID}.csv"

echo "### Step 3: CUDA-graph timing, adaptive-gs vs adaptive-tc (hybrid prefill)"
IMPLS=stock-default,stock-grouped_mm+graph,hybrid@adaptive-tc/12+graph,hybrid@adaptive-gs/16+graph
for P in 128 512; do
  python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
    --batch-sizes 1,2,4,8,16 --prompt-length $P --new-tokens 64 --repeats 5 \
    --output-csv "logs/gsmall_p${P}_${SLURM_JOB_ID}.csv"
done
