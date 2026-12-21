#!/bin/bash
# Section 88: decode-kernel launch sweep, then adaptive-mix CUDA-graph timing.
#SBATCH --job-name=moe-tune
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/tune_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
source /scratch/$USER/moehotspot/venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
export TRITON_DEFAULT_FP_FUSION=1
mkdir -p logs
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "### Step 1: launch-config sweep (synthetic Mixtral shapes)"
python experiments/moe_small_m_tune.py --output-csv "logs/tune_small_m_${SLURM_JOB_ID}.csv"

echo "### Step 2: CUDA-graph timing, adaptive-mix vs adaptive-gs vs adaptive-tc (default launch)"
IMPLS=stock-default,stock-grouped_mm+graph,hybrid@adaptive-tc/12+graph,hybrid@adaptive-gs/16+graph,hybrid@adaptive-mix/16+graph
python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
  --batch-sizes 1,2,4,8,16 --prompt-length 128 --new-tokens 64 --repeats 5 \
  --output-csv "logs/tune_mix_p128_${SLURM_JOB_ID}.csv"
