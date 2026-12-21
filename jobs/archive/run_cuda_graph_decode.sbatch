#!/bin/bash
# Section 84 CUDA-graph decode benchmark on one H200 (non-interactive).
# Submit from /scratch/$USER/moehotspot:  sbatch run_cuda_graph_decode.sbatch
# If the H200 request is rejected, check the local GPU naming with:
#   sinfo -o "%P %G %f" | grep -i h200
#SBATCH --job-name=moe-cudagraph
#SBATCH --account=torch_pr_1048_tandon_priority
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/cuda_graph_%j.out

set -euo pipefail
cd /scratch/$USER/moehotspot
source /scratch/$USER/moehotspot/venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
export TRITON_DEFAULT_FP_FUSION=1
mkdir -p logs
nvidia-smi --query-gpu=name,memory.total --format=csv

python experiments/mixtral_cuda_graph_decode_benchmark.py \
  --batch-sizes 1,2,4,8,16 --prompt-length 128 --new-tokens 64 --repeats 5 \
  --check-generate --output-csv "logs/cuda_graph_p128_${SLURM_JOB_ID}.csv"

python experiments/mixtral_cuda_graph_decode_benchmark.py \
  --batch-sizes 1,4,8 --prompt-length 512 --new-tokens 32 --repeats 5 \
  --output-csv "logs/cuda_graph_p512_${SLURM_JOB_ID}.csv"
