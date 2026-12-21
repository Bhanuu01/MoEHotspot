#!/bin/bash
# Section 85: hybrid stock-prefill / Triton-decode benchmark on one H200.
# Submit from /scratch/$USER/moehotspot:  sbatch run_hybrid_decode.sbatch
#SBATCH --job-name=moe-hybrid
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/hybrid_%j.out

set -euo pipefail
cd /scratch/$USER/moehotspot
source /scratch/$USER/moehotspot/venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
export TRITON_DEFAULT_FP_FUSION=1
mkdir -p logs
nvidia-smi --query-gpu=name,memory.total --format=csv

IMPLS=stock-default,stock-grouped_mm+graph,triton+graph,hybrid+graph

python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
  --batch-sizes 1,2,4,8,16 --prompt-length 128 --new-tokens 64 --repeats 5 \
  --output-csv "logs/hybrid_p128_${SLURM_JOB_ID}.csv"

python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
  --batch-sizes 1,4,8,16 --prompt-length 512 --new-tokens 32 --repeats 5 \
  --output-csv "logs/hybrid_p512_${SLURM_JOB_ID}.csv"
