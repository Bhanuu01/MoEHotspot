#!/bin/bash
# Section 95: serving-style simulation (Poisson arrivals, static batching <=16).
#SBATCH --job-name=moe-serving
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/serving_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total --format=csv
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
[ -f logs/fused_best.env ] && source logs/fused_best.env
echo "Fused configs: ${MOE_FUSED_GATE_UP_CONFIG:-default} / ${MOE_FUSED_DOWN_CONFIG:-default}"
python experiments/mixtral_serving_sim.py \
  --implementations stock-default,stock-grouped_mm+graph,hybrid@adaptive-mix-fused/16+graph \
  --rates 0.5,1,2,4 --requests 64 --output-csv "logs/serving_${J}.csv"
