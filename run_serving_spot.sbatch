#!/bin/bash
# Serving correctness spot check: the first 8 requests of the trace run alone
# (batch 1, same static runners and graphs as the serving run) per implementation.
#SBATCH --job-name=moe-serving-spot
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/serving_spot_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
[ -f logs/fused_best.env ] && source logs/fused_best.env
python mixtral_serving_sim.py \
  --implementations stock-default,stock-default,stock-grouped_mm+graph,hybrid@adaptive-mix-fused/16+graph,hybrid@adaptive-mix-fused/16+graph \
  --rates 0.5 --spot-check 16 --spot-check-only --output-csv "logs/serving_spot_${J}.csv"
