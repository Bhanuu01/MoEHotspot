#!/bin/bash
# Decode-step time breakdown (stock+graph vs ours+graph), p128 batch 1/4/16/64.
#SBATCH --job-name=moe-profile
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/profile_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
python experiments/moe_step_profile.py --batch-sizes 1,4,16,64 --prompt-length 128 \
  --threshold 32 --hybrid-max-rows 128 --output-prefix "logs/profile_${J}"
