#!/bin/bash
#SBATCH --job-name=moe-entropy
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/moehotspot/logs/80_weight_entropy_%j.out
# Section 124 (owner's request 2026-12-13): lossless-compressibility of Mixtral's BF16 weights. CPU only.
set -uo pipefail
cd /scratch/$USER/moehotspot
source venv/bin/activate
python tools/weight_entropy.py --model /scratch/$USER/models/Mixtral-8x7B-Instruct-v0.1 \
  --json logs/weight_entropy_${SLURM_JOB_ID}.json
