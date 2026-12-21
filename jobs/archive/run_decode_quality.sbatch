#!/bin/bash
# Section 88: teacher-forced quality check, stock vs hybrid Triton decode.
#SBATCH --job-name=moe-quality
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/quality_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
source /scratch/$USER/moehotspot/venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
export TRITON_DEFAULT_FP_FUSION=1
nvidia-smi --query-gpu=name,memory.total --format=csv
for EXEC in adaptive-tc:12 adaptive-gs:16; do
  for B in 4 16; do
    echo "### execution ${EXEC%%:*}, threshold ${EXEC##*:}, batch $B"
    python experiments/mixtral_decode_quality_check.py --execution "${EXEC%%:*}" \
      --adaptive-threshold "${EXEC##*:}" --batch-size $B
  done
done
