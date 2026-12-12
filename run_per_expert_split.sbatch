#!/bin/bash
# Per-expert kernel selection prototype (synthetic weights, no checkpoint needed).
# Submit with your own account: sbatch --account=ACCOUNT --constraint=GPU run_per_expert_split.sbatch
#SBATCH --job-name=moe-split
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/split_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total --format=csv
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
fail=0
for S in 0 8 16 24 32; do
  log="logs/split_${S}_${SLURM_JOB_ID}.log"
  echo "### MOE_FUSED_SPLIT_ROWS=$S (0 = one launch, current default)"
  MOE_FUSED_SPLIT_ROWS=$S python moe_fused_check.py --tokens 16,32,48,64,96,128 | tee "$log"
  grep -q "for all cases: True" "$log" || { echo "GATE FAILED for split $S"; fail=1; }
done
exit $fail
