#!/bin/bash
# Step 6 of docs/results_checklist.md, one seed: the four arms of the clipped objective on the same GPU.
# Submit from a snapshot folder (tools/snapshot.sh), once per seed, after the pilot:
#   sbatch --job-name=ppo-s0 --dependency=afterok:<pilot> --kill-on-invalid-dep=yes \
#     --export=ALL,WORK=$PWD,SEED=0 jobs/run_grpo_clipped.sbatch
# The same command continues a cancelled job: finished arms are left alone, the others go on from their checkpoint.
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --output=logs/grpo_clipped_%j.out
cd "${WORK:?}"
ARMS=(stock direct invariant replay)
FAIL=0
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
for I in 0 1 2 3; do  # another order for every seed, so that no arm always runs first
  bash jobs/grpo.sh "${RUN:-grpo_clipped}" "${ARMS[$(((I + ${SEED:?}) % 4))]}" $SEED "${STEPS:-200}" \
    --objective clipped --parts 4 --eval-every 20 --eval-questions 1319 --checkpoint-every 100 || FAIL=1
done
exit $FAIL
