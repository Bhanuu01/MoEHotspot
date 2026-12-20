#!/bin/bash
# Step 17 of docs/results_checklist.md, one seed: stock and invariant training with answers of up to 1,024 tokens, with the
# instruction and the micro-batch the pilot chose. From the same snapshot folder, once per seed (0, 1, 2):
#   sbatch --job-name=long-s0 --dependency=afterok:<pilot> --kill-on-invalid-dep=yes --export=ALL,WORK=$PWD,SEED=0 jobs/run_grpo_long.sbatch
# Finished runs are left alone, an interrupted one goes on from its checkpoint.
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
#SBATCH --mem=96G
#SBATCH --time=5:00:00
source "${WORK:?}/jobs/steps.sh"
begin grpo_long_s${SEED:?}
PILOT=logs/grpo_long_pilot_$(basename "$PWD" | sed 's/.*_//')
[ -s $PILOT/instruction.txt ] && [ -s $PILOT/micro_batch.txt ] || { echo "### no pilot"; exit 1; }
ARMS=(stock invariant)
for I in 0 1; do  # the other order for every second seed, so that no arm always runs first
  bash jobs/grpo.sh grpo_long/lr1e-6 "${ARMS[$(((I + SEED) % 2))]}" $SEED 200 --new-tokens 1024 --micro-batch $(cat $PILOT/micro_batch.txt) \
    --instruction "$(cat $PILOT/instruction.txt)" --eval-every 40 --eval-questions 1319 --checkpoint-every 100 || FAIL=1
done
finish
