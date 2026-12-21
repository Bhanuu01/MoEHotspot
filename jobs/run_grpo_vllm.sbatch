#!/bin/bash
# Step 18 of docs/results_checklist.md, one seed: vLLM draws the samples, Transformers trains, both on one GPU. Two arms: the plain
# one and the one with importance weights. Once per seed (0, 1, 2):
#   sbatch --job-name=vllm-s0 --export=ALL,WORK=$PWD,SEED=0 jobs/run_grpo_vllm.sbatch
# Finished runs are left alone, an interrupted one goes on from its checkpoint.
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
#SBATCH --mem=160G
#SBATCH --time=3:00:00
source "${WORK:?}/jobs/steps.sh"
begin grpo_vllm_s${SEED:?}
model olmoe
main_env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # as in grpo.sh
rm -rf /dev/shm/moe_grpo_${SLURM_JOB_ID}_*  # shared weights of this job's first try
tests tests/test_grpo.py tests/test_vllm_sampler.py
# vLLM must really sample from the trainer's weights: both models are changed and changed back.
step check.txt python experiments/moe_vllm_sampler.py check --model $M --prompts $P || finish
ARMS=(stock corrected)
for I in 0 1; do  # the other order for every second seed
  bash jobs/grpo.sh grpo_vllm "${ARMS[$(((I + SEED) % 2))]}" $SEED 200 --sampler vllm --eval-every 20 --eval-questions 1319 --checkpoint-every 100 || FAIL=1
done
finish
