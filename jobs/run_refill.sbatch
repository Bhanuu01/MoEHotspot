#!/bin/bash
# Step 19 of docs/results_checklist.md: rollouts where a waiting prompt takes the place of a finished answer, against groups that
# wait for their longest answer and against vLLM's two modes. One model per job.
#   sbatch --job-name=refill-olmoe --export=ALL,WORK=$PWD,MODEL=olmoe jobs/run_refill.sbatch      (qwen, mixtral)
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
#SBATCH --constraint=h200
#SBATCH --mem=128G
#SBATCH --time=2:30:00
source "${WORK:?}/jobs/steps.sh"
begin refill_${MODEL:?}
model $MODEL
main_env
tests tests/test_sampling.py tests/test_sample_bench.py
tuned
vllm() ( source tools/vllm_env.sh; step "$@" )  # its own environment, for this step only
for R in 1 2 3; do
  step ours_r$R.csv python experiments/moe_sample_bench.py time --model $M --prompts $P --out $OUT/ours_r$R --batches "" --arithmetic invariant --refill
  vllm vllm_r$R.csv python experiments/moe_sample_vllm.py --model $M --prompts $P --out $OUT/vllm_r$R --batches "" --more-samples 8 || FAIL=1
  VLLM_BATCH_INVARIANT=1 vllm vllm_bi_r$R.csv python experiments/moe_sample_vllm.py --model $M --prompts $P --out $OUT/vllm_bi_r$R --batches "" --more-samples 8 || FAIL=1
done
# The promise: one pass gives the bits of every rollout, also of those that joined later.
step agree.txt python experiments/moe_sample_bench.py agree --model $M --files $OUT/ours_r1_rollouts_invariant.pt $OUT/ours_r1_rollouts_invariant_refill.pt
grep -h "one pass" $OUT/*.log | cut -c1-250
python tools/sample_report.py $OUT --out $OUT || FAIL=1
finish
