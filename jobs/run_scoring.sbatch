#!/bin/bash
# Step 16 of docs/results_checklist.md: how long one pass takes with patch_invariant, and on the L40S OLMoE's generate() again.
# gl062 is the node that slowed down in step 13; the cluster refuses --exclude, so node.txt says where the job ran.
#   sbatch --constraint=l40s --time=2:15:00 --job-name=again-l40s --export=ALL,WORK=$PWD,GPU=l40s jobs/run_scoring.sbatch
#   sbatch --constraint=a100 --time=1:00:00 --job-name=score-a100 --export=ALL,WORK=$PWD,GPU=a100 jobs/run_scoring.sbatch
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
#SBATCH --mem=96G
source "${WORK:?}/jobs/steps.sh"
begin scoring_${GPU:?}
TUNED=logs/olmoe_full_${GPU}_560a950/fused.env
model olmoe
main_env
tests tests/test_kernels.py tests/test_models.py tests/test_invariant.py tests/test_benchmarks.py
tuned
for R in 1 2 3; do
  step speed_r$R.json python experiments/moe_invariant_check.py speed --model $M --prompts $P --lengths 256 1024 2048 4096 --batches --out $OUT/speed_r$R.json
  [ $GPU != l40s ] || step generate_r$R.csv python experiments/mixtral_generate_benchmark.py --model $M --real-text $TEXT \
    --implementations generate,generate+grouped,generate+moehotspot,moehotspot --batch-sizes 1,2,4,8,16,32,64,96,128 --output-csv $OUT/generate_r$R.csv
done
python tools/consistency_report.py $OUT || FAIL=1
[ $GPU != l40s ] || python tools/full_setup_report.py l40s=$OUT --out $OUT || FAIL=1
finish
