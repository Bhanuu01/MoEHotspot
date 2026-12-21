#!/bin/bash
# Step 21 of docs/results_checklist.md: batches above the row limit of patch(), with the limit as it is and with 512 rows.
#   sbatch --constraint=a100 --job-name=rows-a100 --export=ALL,WORK=$PWD,GPU=a100 jobs/run_rows.sbatch
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
#SBATCH --mem=96G
#SBATCH --time=2:00:00
source "${WORK:?}/jobs/steps.sh"
begin rows_${GPU:?}
TUNED=logs/olmoe_full_${GPU}_560a950/fused.env
model olmoe
main_env
tests tests/test_kernels.py tests/test_models.py tests/test_benchmarks.py
tuned
for R in 1 2 3; do
  step generate_r$R.csv python experiments/mixtral_generate_benchmark.py --model $M --real-text $TEXT --batch-sizes 128,160,192,256,384,512 \
    --implementations generate+grouped,generate+moehotspot,generate+moehotspot+rows512,moehotspot,moehotspot+rows512 --output-csv $OUT/generate_r$R.csv
done
finish
