#!/bin/bash
# Step 16 of docs/results_checklist.md: energy per new token of whole runs through generate(), one model per job.
#   sbatch --job-name=energy-olmoe --export=ALL,WORK=$PWD,MODEL=olmoe jobs/run_energy.sbatch      (qwen, mixtral)
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
#SBATCH --constraint=h200
#SBATCH --mem=128G
#SBATCH --time=1:30:00
source "${WORK:?}/jobs/steps.sh"
begin energy_${MODEL:?}
model $MODEL
main_env
tests tests/test_kernels.py tests/test_models.py tests/test_benchmarks.py tests/test_generate_energy_report.py
tuned
OURS=generate+moehotspot,moehotspot
case $MODEL in  # shipped generate() only where it can be the fastest stock
  olmoe) POINTS=("1,16,64,128 generate,generate+grouped,$OURS") ;;
  qwen) POINTS=("1,16 generate,generate+grouped,$OURS,moehotspot+fkv" "64,128 generate+grouped,$OURS,moehotspot+fkv") ;;
  mixtral) POINTS=("1 generate,generate+grouped,$OURS,moehotspot+fkv" "16,64,128 generate+grouped,$OURS,moehotspot+fkv") ;;
esac
for R in 1 2 3; do
  for SPEC in "${POINTS[@]}"; do
    set -- $SPEC
    NAME=energy_b${1//,/-}_r$R.csv
    step $NAME python experiments/mixtral_generate_benchmark.py --model $M --real-text $TEXT --batch-sizes $1 --implementations $2 \
      --repeats 1 --energy-seconds 10 --output-csv $OUT/$NAME
  done
done
python tools/generate_energy_report.py $MODEL=$OUT --out $OUT || FAIL=1
finish
