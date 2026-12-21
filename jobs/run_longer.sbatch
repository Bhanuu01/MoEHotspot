#!/bin/bash
# Step 20 of docs/results_checklist.md: decoding speed through generate() with 256 and 1,024 new tokens, one model per job.
#   sbatch --job-name=longer-olmoe --export=ALL,WORK=$PWD,MODEL=olmoe jobs/run_longer.sbatch      (qwen, mixtral)
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
#SBATCH --constraint=h200
#SBATCH --mem=128G
#SBATCH --time=3:30:00
source "${WORK:?}/jobs/steps.sh"
begin longer_${MODEL:?}
model $MODEL
main_env
tests tests/test_kernels.py tests/test_models.py tests/test_benchmarks.py
tuned
OURS=generate+moehotspot,moehotspot
case $MODEL in  # shipped generate() only where it can be the fastest stock
  olmoe) POINTS=("1,16 generate,generate+grouped,$OURS" "128 generate+grouped,$OURS") ;;
  qwen) POINTS=("1,16 generate,generate+grouped,$OURS,moehotspot+fkv" "128 generate+grouped,$OURS,moehotspot+fkv") ;;
  mixtral) POINTS=("1 generate,generate+grouped,$OURS,moehotspot+fkv" "16,128 generate+grouped,$OURS,moehotspot+fkv") ;;
esac
# The warm-up has the full length: the first run that reaches a sequence length takes about 42 ms more for that step (log section 157).
for R in 1 2 3; do
  for NEW in 256 1024; do
    for SPEC in "${POINTS[@]}"; do
      set -- $SPEC
      NAME=n$NEW/generate_b${1//,/-}_r$R.csv
      step $NAME python experiments/mixtral_generate_benchmark.py --model $M --real-text $TEXT --batch-sizes $1 --implementations $2 \
        --new-tokens $NEW --repeats 1 --output-csv $OUT/$NAME
    done
  done
done
for NEW in 256 1024; do cp $OUT/gpu.txt $OUT/n$NEW/; done
python tools/full_setup_report.py n256=$OUT/n256 n1024=$OUT/n1024 --out $OUT || FAIL=1
finish
