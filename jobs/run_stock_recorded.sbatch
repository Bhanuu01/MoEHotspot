#!/bin/bash
# Step 14 of docs/results_checklist.md: on an H200, stock recorded in a CUDA graph with grouped_mm and with batched_mm, against ours.
#   sbatch --export=ALL,WORK=$PWD jobs/run_stock_recorded.sbatch
# A step whose result exists is skipped, so a cancelled job can be submitted again.
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --job-name=stock-recorded
#SBATCH --constraint=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=1:30:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "${WORK:?}"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
ROOT=logs/stock_recorded_$(basename "$PWD" | sed 's/.*_//')
MODELS=/scratch/$USER/models
FAIL=0
step() {  # step <result file> <command...>
  local out=$1 log=${1%.*}.log; shift
  if [ -s $out ]; then echo "### $out: have it"; return 0; fi
  echo "### $out $(date +%T)"
  "$@" > $log 2>&1; local rc=$?
  tail -2 $log | cut -c1-300; echo "### exit $rc"
  [ $rc -eq 0 ] || FAIL=1
  return $rc
}
mkdir -p $ROOT/{olmoe,qwen,mixtral}
for NAME in olmoe qwen mixtral; do nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > $ROOT/$NAME/gpu.txt; done
cat $ROOT/olmoe/gpu.txt
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $ROOT/gpu_use_$SLURM_JOB_ID.csv &
trap "kill $!" EXIT
step $ROOT/tests.ok bash -c "python -m pytest -q -p no:cacheprovider tests/test_kernels.py tests/test_models.py tests/test_invariant.py \
  tests/test_sampling.py tests/test_benchmarks.py && echo passed > $ROOT/tests.ok"
grep -E "^FAILED|^ERROR|passed|failed" $ROOT/tests.log | cut -c1-200 | tail -15
[ $FAIL = 0 ] || { echo "### tests failed: stop"; exit 1; }

loop() {  # loop <name> <model folder> <tuned setting> <batch sizes> <process>
  ( source $3; env | grep MOE_FUSED | tee $ROOT/$1/fused.env
    step $ROOT/$1/loop_p128_r$5.csv python experiments/mixtral_cuda_graph_decode_benchmark.py --model $MODELS/$2 --real-text logs/gsm8k_test.jsonl \
      --implementations stock-grouped_mm+graph,stock-switched+graph,moehotspot+graph \
      --prompt-length 128 --batch-sizes $4 --new-tokens 64 --repeats 3 --output-csv $ROOT/$1/loop_p128_r$5.csv ) || FAIL=1
}
for R in 1 2 3; do
  loop olmoe OLMoE-1B-7B-0924-Instruct logs/olmoe_full_h200_560a950/fused.env 1,2,4,8,16 $R
  loop qwen Qwen3-30B-A3B-Instruct-2507 logs/qwen_fused_best.env 1,2,4,8,16 $R
  loop mixtral Mixtral-8x7B-Instruct-v0.1 logs/fused_best.env 1,2,4 $R
done
grep -h "FAILED" $ROOT/*/loop_*.log | cut -c1-200 | sort | uniq -c
python tools/full_setup_report.py olmoe=$ROOT/olmoe qwen=$ROOT/qwen mixtral=$ROOT/mixtral --out $ROOT | grep -E "^##|^\||^$|^Static"
echo "### done $(date +%T), all steps passed: $([ $FAIL = 0 ] && echo yes || echo NO)"
exit $FAIL
