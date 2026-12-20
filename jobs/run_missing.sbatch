#!/bin/bash
# Step 16 of docs/results_checklist.md: the numbers that were missing. From a snapshot folder, one job per GPU type:
#   sbatch --constraint=h200 --time=2:00:00 --job-name=energy-h200 --export=ALL,WORK=$PWD,GPU=h200 jobs/run_missing.sbatch   energy
#   sbatch --constraint=l40s --time=1:45:00 --job-name=again-l40s --export=ALL,WORK=$PWD,GPU=l40s jobs/run_missing.sbatch    scoring, generate()
#   sbatch --constraint=a100 --time=0:45:00 --job-name=score-a100 --export=ALL,WORK=$PWD,GPU=a100 jobs/run_missing.sbatch    scoring
# A step whose result exists is skipped, so a cancelled job can be submitted again.
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --no-requeue
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "${WORK:?}"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
ROOT=logs/missing_${GPU:?}_$(basename "$PWD" | sed 's/.*_//')
MODELS=/scratch/$USER/models
TEXT=logs/gsm8k_test.jsonl
FAIL=0
mkdir -p $ROOT
step() {  # step <result file> <command...>
  local out=$1 log=${1%.*}.log; shift
  if [ -s $out ]; then echo "### $out: have it"; return 0; fi
  echo "### $out $(date +%T), load $(cut -d' ' -f1-3 /proc/loadavg)"
  "$@" > $log 2>&1; local rc=$?
  tail -2 $log | cut -c1-300; echo "### exit $rc"
  [ $rc -eq 0 ] || FAIL=1
  return $rc
}
hostname | tee $ROOT/node.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee $ROOT/gpu.txt
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $ROOT/gpu_use_$SLURM_JOB_ID.csv &
trap "kill $!" EXIT
# The node's load every 10 s, to see afterwards whether somebody else's work slowed the CPU down.
( while sleep 10; do echo "$(date +%T) $(cut -d' ' -f1-3 /proc/loadavg)"; done ) > $ROOT/load_$SLURM_JOB_ID.txt &
trap "kill $(jobs -p | tr '\n' ' ')" EXIT
step $ROOT/tests.ok bash -c "python -m pytest -q -p no:cacheprovider tests/test_kernels.py tests/test_models.py tests/test_invariant.py \
  tests/test_benchmarks.py tests/test_generate_energy_report.py && echo passed > $ROOT/tests.ok"
grep -E "^FAILED|^ERROR|passed|failed" $ROOT/tests.log | cut -c1-200 | tail -15
[ $FAIL = 0 ] || { echo "### tests failed: stop"; exit 1; }

energy() {  # energy <name> <model folder> <tuned setting> <process> <batch sizes> <arms>
  mkdir -p $ROOT/$1; cp $3 $ROOT/$1/fused.env
  ( source $3
    step $ROOT/$1/energy_b${5//,/-}_r$4.csv python mixtral_generate_benchmark.py --model $MODELS/$2 --real-text $TEXT --batch-sizes $5 \
      --implementations $6 --repeats 1 --energy-seconds 10 --output-csv $ROOT/$1/energy_b${5//,/-}_r$4.csv; exit $FAIL ) || FAIL=1
}
if [ $GPU = h200 ]; then
  for R in 1 2 3; do  # stock's batched_mm only where it can be the fastest stock
    OURS=generate+moehotspot,moehotspot
    energy olmoe OLMoE-1B-7B-0924-Instruct logs/olmoe_full_h200_560a950/fused.env $R 1,16,64,128 generate,generate+grouped,$OURS
    energy qwen Qwen3-30B-A3B-Instruct-2507 logs/qwen_fused_best.env $R 1,16 generate,generate+grouped,$OURS,moehotspot+fkv
    energy qwen Qwen3-30B-A3B-Instruct-2507 logs/qwen_fused_best.env $R 64,128 generate+grouped,$OURS,moehotspot+fkv
    energy mixtral Mixtral-8x7B-Instruct-v0.1 logs/fused_best.env $R 1 generate,generate+grouped,$OURS,moehotspot+fkv
    energy mixtral Mixtral-8x7B-Instruct-v0.1 logs/fused_best.env $R 16,64,128 generate+grouped,$OURS,moehotspot+fkv
  done
  python tools/generate_energy_report.py olmoe=$ROOT/olmoe qwen=$ROOT/qwen mixtral=$ROOT/mixtral --out $ROOT || FAIL=1
else
  M=$MODELS/OLMoE-1B-7B-0924-Instruct
  source logs/olmoe_full_${GPU}_560a950/fused.env; env | grep MOE_FUSED | tee $ROOT/fused.env
  for R in 1 2 3; do
    step $ROOT/speed_r$R.json python moe_invariant_check.py speed --model $M --prompts logs/gsm8k_prompts_olmoe.pt \
      --lengths 256 1024 2048 4096 --batches --out $ROOT/speed_r$R.json
    [ $GPU != l40s ] || step $ROOT/generate_r$R.csv python mixtral_generate_benchmark.py --model $M --real-text $TEXT \
      --implementations generate,generate+grouped,generate+moehotspot,moehotspot --batch-sizes 1,2,4,8,16,32,64,96,128 --output-csv $ROOT/generate_r$R.csv
  done
  python tools/consistency_report.py $ROOT || FAIL=1
  [ $GPU != l40s ] || python tools/full_setup_report.py l40s=$ROOT --out $ROOT || FAIL=1
fi
echo "### done $(date +%T), all steps passed: $([ $FAIL = 0 ] && echo yes || echo NO)"
exit $FAIL
