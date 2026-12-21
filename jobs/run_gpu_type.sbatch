#!/bin/bash
# Step 10 of docs/results_checklist.md: bit equality of one model on one more GPU type, and its bits for tools/gpu_bits_report.py.
#   sbatch --account=torch_pr_1048_general --comment="preemption=yes;requeue=true" --constraint=b200 --job-name=type-b200 \
#     --export=ALL,WORK=$PWD,GPU=b200,MODEL=olmoe,STOCK=1 jobs/run_gpu_type.sbatch
#   sbatch --constraint=a100 --job-name=type-qwen-a100 --export=ALL,WORK=$PWD,GPU=a100,MODEL=qwen jobs/run_gpu_type.sbatch
# STOCK=1: stock has one set of bits on this GPU, so the stress test compares with it. A step whose result exists is skipped.
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2:30:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append
set -uo pipefail
cd "${WORK:?}"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
case ${MODEL:?} in
  olmoe) M=/scratch/$USER/models/OLMoE-1B-7B-0924-Instruct; P=logs/gsm8k_prompts_olmoe.pt; G=logs/consistency_olmoe_l40s_7122f09/gen.pt ;;
  qwen) M=/scratch/$USER/models/Qwen3-30B-A3B-Instruct-2507; P=logs/gsm8k_prompts_qwen.pt; G=logs/consistency_qwen_0f15e4f/gen.pt ;;
  *) echo "MODEL is olmoe or qwen"; exit 2 ;;
esac
OUT=logs/gpu_type_${MODEL}_${GPU:?}_$(basename "$PWD" | sed 's/.*_//')
mkdir -p $OUT
FAIL=0
step() {  # step <result file> <command...>
  local out=$OUT/$1 log=$OUT/${1%.*}.log; shift
  if [ -s $out ]; then echo "### ${out##*/}: have it"; return 0; fi
  echo "### ${out##*/} $(date +%T)"
  "$@" > $log 2>&1; local rc=$?
  tail -1 $log | cut -c1-300; echo "### exit $rc"
  [ $rc -eq 0 ] || FAIL=1
  return $rc
}
[ -s $G ] || { echo "missing $G"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee $OUT/gpu.txt
EXACT="python experiments/moe_invariant_check.py exact --model $M --prompts $P --gen $G"
step bits.pt python experiments/moe_invariant_check.py bits --model $M --prompts $P --gen $G --out $OUT/bits.pt
if [ "${ONLY_BITS:-0}" = 1 ]; then exit $FAIL; fi
if [ $MODEL = olmoe ]; then
  step tests.ok bash -c "python -m pytest -q -p no:cacheprovider tests/test_kernels.py tests/test_models.py tests/test_invariant.py tests/test_mismatch.py && echo passed > $OUT/tests.ok"
  grep -E "^FAILED|^ERROR|passed|failed" $OUT/tests.log | cut -c1-200 | tail -15
  PARTS=""; [ "${STOCK:-0}" = 1 ] || PARTS="--parts D"
  step stress.json python experiments/moehotspot_stress.py --model $M --real-text logs/gsm8k_test.jsonl --json $OUT/stress.json $PARTS
  grep -E "^D rows|^TOTAL|^exact" $OUT/stress.log
  grep -q "exact for all cases: True" $OUT/stress.log || FAIL=1
fi
step exact_kernels.json $EXACT --mode kernels --out $OUT/exact_kernels.json
step exact_kernels_b64.json $EXACT --mode kernels --batch 64 --out $OUT/exact_kernels_b64.json
step exact_kernels_long.json $EXACT --mode kernels --n 8 --batch 4 --length 2050 --steps 32 --out $OUT/exact_kernels_long.json
step control.json $EXACT --control --out $OUT/control.json
grep -hE "^INVARIANT|^CONTROL" $OUT/*.log
echo "### done $(date +%T), all checks passed: $([ $FAIL = 0 ] && echo yes || echo NO)"
exit $FAIL
