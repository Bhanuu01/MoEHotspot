#!/bin/bash
# Step 7 of docs/results_checklist.md, third part: on GPUs where stock's experts depend on the number of rows, is the
# invariant forward with our experts at every size bit-equal in changing company? OLMoE. From a snapshot folder:
#   sbatch --constraint=a100 --job-name=inv-a100 --export=ALL,WORK=$PWD,GPU=a100 jobs/run_other_gpu_invariant.sbatch
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2:30:00
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "${WORK:?}"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
M=/scratch/$USER/models/OLMoE-1B-7B-0924-Instruct
OUT=logs/other_gpu_${GPU:?}_$(basename "$PWD" | sed 's/.*_//')
GEN=logs/consistency_olmoe_l40s_7122f09/gen.pt  # the L40S's own samples, the same tokens on every GPU type
mkdir -p $OUT
FAIL=0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "### tests $(date +%T)"
python -m pytest -q -p no:cacheprovider tests/test_kernels.py tests/test_models.py tests/test_invariant.py > $OUT/tests.log 2>&1 || FAIL=1
grep -E "^FAILED|^ERROR|passed|failed" $OUT/tests.log | cut -c1-200 | tail -15
echo "### each row against itself alone $(date +%T)"
python experiments/moehotspot_stress.py --model $M --real-text logs/gsm8k_test.jsonl --parts D --json $OUT/stress_alone.json > $OUT/stress_alone.log 2>&1 || FAIL=1
tail -3 $OUT/stress_alone.log | cut -c1-300
grep -q "exact for all cases: True" $OUT/stress_alone.log || FAIL=1
check() {  # check <name> <options...>
  local name=$1; shift
  echo "### $name $(date +%T)"
  python experiments/moe_invariant_check.py exact --model $M --prompts logs/gsm8k_prompts_olmoe.pt --gen $GEN --out $OUT/$name.json "$@" > $OUT/$name.log 2>&1
  local rc=$?
  grep -E "logits_equal|INVARIANT|CONTROL|Error" $OUT/$name.log | cut -c1-420
  echo "### $name exit $rc"
  [ $rc -eq 0 ] || FAIL=1
}
check exact_kernels --mode kernels
check control --control
check exact_kernels_b64 --mode kernels --batch 64
check exact_kernels_long --mode kernels --n 8 --batch 4 --length 2050 --steps 32
echo "### done $(date +%T), all checks passed: $([ $FAIL = 0 ] && echo yes || echo NO)"
exit $FAIL
