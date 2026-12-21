#!/bin/bash
# All GPU tests of the package on one GPU type, after a change of the kernels. With STOCK=1 (H200, where stock has one set
# of bits) also the stress test against stock, and how far stock's decoding is from its one pass on the sequences of step 7.
#   sbatch --constraint=h200 --job-name=check-h200 --export=ALL,WORK=$PWD,GPU=h200,STOCK=1 jobs/run_package_check.sbatch
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "${WORK:?}"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
M=/scratch/$USER/models/OLMoE-1B-7B-0924-Instruct
OUT=logs/package_check_${GPU:?}_$(basename "$PWD" | sed 's/.*_//')
mkdir -p $OUT
FAIL=0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "### tests $(date +%T)"
python -m pytest -q -p no:cacheprovider tests/test_kernels.py tests/test_models.py tests/test_invariant.py tests/test_mismatch.py > $OUT/tests.log 2>&1 || FAIL=1
grep -E "^FAILED|^ERROR|passed|failed" $OUT/tests.log | cut -c1-200 | tail -15
if [ "${STOCK:-0}" = 1 ]; then
  echo "### stress $(date +%T)"
  python experiments/moehotspot_stress.py --model $M --real-text logs/gsm8k_test.jsonl --json $OUT/stress.json > $OUT/stress.log 2>&1 || FAIL=1
  grep -E "^D rows|^TOTAL|^exact" $OUT/stress.log
  grep -q "exact for all cases: True" $OUT/stress.log || FAIL=1
  echo "### stock on the sequences of step 7 $(date +%T)"
  python experiments/moe_invariant_check.py exact --control --model $M --prompts logs/gsm8k_prompts_olmoe.pt \
    --gen logs/consistency_olmoe_l40s_7122f09/gen.pt --out $OUT/control.json > $OUT/control.log 2>&1 || FAIL=1
  grep -E "^decoding, alone|CONTROL" $OUT/control.log | cut -c1-330
fi
echo "### done $(date +%T), all checks passed: $([ $FAIL = 0 ] && echo yes || echo NO)"
exit $FAIL
