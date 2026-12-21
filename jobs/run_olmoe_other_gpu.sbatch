#!/bin/bash
# Step 7 of docs/results_checklist.md: does bit equality hold on another GPU type? OLMoE, nothing tuned for it.
# Submit from a snapshot folder, once per GPU type:
#   sbatch --constraint=l40s --job-name=gpu-l40s --export=ALL,WORK=$PWD,GPU=l40s jobs/run_olmoe_other_gpu.sbatch
# Every part runs even if an earlier one fails: a difference is a result here, not a reason to stop.
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2:30:00
#SBATCH --output=logs/other_gpu_%x_%j.out
set -uo pipefail
cd "${WORK:?}"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
export OUT=logs/consistency_olmoe_${GPU:?}_$(basename "$PWD" | sed 's/.*_//')
mkdir -p $OUT
FAIL=0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee $OUT/gpu.txt
echo "### tests $(date +%T)"
python -m pytest -q -p no:cacheprovider tests/test_kernels.py tests/test_models.py tests/test_invariant.py > $OUT/tests.log 2>&1 || FAIL=1
grep -E "^FAILED|^ERROR|passed|failed" $OUT/tests.log | tail -15
echo "### stress $(date +%T)"
python experiments/moehotspot_stress.py --model /scratch/$USER/models/OLMoE-1B-7B-0924-Instruct --real-text logs/gsm8k_test.jsonl \
  --json $OUT/stress.json > $OUT/stress.log 2>&1 || FAIL=1
tail -3 $OUT/stress.log
grep -q "exact for all cases: True" $OUT/stress.log || FAIL=1
bash jobs/consistency.sh olmoe || FAIL=1  # breakdown, equality suites, the stock control, FP64 error, speed
echo "### done $(date +%T), all checks passed: $([ $FAIL = 0 ] && echo yes || echo NO)"
exit $FAIL
