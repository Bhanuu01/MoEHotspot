#!/bin/bash
# Step 7 of docs/results_checklist.md, after the first run: which matmuls give the same bits on this GPU type, and
# (STRESS=1) the stress test again with the pipeline stages fitted to the GPU's shared memory. From a snapshot folder:
#   sbatch --constraint=a100 --job-name=diag-a100 --export=ALL,WORK=$PWD,GPU=a100 jobs/run_other_gpu_diagnosis.sbatch
#   sbatch --constraint=l40s --job-name=diag-l40s --export=ALL,WORK=$PWD,GPU=l40s,STRESS=1 jobs/run_other_gpu_diagnosis.sbatch
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "${WORK:?}"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
M=/scratch/$USER/models/OLMoE-1B-7B-0924-Instruct
OUT=logs/other_gpu_${GPU:?}_$(basename "$PWD" | sed 's/.*_//')
mkdir -p $OUT
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "### matmuls $(date +%T)"
python tools/diagnostics/other_gpu_matmul.py --model $M --json $OUT/matmul.json 2>&1 | grep -v "Loading weights"
echo "### tests $(date +%T)"
python -m pytest -q -p no:cacheprovider tests/test_kernels.py > $OUT/tests.log 2>&1
grep -E "^FAILED|^ERROR|passed|failed" $OUT/tests.log | cut -c1-200 | tail -15
if [ "${STRESS:-0}" = 1 ]; then
  echo "### stress $(date +%T)"
  python experiments/moehotspot_stress.py --model $M --real-text logs/gsm8k_test.jsonl --json $OUT/stress.json > $OUT/stress.log 2>&1
  tail -3 $OUT/stress.log
fi
echo "### done $(date +%T)"
