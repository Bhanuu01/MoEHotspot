#!/bin/bash
# Step 15 of docs/results_checklist.md, one seed: stock and invariant at two higher learning rates on the same GPU.
# Submit from a snapshot folder (tools/snapshot.sh), once per seed (0, 1, 2):
#   sbatch --job-name=harder-s0 --export=ALL,WORK=$PWD,SEED=0 jobs/run_grpo_harder.sbatch
# The same command continues a cancelled job: finished runs are left alone, the others go on from their checkpoint.
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2:10:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "${WORK:?}"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
( source venv/bin/activate; export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
  python -m pytest -q -p no:cacheprovider tests/test_grpo.py 2>&1 | tail -15; exit ${PIPESTATUS[0]} ) || { echo "### tests failed: stop"; exit 1; }
RUNS=("stock 3e-6" "invariant 3e-6" "invariant 1e-5" "stock 1e-5")
FAIL=0
for I in 0 1 2 3; do  # another order for every seed, so that no arm always runs first
  read -r ARM LR <<< "${RUNS[$(((I + ${SEED:?}) % 4))]}"
  # A run that stops on a gradient that is not finite is a result; tools/grpo_harder_report.py counts it.
  bash jobs/grpo.sh "grpo_harder/lr$LR" $ARM $SEED 200 --lr $LR --eval-every 20 --eval-questions 1319 --checkpoint-every 100 || FAIL=1
done
echo "### done $(date +%T), every run finished: $([ $FAIL = 0 ] && echo yes || echo NO)"
exit $FAIL
