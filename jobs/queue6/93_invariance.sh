#!/bin/bash
# Batch invariance of the MoE layer, all 32 layers (experiments/moe_invariance_suite.py): three separate
# processes with different batch draws and route sorts (auto is the shipped default), then a check that
# all processes produced the same output digests.
set -uo pipefail
cd /scratch/$USER/moehotspot
P=logs/invariance_${SLURM_JOB_ID}
mkdir -p $P
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
[ -f logs/gsm8k_prompts.pt ] || { echo "missing logs/gsm8k_prompts.pt (tools/make_gsm8k_prompts.py)"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
FAIL=0
run() {  # seed, route sort
  echo "### seed $1, route sort $2 $(date +%T)"
  MOE_ROUTE_SORT=$2 python experiments/moe_invariance_suite.py --seed $1 --json $P/seed$1.json 2>&1 | tee $P/seed$1.log
  [ ${PIPESTATUS[0]} -eq 0 ] || FAIL=1
}
run 0 auto
run 1 pairs
run 2 counting
python experiments/moe_invariance_suite.py --compare $P/seed0.json $P/seed1.json $P/seed2.json | tee $P/compare.log
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=1
[ $FAIL -eq 0 ] && echo "### INVARIANCE PASSED $(date +%T)" || echo "### INVARIANCE FAILED $(date +%T)"
exit $FAIL
