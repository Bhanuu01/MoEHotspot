#!/bin/bash
# The invariant forward on Qwen3-30B-A3B: tile sizes, equality in changing company (with a stock control that must
# fail), error against FP64, speed; then the reference arms of the mismatch breakdown (repeat, one-ulp, replay).
# Each step runs even if another fails: they are independent.
set -uo pipefail
cd "${WORK:-/scratch/$USER/moehotspot}"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
P=logs/invariant_qwen_${SLURM_JOB_ID}
mkdir -p $P
COMMON="--model /scratch/$USER/models/Qwen3-30B-A3B-Instruct-2507 --prompts logs/gsm8k_prompts_qwen.pt"
GEN=""
FAIL=0
step() {  # step <name> <command...>
  local name=$1; shift
  echo "### $name $(date +%T)"
  "$@" --out $P/$name.json > $P/$name.log 2>&1
  local rc=$?
  tail -4 $P/$name.log | cut -c1-400
  echo "### $name exit $rc"
  [ $rc -eq 0 ] || FAIL=1
}
step tune python moe_invariant_check.py tune $COMMON
step exact python moe_invariant_check.py exact $COMMON $GEN
step exact_long python moe_invariant_check.py exact $COMMON $GEN --n 8 --batch 4 --length 2050 --steps 32
step control python moe_invariant_check.py exact $COMMON $GEN --n 16 --control
step accuracy python moe_invariant_check.py accuracy $COMMON
step speed python moe_invariant_check.py speed $COMMON
step arms python moe_mismatch_components.py components $COMMON $GEN --only none,attn+dense+router+experts
ls -la $P
exit $FAIL
