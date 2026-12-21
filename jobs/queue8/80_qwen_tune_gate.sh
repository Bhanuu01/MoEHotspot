#!/bin/bash
# Qwen3-30B-A3B (48 layers, 128 experts, top-8, BF16 gates), second model for moehotspot.
# 1. Tune the fused kernels' launch settings for Qwen's shapes (only bit-exact settings count).
# 2. Gate: model-agnostic stress test of the patched path with those settings, and the whole
#    model with our kernels on the stock and expanded caches. Either failing stops the queue.
set -uo pipefail
cd /scratch/$USER/moehotspot
M=/scratch/$USER/models/Qwen3-30B-A3B-Instruct-2507
P=logs/qwen_${SLURM_JOB_ID}
mkdir -p $P
# Files a Mixtral job was still using when this queue was prepared wait in staged_qwen/.
if [ -d staged_qwen ]; then cp -pv staged_qwen/*.py . && rm -r staged_qwen; fi
source venv/bin/activate
# Mixtral's tuned settings (logs/fused_best.env) are not loaded: Qwen gets its own.
export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
[ -f $M/config.json ] || { echo "missing $M (tools/download_qwen3.sh)"; touch "${QDIR:-queue8}/STOP"; exit 1; }
FAIL=0
echo "### Tune $(date +%T)"
python experiments/moehotspot_tune.py --model $M --real-text logs/gsm8k_test.jsonl \
  --output-csv $P/tune.csv --env-out $P/fused_best.env 2>&1 | tee $P/tune.log
if grep -q "^BEST exact" $P/tune.log; then
  cp $P/fused_best.env logs/qwen_fused_best.env
else
  echo "tuning failed: the code defaults are used"; rm -f logs/qwen_fused_best.env
fi
[ -f logs/qwen_fused_best.env ] && source logs/qwen_fused_best.env
echo "### Stress test $(date +%T)"
python experiments/moehotspot_stress.py --model $M --real-text logs/gsm8k_test.jsonl --json $P/stress.json \
  2>&1 | tee $P/stress.log
[ ${PIPESTATUS[0]} -eq 0 ] && grep -q "exact for all cases: True" $P/stress.log || FAIL=1
echo "### KV caches, whole model, pinned backend $(date +%T)"
for C in stock,stock+xkv,ours+graph,ours+graph+xkv stock,stock+fkv,ours+graph+fkv; do
  python experiments/moe_kv_exact_check.py --model $M --ours package --attn-backend efficient --prompt-length 128 \
    --batch-sizes 1,8,32 --configs $C --json $P/kv_${C//+/_}.json 2>&1 | tee -a $P/kv.log
  # Our kernels on the stock and expanded caches must be bit-exact. The folded set is information
  # only: its attention shapes differ, so equal bits are not guaranteed (kv_cache.py).
  STATUS=${PIPESTATUS[0]}
  [ $C = stock,stock+fkv,ours+graph+fkv ] || [ $STATUS -eq 0 ] || FAIL=1
done
if [ $FAIL -eq 0 ]; then
  echo "### QWEN GATE PASSED"
else
  echo "### QWEN GATE FAILED: stopping the queue"
  touch "${QDIR:-queue8}/STOP"
fi
exit $FAIL
