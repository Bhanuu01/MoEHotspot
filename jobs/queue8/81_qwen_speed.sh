#!/bin/bash
# Qwen3-30B-A3B decode speed on our static-cache loop: stock eager, stock + CUDA graph, and the
# package (moehotspot.patch) with the stock, expanded and folded KV caches. Filler and real text,
# prompt 128, batch 1-128 (our kernels take up to 32 rows at top-8; above that experts are stock).
set -uo pipefail
cd /scratch/$USER/moehotspot
# Gate on step 80's whole-model check (stock, ours+graph, ours+graph+xkv must all be bit-exact):
# 80 (as run in job 27024312) did not check that exit code, only the stress test's.
FIRST=$(grep -m1 "^exact for all configurations:" logs/qwen_${SLURM_JOB_ID}/kv.log 2>/dev/null)
if [ "$FIRST" != "exact for all configurations: True" ]; then
  echo "step 80's whole-model check was not exact ('$FIRST'): stopping the queue"
  touch "${QDIR:-queue8}/STOP"; exit 1
fi
M=/scratch/$USER/models/Qwen3-30B-A3B-Instruct-2507
P=logs/qwen_speed_${SLURM_JOB_ID}
mkdir -p $P
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
[ -f logs/qwen_fused_best.env ] && source logs/qwen_fused_best.env
env | grep MOE_ || true
IMPLS=stock-default,stock-grouped_mm+graph,moehotspot+graph,moehotspot+xkv+graph,moehotspot+fkv+graph
for R in 1 2 3; do
  for TEXT in filler real; do
    echo "### $TEXT prompts, process $R $(date +%T)"
    ARG=""; [ $TEXT = real ] && ARG="--real-text logs/gsm8k_test.jsonl"
    python experiments/mixtral_cuda_graph_decode_benchmark.py --model $M $ARG --implementations $IMPLS \
      --prompt-length 128 --batch-sizes 1,2,4,8,16,32,64,128 --new-tokens 64 --repeats 3 \
      --output-csv $P/speed_${TEXT}_r$R.csv 2>&1 | tee $P/speed_${TEXT}_r$R.log
  done
done
ls -la $P
