#!/bin/bash
# KV caches (moehotspot/kv_cache.py), expanded and folded: decode without Transformers' 4x repeat_kv copy.
# 1. Gate: whole-model logits and tokens bitwise equal to stock, SDPA backend pinned.
#    A failed gate stops the step (after one diagnostic run with the math backend).
# 2. Speed, 3 processes per point, backend pinned: stock on the static and on the dynamic
#    cache (generate()'s default, which does not make the copy), stock+graph and ours,
#    each with and without the new caches.
# 3. The same with PyTorch's default backend, to separate the backend's effect from the copy's
#    and to tie back to section 107.
set -uo pipefail
cd /scratch/$USER/moehotspot
P=logs/kvexp_${SLURM_JOB_ID}
mkdir -p $P
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

gate() {  # backend, prompt length, batch sizes
  python experiments/moe_kv_exact_check.py --attn-backend $1 --prompt-length $2 --batch-sizes $3 \
    --json $P/gate_$1_p$2.json 2>&1 | tee $P/gate_$1_p$2.log
  return ${PIPESTATUS[0]}
}
echo "### Gate $(date +%T)"
if ! { gate efficient 128 1,4,16,64,96,128 && gate efficient 2048 8; }; then
  echo "GATE FAILED; diagnostic with the math backend, then stop"
  gate math 128 1,16
  exit 1
fi
echo "### Gate passed $(date +%T)"
# The folded cache reads K and V once. Same maths, other tensor shapes, so it may differ in the last
# bit: its result is recorded and decides whether we may call it exact, but does not stop the step.
for SPEC in "128 1,4,16,64,96,128" "2048 8"; do
  set -- $SPEC
  python experiments/moe_kv_exact_check.py --attn-backend efficient --prompt-length $1 --batch-sizes $2 \
    --configs stock,stock+fkv,ours+graph+fkv --json $P/gate_folded_p$1.json 2>&1 | tee $P/gate_folded_p$1.log
  [ ${PIPESTATUS[0]} -eq 0 ] && echo "### FOLDED EXACT at prompt $1" || echo "### FOLDED NOT EXACT at prompt $1"
done

OURS=hybrid@adaptive-all-fused/128+graph
STOCKG=stock-grouped_mm+graph
POINTS=("128 1,4,16,64,96,128" "512 128" "2048 1,8,32" "8192 1,8")
speed() {  # backend, implementations, process number
  for spec in "${POINTS[@]}"; do
    set -- "$1" "$2" "$3" $spec
    python experiments/mixtral_cuda_graph_decode_benchmark.py --attn-backend $1 --implementations $2 \
      --prompt-length $4 --batch-sizes $5 --new-tokens 64 --repeats 3 \
      --output-csv $P/speed_$1_p$4_r$3.csv 2>&1 | tee $P/speed_$1_p$4_r$3.log
  done
}
for R in 1 2 3; do
  echo "### Speed, pinned backend, process $R $(date +%T)"
  speed efficient "stock-default,stock-default+dyn,$STOCKG,$STOCKG+xkv,$OURS,$OURS+xkv,$OURS+fkv" $R
done
for R in 1 2 3; do
  echo "### Speed, default backend, process $R $(date +%T)"
  speed default "stock-default,stock-default+dyn,$STOCKG,$OURS,$OURS+xkv,$OURS+fkv" $R
done
echo "### Done $(date +%T)"
ls -la $P
