#!/bin/bash
# One training run: grpo.sh <folder under logs/> <arm> <seed> <steps> [more options of experiments/moe_grpo.py].
# The same command continues a run that was stopped.
set -uo pipefail
cd "${WORK:-/scratch/$USER/moehotspot}"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=logs/$1/$2_s$3 ARM=$2 SEED=$3 STEPS=$4; shift 4
mkdir -p $OUT
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 >> $OUT/gpu_use.csv &
trap "kill $!" EXIT
echo "### $ARM seed $SEED $(date +%T)"
python experiments/moe_grpo.py --model /scratch/$USER/models/OLMoE-1B-7B-0924-Instruct --train logs/gsm8k_train.jsonl \
  --test logs/gsm8k_test.jsonl --arm $ARM --seed $SEED --steps $STEPS --out $OUT "$@" >> $OUT/run.log 2>&1
RC=$?
tail -3 $OUT/run.log | cut -c1-600
echo "### $ARM seed $SEED exit $RC"
exit $RC
