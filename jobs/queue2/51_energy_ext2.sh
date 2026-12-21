#!/bin/bash
# Energy for the 14 speed-only points of section 113 (same method as 42/48b: 256 new tokens,
# 3 processes). Each prompt length in its own process, so an out-of-memory failure stays local.
set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
if nvidia-smi --query-gpu=power.draw.instant --format=csv,noheader,nounits >/dev/null 2>&1; then
  export MOE_POWER_FIELD=power.draw.instant; else export MOE_POWER_FIELD=power.draw; fi
FINAL=hybrid@adaptive-all-fused/128+graph
IMPLS=stock-default,stock-grouped_mm+graph,$FINAL
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
# One process per point. Peak memory in the section 113 speed runs (64 new tokens) was at most
# 113.2 GiB (p512 b128); 192 more tokens add at most ~3 GiB of KV cache, so 256 tokens should fit.
# If a point still runs out of memory, it is retried once with 128 new tokens (file name *_n128_*).
for R in 1 2 3; do
  echo "### Process repeat $R"
  for spec in "512 32" "512 64" "512 128" "1024 32" "1024 64" "2048 16" "2048 32" \
              "8192 1" "8192 2" "8192 4" "8192 8" "32768 1" "128 192" "128 256"; do
    set -- $spec
    TMP=logs/energyext2_tmp_${J}.txt
    python experiments/mixtral_cuda_graph_decode_benchmark.py --energy --implementations "$IMPLS" \
      --batch-sizes "$2" --prompt-length $1 --new-tokens 256 --repeats 3 \
      --output-csv "logs/refresh_energyext2_p${1}_b${2}_r${R}_${J}.csv" 2>&1 | tee $TMP
    if grep -q "OutOfMemoryError" $TMP; then
      echo "OOM at p$1 b$2 with 256 new tokens; retry with 128"
      python experiments/mixtral_cuda_graph_decode_benchmark.py --energy --implementations "$IMPLS" \
        --batch-sizes "$2" --prompt-length $1 --new-tokens 128 --repeats 3 \
        --output-csv "logs/refresh_energyext2_p${1}_b${2}_n128_r${R}_${J}.csv" || true
    fi
  done
done
rm -f logs/energyext2_tmp_${J}.txt
