#!/bin/bash
# Per-layer time and energy per MoE call: stock / old path / final / vLLM, batch 1-128.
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
CAP=/scratch/$USER/moehotspot/refresh_capture_${J}.pt
python experiments/moe_layer_capture_bench.py --batch-sizes 1,2,4,8,16,32,48,64,96,128 --threshold 16 \
  --fused-execution adaptive-all-fused --fused-threshold 128 --captures 5 --energy 3 --save "$CAP" || exit 1
deactivate
source venv_vllm/bin/activate
TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm python experiments/moe_layer_vllm_bench.py --load "$CAP" \
  --captures 5 --energy 3 --energy-csv "logs/refresh_layer_energy_${J}.csv"
deactivate
rm -f "$CAP"
