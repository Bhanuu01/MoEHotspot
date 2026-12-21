#!/bin/bash
# Plan A diagnosis, measurement only: ours vs vLLM fused_moe on real captured calls,
# batch 48/64/96/128, layers 0/15/31 (bandwidth, routes per expert, padded rows, kernel breakdown).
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
CAP=/scratch/$USER/moehotspot/planA_capture_${J}.pt
python experiments/moe_layer_capture_bench.py --batch-sizes 48,64,96,128 --threshold 16 \
  --fused-execution adaptive-all-fused --fused-threshold 128 --captures 5 --save "$CAP" || exit 1
python experiments/moe_planA_diag.py --load "$CAP" --impl ours --json "logs/planA_diag_ours_${J}.json"
deactivate
source venv_vllm/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm
export XDG_CACHE_HOME=/scratch/$USER/moehotspot/cache_home XDG_CONFIG_HOME=/scratch/$USER/moehotspot/config_home
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/moehotspot/home_vllm
export HOME=/scratch/$USER/moehotspot/home_vllm   # /home is at its file-count quota
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HOME"
python experiments/moe_planA_diag.py --load "$CAP" --impl vllm --json "logs/planA_diag_vllm_${J}.json"
rm -f "$CAP"
