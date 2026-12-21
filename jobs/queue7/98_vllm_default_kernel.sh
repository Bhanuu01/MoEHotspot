#!/bin/bash
# Per-layer time on the same real calls: stock, ours, vLLM's Triton kernel (as in section 110) and
# the FlashInfer CuteDSL kernel that vLLM itself picks for BF16 on H200 (never timed before).
set -uo pipefail
cd /scratch/$USER/moehotspot
P=logs/vllmkernel_${SLURM_JOB_ID}
mkdir -p $P
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
(
  source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
  python experiments/moe_layer_capture_bench.py --batch-sizes 1,2,4,8,16,32,48,64,96,128 --captures 3 \
    --threshold 128 --fused-execution adaptive-all-fused --fused-threshold 128 --save $P/capture.pt
) 2>&1 | tee $P/capture.log
(
  source venv_vllm/bin/activate
  export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm
  export XDG_CACHE_HOME=/scratch/$USER/moehotspot/cache_home XDG_CONFIG_HOME=/scratch/$USER/moehotspot/config_home
  # /home is at its file quota: keep every vLLM and FlashInfer cache on /scratch (job 26412093)
  export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
  export HOME=/scratch/$USER/moehotspot/home_vllm FLASHINFER_WORKSPACE_BASE=/scratch/$USER/moehotspot/home_vllm
  # Anaconda's libstdc++ (6.0.29) lacks GLIBCXX_3.4.32, which FlashInfer's compiled ops need;
  # the system one (6.0.33) has it (jobs 26981673 steps 97 and 98 failed on this)
  export LD_PRELOAD=/usr/lib64/libstdc++.so.6
  mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HOME"
  for B in triton cutedsl; do
    python experiments/moe_layer_vllm_bench.py --load $P/capture.pt --captures 3 --backend $B 2>&1 | tee $P/vllm_$B.log
  done
)
rm -f $P/capture.pt  # several GB of weights
ls -la $P
