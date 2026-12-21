#!/bin/bash
# Sections 125-126 (owner's request 2026-12-13, "run both in one gpu"): sampler-vs-trainer log-prob
# mismatch (stock, ours, vLLM default, vLLM batch-invariant) and router near-ties. One H200.
set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
P=logs/rl_${J}
mkdir -p $P
nvidia-smi --query-gpu=name,memory.total --format=csv
main_env() {
  source venv/bin/activate
  export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
  source logs/fused_best.env
}
# 1. Transformers samplers: stock and ours
( main_env; python experiments/moe_rl_mismatch.py generate --out $P/gen_hf.pt ) 2>&1 | tee $P/gen_hf.log
[ -f $P/gen_hf.pt ] || { echo "HF GENERATE FAILED"; exit 1; }
# 2. vLLM samplers, default then batch-invariant (same environment as 48d / 70)
(
  source venv_vllm/bin/activate
  export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm
  export XDG_CACHE_HOME=/scratch/$USER/moehotspot/cache_home XDG_CONFIG_HOME=/scratch/$USER/moehotspot/config_home
  export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
  export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/moehotspot/home_vllm HOME=/scratch/$USER/moehotspot/home_vllm
  export LD_PRELOAD=/usr/lib64/libstdc++.so.6
  python experiments/moe_rl_sampler_vllm.py --study 125 --out $P/gen_vllm.pt 2>&1 | tee $P/gen_vllm.log
  VLLM_BATCH_INVARIANT=1 python experiments/moe_rl_sampler_vllm.py --study 125 --out $P/gen_vllm_bi.pt 2>&1 | tee $P/gen_vllm_bi.log
)
G="$P/gen_hf.pt"
[ -f $P/gen_vllm.pt ] && G="$G $P/gen_vllm.pt"
[ -f $P/gen_vllm_bi.pt ] && G="$G $P/gen_vllm_bi.pt"
# 3. Trainer scoring (one pass and decode path) + router logits
( main_env; python experiments/moe_rl_mismatch.py score --gen $G --out $P/score.pt ) 2>&1 | tee $P/score.log
ls -la $P
