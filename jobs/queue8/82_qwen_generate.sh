#!/bin/bash
# Qwen3-30B-A3B through ordinary model.generate(): as shipped, without the batched_mm switch,
# SonicMoE, moehotspot.patch(), and moehotspot.generate. Then the vLLM engine on the same prompts.
set -uo pipefail
cd /scratch/$USER/moehotspot
M=/scratch/$USER/models/Qwen3-30B-A3B-Instruct-2507
P=logs/qwen_generate_${SLURM_JOB_ID}
mkdir -p $P
for R in 1 2 3; do
  for TEXT in filler real; do
    ARG=""; [ $TEXT = real ] && ARG="--real-text logs/gsm8k_test.jsonl"
    echo "### generate(), $TEXT prompts, process $R $(date +%T)"
    (
      source venv/bin/activate
      export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
      [ -f logs/qwen_fused_best.env ] && source logs/qwen_fused_best.env
      K=/scratch/$USER/moehotspot/hub_kernels
      export LOCAL_KERNELS=kernels-community/sonic-moe=$K/sonic-moe:kernels-community/einops=$K/einops HF_HUB_OFFLINE=1
      python experiments/mixtral_generate_benchmark.py --model $M $ARG --batch-sizes 1,4,16,32,64,128 \
        --output-csv $P/generate_${TEXT}_r$R.csv
    ) 2>&1 | tee $P/generate_${TEXT}_r$R.log
  done
done
for R in 1 2 3; do
  echo "### vLLM engine, process $R $(date +%T)"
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
    python experiments/mixtral_vllm_e2e.py --model $M --prompt-length 128 --batch-sizes 1,4,16,32,64,128 \
      --output-csv $P/vllm_r$R.csv
  ) 2>&1 | tee $P/vllm_r$R.log
done
ls -la $P
