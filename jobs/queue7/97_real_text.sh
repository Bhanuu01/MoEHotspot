#!/bin/bash
# The section 107 comparison on real text (GSM8K windows) instead of the repeated filler sentence,
# then the vLLM engine on the same token ids. Three processes each.
set -uo pipefail
cd /scratch/$USER/moehotspot
P=logs/realtext_${SLURM_JOB_ID}
mkdir -p $P
[ -f logs/gsm8k_test.jsonl ] || { echo "missing logs/gsm8k_test.jsonl (tools/make_gsm8k_prompts.py)"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
POINTS=("128 1,2,4,8,16,32,64,96,128" "512 1,4,16,64,128" "2048 1,8,32")
for R in 1 2 3; do
  for SPEC in "${POINTS[@]}"; do
    set -- $SPEC
    (
      source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
      python experiments/mixtral_cuda_graph_decode_benchmark.py --real-text logs/gsm8k_test.jsonl \
        --implementations stock-default,stock-grouped_mm+graph,hybrid@adaptive-all-fused/128+graph \
        --prompt-length $1 --batch-sizes $2 --new-tokens 64 --repeats 3 \
        --save-tokens $P/tokens_r$R --output-csv $P/ours_p$1_r$R.csv
    ) 2>&1 | tee $P/ours_p$1_r$R.log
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
      python experiments/mixtral_vllm_e2e.py --prompt-length $1 --batch-sizes $2 --tokens-dir $P/tokens_r$R \
        --output-csv $P/vllm_p$1_r$R.csv
    ) 2>&1 | tee $P/vllm_p$1_r$R.log
  done
done
ls -la $P
