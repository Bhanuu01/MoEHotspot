#!/bin/bash
# vLLM engine end to end at every speed-table point, main and extension (reference row, not bit-exact),
# 3 processes. Merges the former 45_vllm_e2e and 48_vllm_ext: one engine load per prompt length.
# Runs after 47_matrix_ext, which saves the extension prompts in logs/tokens_$J.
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
deactivate
source venv_vllm/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm
# /home is at its file-count quota (30k files): the first run of this step (job 26412093,
# 21:22) failed at engine start with "Disk quota exceeded: ~/.cache/flashinfer". Keep every
# cache and config of vLLM, FlashInfer and torch.compile on /scratch.
export XDG_CACHE_HOME=/scratch/$USER/moehotspot/cache_home XDG_CONFIG_HOME=/scratch/$USER/moehotspot/config_home
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/moehotspot/home_vllm   # FlashInfer uses $HOME/.cache otherwise
export HOME=/scratch/$USER/moehotspot/home_vllm   # anything else that writes under ~ (e.g. ~/.config)
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HOME"
python -c "import vllm, torch; print('VERSIONS vllm', vllm.__version__, 'torch', torch.__version__)"
for R in 1 2 3; do
  echo "### Process repeat $R"
  for spec in "128 1,2,4,8,16,32,64,96,128,192,256" "512 1,2,4,8,16,32,64,128" "1024 1,2,4,8,16,32,64,128" \
              "2048 1,2,4,8,16,32,64,128" "8192 1,2,4,8" "32768 1"; do
    set -- $spec
    python experiments/mixtral_vllm_e2e.py --prompt-length $1 --batch-sizes "$2" --new-tokens 64 --repeats 3 \
      --tokens-dir "logs/tokens_${J}" --output-csv "logs/refresh_vllm_p${1}_r${R}_${J}.csv" || true
  done
done
