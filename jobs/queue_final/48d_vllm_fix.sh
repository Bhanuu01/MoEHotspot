#!/bin/bash
# vLLM end to end, second fix. 48c (caches on /scratch) got past the quota, but vLLM's default MoE
# backend on H200 (FlashInfer CuteDSL) JIT-builds moe_utils.so against the system libstdc++
# (GLIBCXX_3.4.32), and the conda Python loads its older libstdc++ first, so the engine failed to
# start at every point. Fix: preload the system libstdc++ (/usr/lib64, has GLIBCXX_3.4.32).
# If the engine still fails to start for a prompt length, that run is retried with vLLM's Triton
# MoE backend (--moe-backend triton) and the CSV is named *_triton_*.
set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
source venv_vllm/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm
export XDG_CACHE_HOME=/scratch/$USER/moehotspot/cache_home XDG_CONFIG_HOME=/scratch/$USER/moehotspot/config_home
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/moehotspot/home_vllm
export HOME=/scratch/$USER/moehotspot/home_vllm   # /home is at its file-count quota
export LD_PRELOAD=/usr/lib64/libstdc++.so.6
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HOME"
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
python -c "import vllm, torch; print('VERSIONS vllm', vllm.__version__, 'torch', torch.__version__)"
TOK=logs/tokens_26412093
for R in 1 2 3; do
  echo "### Process repeat $R"
  for spec in "128 1,2,4,8,16,32,64,96,128,192,256" "512 1,2,4,8,16,32,64,128" "1024 1,2,4,8,16,32,64,128" \
              "2048 1,2,4,8,16,32,64,128" "8192 1,2,4,8" "32768 1"; do
    set -- $spec
    OUT="logs/refresh_vllm_p${1}_r${R}_${J}.csv"
    python experiments/mixtral_vllm_e2e.py --prompt-length $1 --batch-sizes "$2" --new-tokens 64 --repeats 3 \
      --tokens-dir "$TOK" --output-csv "$OUT" || true
    if [ ! -s "$OUT" ]; then
      echo "engine failed at p$1 r$R with the default MoE backend; retry with triton"
      python experiments/mixtral_vllm_e2e.py --prompt-length $1 --batch-sizes "$2" --new-tokens 64 --repeats 3 \
        --moe-backend triton --tokens-dir "$TOK" --output-csv "logs/refresh_vllm_p${1}_triton_r${R}_${J}.csv" || true
    fi
  done
done
