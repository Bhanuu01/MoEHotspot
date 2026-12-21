#!/bin/bash
# Section 122 (owner's request 2026-12-13): batch invariance and stock equality of vLLM's fused MoE
# kernel, default and batch-invariant mode, on the same real rows and placements as section 120;
# plus CUDA-graph time per call at batch 1/4/16/64/128 next to ours.
set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
P=logs/vllm_batchinv_${J}
mkdir -p $P
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
# 1. Capture rows, weights, stock outputs and our times (main venv)
(
  source venv/bin/activate
  export TRITON_DEFAULT_FP_FUSION=1
  export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
  source logs/fused_best.env
  python experiments/moe_batch_invariance.py --json $P/unused.json --save-pool $P/pool.pt
) 2>&1 | tee $P/capture.log
[ -f $P/pool.pt ] || { echo "CAPTURE FAILED"; exit 1; }
# 2. vLLM, default and batch-invariant mode (vLLM venv, same environment as 48d)
source venv_vllm/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm
export XDG_CACHE_HOME=/scratch/$USER/moehotspot/cache_home XDG_CONFIG_HOME=/scratch/$USER/moehotspot/config_home
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/moehotspot/home_vllm
export HOME=/scratch/$USER/moehotspot/home_vllm
export LD_PRELOAD=/usr/lib64/libstdc++.so.6
python -c "import vllm, torch; print('VERSIONS vllm', vllm.__version__, 'torch', torch.__version__)"
grep -rln "VLLM_BATCH_INVARIANT" $(python -c "import vllm, os; print(os.path.dirname(vllm.__file__))") | head -5
python experiments/moe_batch_invariance_vllm.py --load $P/pool.pt --json $P/vllm_default.json 2>&1 | tee $P/vllm_default.log
VLLM_BATCH_INVARIANT=1 python experiments/moe_batch_invariance_vllm.py --load $P/pool.pt --json $P/vllm_bi.json 2>&1 | tee $P/vllm_bi.log
rm -f $P/pool.pt   # 3 layers of expert weights; not kept
