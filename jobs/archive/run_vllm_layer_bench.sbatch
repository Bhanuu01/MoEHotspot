#!/bin/bash
# Section 91: per-layer decode expert timing on real captured calls:
# stock grouped_mm vs MoEHotspot adaptive-mix vs vLLM fused_experts (CUDA graphs).
#SBATCH --job-name=moe-vllm
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/vllm_layer_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
export TRITON_DEFAULT_FP_FUSION=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
CAP=${CAP:-/scratch/$USER/moehotspot/moe_layer_capture_${SLURM_JOB_ID}.pt}
SKIP_CAPTURE=${SKIP_CAPTURE:-0}

echo "### Step 0: make sure the separate vLLM venv is installed"
if ! venv_vllm/bin/python -c "import vllm" 2>/dev/null; then
  [ -x venv_vllm/bin/python ] || /share/apps/anaconda3/2025.06/bin/python3 -m venv venv_vllm
  PIP_CACHE_DIR=/scratch/$USER/pip_cache venv_vllm/bin/pip install -q vllm || { echo "VLLM INSTALL FAILED"; }
fi
venv_vllm/bin/python -c "import vllm, torch, triton, transformers; print('VERSIONS vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__, 'transformers', transformers.__version__)"

echo "### Step 1: capture + stock vs ours (main venv)"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
if [ "$SKIP_CAPTURE" != "1" ]; then python experiments/moe_layer_capture_bench.py --save "$CAP" || exit 1; fi
deactivate

echo "### Step 2: vLLM fused_experts on the same calls (venv_vllm)"
source venv_vllm/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm
python experiments/moe_layer_vllm_bench.py --load "$CAP"
# Keep the capture for reruns; delete it manually when done (several GB).
