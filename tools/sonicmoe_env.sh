# Sourced by steps that run SonicMoE, after the main venv: a SonicMoE whose autotuner works.
# Needs P, the step's log folder. Pinned local copies (b8e666eb, einops bd3d771e), no internet.
K=/scratch/$USER/moehotspot/hub_kernels
export LOCAL_KERNELS=kernels-community/sonic-moe=$K/sonic-moe:kernels-community/einops=$K/einops HF_HUB_OFFLINE=1
# Its compile workers must be able to import the kernel (tools/sonicmoe_shim.py says why).
python tools/sonicmoe_shim.py "$P/shim" || exit 1
export PYTHONPATH=$PWD/$P/shim:$PWD:$PWD/experiments${PYTHONPATH:+:$PYTHONPATH}
# The GPU's architecture for the workers, which must not open the GPU. SonicMoE sets both variables the
# same way (quack/cache/_pool_preload.py), but under `kernels` only after CuTe DSL has read them.
export QUACK_ARCH=${QUACK_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')}
export CUTE_DSL_ARCH=sm_${QUACK_ARCH}a
# A cache of this job alone: ~/.quack holds the failed tunings of jobs 26981673 and 27024312, which
# SonicMoE would load instead of tuning. Shared by the steps of a job, so each shape is tuned once.
export QUACK_CACHE_DIR=$PWD/logs/quack_${SLURM_JOB_ID}
mkdir -p "$QUACK_CACHE_DIR"
