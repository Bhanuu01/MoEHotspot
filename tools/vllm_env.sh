# Sourced by the vLLM steps (jobs/queue9): the vLLM environment of jobs/queue7, plus the libstdc++ fix.
source venv_vllm/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm
export XDG_CACHE_HOME=/scratch/$USER/moehotspot/cache_home XDG_CONFIG_HOME=/scratch/$USER/moehotspot/config_home
# /home is at its file quota: keep every vLLM and FlashInfer cache on /scratch (job 26412093)
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
export HOME=/scratch/$USER/moehotspot/home_vllm FLASHINFER_WORKSPACE_BASE=/scratch/$USER/moehotspot/home_vllm
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HOME"
# Anaconda's libstdc++ (6.0.29) lacks GLIBCXX_3.4.32, which FlashInfer's compiled ops need;
# the system one (6.0.33) has it (job 26981673, steps 97 and 98 failed on this)
export LD_PRELOAD=/usr/lib64/libstdc++.so.6
