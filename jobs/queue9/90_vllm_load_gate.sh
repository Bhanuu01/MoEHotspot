#!/bin/bash
# Gate, on the GPU node and in the environment the next steps use: every compiled FlashInfer op in
# the cache must load (job 26981673 failed on moe_utils.so, GLIBCXX_3.4.32), else the queue stops.
# Steps 91 and 92 then run the real engine and kernels.
set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
source tools/vllm_env.sh
python - <<'PY' || { echo "vLLM gate FAILED, stopping the queue"; touch queue9/STOP; exit 1; }
import ctypes, glob, os, sys
import torch, flashinfer, vllm
root = os.path.join(os.environ["HOME"], ".cache", "flashinfer", flashinfer.__version__)
libs = sorted(glob.glob(os.path.join(root, "**", "*.so"), recursive=True))
print(f"torch {torch.__version__}, vllm {vllm.__version__}, flashinfer {flashinfer.__version__}, "
      f"LD_PRELOAD={os.environ.get('LD_PRELOAD')}")
if not libs:
    sys.exit(f"no compiled FlashInfer ops under {root}")
bad = []
for lib in libs:
    try:
        ctypes.CDLL(lib)
    except OSError as e:
        bad.append(f"{lib}: {e}")
print(f"{len(libs) - len(bad)}/{len(libs)} compiled FlashInfer ops load")
if bad:
    sys.exit("\n".join(bad))
PY
