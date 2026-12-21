#!/bin/bash
# Gate for the moehotspot package. The kernel file moved and gained a per-route output and two
# guards, so the section 119 stress test is repeated on it. Nothing later in this queue counts
# if this step fails, so a failure stops the worker before the next script.
# 1. tests/ on the GPU (CUDA-graph replay is only tested here). 2. exactness stress test.
set -uo pipefail
cd "${WORK:-/scratch/$USER/moehotspot}"
P=logs/package_${SLURM_JOB_ID}
mkdir -p $P
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
FAIL=0
if python -c "import pytest" 2>/dev/null; then
  python -m pytest -q -p no:cacheprovider tests 2>&1 | tee $P/pytest.log
  [ ${PIPESTATUS[0]} -eq 0 ] || FAIL=1
else
  echo "pytest is not installed in venv: tests NOT run"; FAIL=1
fi
python experiments/moe_exact_stress.py --json $P/stress.json 2>&1 | tee $P/stress.log
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=1
python - $P/stress.json <<'PY' || FAIL=1
import json, sys
text = json.load(open(sys.argv[1]))
print("cases", text["cases"], "mismatches", len(text["mismatches"]))
sys.exit(bool(text["mismatches"]) or not text["cases"])
PY
if [ $FAIL -eq 0 ]; then
  echo "### PACKAGE GATE PASSED"
else
  echo "### PACKAGE GATE FAILED: stopping the queue"
  touch "${QDIR:-queue10}/STOP"
fi
exit $FAIL
