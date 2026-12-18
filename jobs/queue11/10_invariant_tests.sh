#!/bin/bash
# Gate for the invariant forward: its unit tests on the GPU (interpreter-only until now), and the tests of
# the mismatch breakdown. A failure stops the queue.
set -uo pipefail
cd "${WORK:-/scratch/$USER/moehotspot}"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
nvidia-smi --query-gpu=name,driver_version --format=csv
if python -m pytest -q -p no:cacheprovider tests/test_invariant.py tests/test_mismatch.py; then
  echo "### INVARIANT TESTS PASSED"
else
  echo "### INVARIANT TESTS FAILED: stopping the queue"; touch "${QDIR:-queue11}/STOP"; exit 1
fi
