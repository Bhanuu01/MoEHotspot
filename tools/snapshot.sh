#!/bin/bash
# Copy one commit to the cluster as its own folder, so a queued job keeps the code it was submitted with.
# Usage: tools/snapshot.sh <ssh command...>      (copies HEAD; prints the folder)
# The folder is /scratch/$USER/moehotspot_<commit>; environment, logs and kernel cache are links to the
# main folder, and the queue folders and the worker script sit where run_worker_q.sbatch expects them.
set -euo pipefail
COMMIT=$(git rev-parse --short HEAD)
git archive HEAD -- '*.py' moehotspot experiments tests tools examples jobs pyproject.toml | "$@" "
  set -e
  D=/scratch/\$USER/moehotspot_$COMMIT
  [ ! -e \$D ] || { echo \"\$D exists already\" >&2; exit 1; }
  mkdir \$D && cd \$D && tar xf - && mv jobs/run_worker_q.sbatch jobs/queue* .
  for shared in venv venv_vllm logs triton_cache; do ln -s ../moehotspot/\$shared \$shared; done
  echo \$D"
