#!/bin/bash
# Pilot of step 4: 20 steps of two arms, to measure time, memory and GPU use and to see both log-probs agree.
# First the sampler's tests, because they need a GPU for the CUDA graphs.
cd "${WORK:-/scratch/$USER/moehotspot}"
source venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # as in grpo.sh
python -m pytest -q -p no:cacheprovider tests/test_grpo.py || exit 1
P=grpo_pilot_$SLURM_JOB_ID$TAG FAIL=0
for ARM in invariant stock; do
  bash jobs/grpo.sh $P $ARM 0 20 --eval-every 10 --checkpoint-every 10 || FAIL=1
  awk -F', ' '{split($2, u, " "); if (u[1] > 0) go = 1; if (go) {s += u[1]; n++}} END {if (n) print "GPU use", s / n, "% over", n * 10, "s"}' logs/$P/${ARM}_s0/gpu_use.csv
done
exit $FAIL
