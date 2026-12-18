#!/bin/bash
# Pilot of step 4: 20 steps of two arms, to measure time and memory and to see both log-probs agree.
FAIL=0
for ARM in invariant stock; do
  bash "${WORK:-/scratch/$USER/moehotspot}/jobs/grpo.sh" grpo_pilot_$SLURM_JOB_ID $ARM 0 20 --eval-every 10 --checkpoint-every 10 || FAIL=1
done
exit $FAIL
