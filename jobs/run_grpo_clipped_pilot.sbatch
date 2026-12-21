#!/bin/bash
# Pilot of step 6: the tests of experiments/moe_grpo.py on the GPU (CUDA graphs need one), then 20 steps of each arm with
# the settings of the full run. Exit 0 only if all passed, so the seeds can wait for it (afterok).
#   sbatch --export=ALL,WORK=$PWD jobs/run_grpo_clipped_pilot.sbatch
#SBATCH --job-name=ppo-pilot
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1:30:00
#SBATCH --output=logs/grpo_clipped_pilot_%j.out
cd "${WORK:?}"
source venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # as in grpo.sh
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
python -m pytest -q -p no:cacheprovider --durations=5 tests/test_grpo.py || exit 1
P=grpo_clipped_pilot_$SLURM_JOB_ID FAIL=0
for ARM in invariant stock direct replay; do
  bash jobs/grpo.sh $P $ARM 0 20 --objective clipped --parts 4 --eval-every 20 --eval-questions 512 --checkpoint-every 0 || FAIL=1
done
python - logs/$P <<'PY' || FAIL=1
import json, sys
hours = 0
for arm in ("stock", "direct", "invariant", "replay"):
    steps = [s for s in map(json.loads, open(f"{sys.argv[1]}/{arm}_s0/log.jsonl")) if "reward" in s]
    assert len(steps) == 20, arm
    mean = lambda k: sum(s[k] for s in steps[5:]) / len(steps[5:])
    each = {k: mean(k) for k in ("sample_s", "recompute_s", "train_s", "update_s")}
    hours += (200 * sum(each.values()) + 600) / 3600  # ten minutes of loading, evaluation and checkpoint
    print(arm, {k: round(v, 2) for k, v in each.items()}, "peak GiB", round(max(s["peak_gib"] for s in steps), 1),
          "gap", f"{mean('gap_mean'):.4g}", "outside", f"{mean('outside'):.3%}", "checked", sum(s["checked"] for s in steps))
print(f"expected time of one seed: {hours:.1f} h")
PY
exit $FAIL
