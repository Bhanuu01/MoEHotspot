#!/bin/bash
# Pilot of step 17 of docs/results_checklist.md: the trainer's tests, the instruction by the rule fixed there, the largest
# micro-batch that fits, and five steps of both arms. Exit 0 only if all of it worked, so that the seeds can wait for it.
#   sbatch --export=ALL,WORK=$PWD jobs/run_grpo_long_pilot.sbatch
#SBATCH --job-name=long-pilot
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
#SBATCH --mem=96G
#SBATCH --time=2:00:00
source "${WORK:?}/jobs/steps.sh"
begin grpo_long_pilot
model olmoe
main_env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # as in grpo.sh
tests tests/test_grpo.py tests/test_answer_length.py
TRAIN=logs/gsm8k_train.jsonl
step lengths.json python experiments/moe_answer_length.py lengths --model $M --train $TRAIN --out $OUT || finish
fits() ( step memory_$1_$2.txt python experiments/moe_answer_length.py memory --model $M --train $TRAIN --arm $1 --micro-batch $2 --instruction "$(cat $OUT/instruction.txt)" )
for MICRO in 4 2; do
  if fits stock $MICRO && fits invariant $MICRO; then echo $MICRO > $OUT/micro_batch.txt; break; fi
done
[ -s $OUT/micro_batch.txt ] || { echo "### not even 2 sequences per backward pass fit"; FAIL=1; finish; }
for ARM in invariant stock; do
  bash jobs/grpo.sh ${OUT#logs/} $ARM 0 5 --new-tokens 1024 --micro-batch $(cat $OUT/micro_batch.txt) --instruction "$(cat $OUT/instruction.txt)" \
    --eval-every 5 --eval-questions 128 --checkpoint-every 0 || FAIL=1
done
[ $FAIL = 0 ] && python - $OUT <<'PY' || FAIL=1
import json, sys
hours = 0
for arm in ("stock", "invariant"):
    steps = [s for s in map(json.loads, open(f"{sys.argv[1]}/{arm}_s0/log.jsonl")) if "reward" in s]
    assert len(steps) == 5, arm
    mean = lambda k: sum(s[k] for s in steps[1:]) / len(steps[1:])
    each = {k: mean(k) for k in ("sample_s", "train_s", "update_s")}
    hours += (200 * sum(each.values()) + 6 * 11 * mean("sample_s") + 300) / 3600  # six evaluations of 1,319 questions, loading, checkpoint
    print(arm, {k: round(v, 2) for k, v in each.items()}, "peak GiB", round(max(s["peak_gib"] for s in steps), 1), "tokens per answer", round(mean("length")),
          "ended", f"{mean('ended'):.1%}", "reward", f"{mean('reward'):.3f}", "gap", f"{mean('gap_mean'):.4g}")
print(f"expected time of one seed: {hours:.1f} h")
PY
cat $OUT/lengths.md
finish
