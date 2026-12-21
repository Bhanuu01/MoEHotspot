#!/bin/bash
# Step 11 of docs/results_checklist.md: sampler against trainer in every bit, at scale, one model per job.
#   sbatch --job-name=scale-olmoe --export=ALL,WORK=$PWD,MODEL=olmoe jobs/run_scale.sbatch      (mixtral, qwen)
# Finished rounds are kept, so a cancelled job can be submitted again and goes on where it stopped.
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --constraint=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append
set -uo pipefail
cd "${WORK:?}"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache PYTORCH_ALLOC_CONF=expandable_segments:True
case ${MODEL:?} in
  mixtral) M=/scratch/$USER/models/Mixtral-8x7B-Instruct-v0.1; LONG=8000; [ -f logs/fused_best.env ] && source logs/fused_best.env ;;
  qwen) M=/scratch/$USER/models/Qwen3-30B-A3B-Instruct-2507; LONG=8000; [ -f logs/qwen_fused_best.env ] && source logs/qwen_fused_best.env ;;
  olmoe) M=/scratch/$USER/models/OLMoE-1B-7B-0924-Instruct; LONG=3900 ;;  # 4,096 positions at most
  *) echo "MODEL is mixtral, qwen or olmoe"; exit 2 ;;
esac
TEXTS=logs/texts
TEXT="--text gsm8k=logs/gsm8k_test.jsonl --text humaneval=$TEXTS/humaneval_test.jsonl,$TEXTS/humaneval_train.jsonl --text cnndm=$TEXTS/cnndm_test.jsonl,$TEXTS/cnndm_train.jsonl"
OUT=logs/scale_${MODEL}_$(basename "$PWD" | sed 's/.*_//')
mkdir -p $OUT
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee $OUT/gpu.txt
env | grep MOE_FUSED
# The comparison must be able to fail: stock on both sides has to show differences.
if ! grep -q "^CONTROL (stock): differences found" $OUT/control.log 2>/dev/null; then
  echo "### control $(date +%T)"
  python experiments/moe_exact_scale.py --model $M --text gsm8k=logs/gsm8k_test.jsonl --tokens 10000 --round 128 --control --out $OUT/control.jsonl > $OUT/control.log 2>&1
  tail -2 $OUT/control.log | cut -c1-600
  grep -q "^CONTROL (stock): differences found" $OUT/control.log || { echo "### control failed: stop"; exit 1; }
fi
echo "### scale $(date +%T)"
python experiments/moe_exact_scale.py --model $M $TEXT --tokens 350000 --long $LONG --out $OUT/scale.jsonl >> $OUT/scale.log 2>&1; RC=$?
grep -E "^\{|^TOTAL|^SCALE" $OUT/scale.log | cut -c1-420; [ $RC = 0 ] || tail -5 $OUT/scale.log | cut -c1-400
echo "### done $(date +%T), exit $RC"
exit $RC
