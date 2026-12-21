#!/bin/bash
# Step 8 of docs/results_checklist.md: Qwen3-30B-A3B with its experts chosen from BF16 (stock) or FP32 router logits.
# Submit from a snapshot folder: sbatch --export=ALL,WORK=$PWD jobs/run_router_ties.sbatch
# The same command continues a cancelled job if OUT names its folder; finished sequences and files are kept.
#SBATCH --job-name=qwen-ties
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --output=logs/router_ties_%j.out
set -uo pipefail
cd "${WORK:?}"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
P=${OUT:-logs/router_ties_$(basename "$PWD" | sed 's/.*_//')}
M=/scratch/$USER/models/Qwen3-30B-A3B-Instruct-2507
OLD=logs/consistency_qwen_0f15e4f/components.pt  # section 137: the sequences and stock's numbers
mkdir -p $P
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $P/gpu_use_$SLURM_JOB_ID.csv &
trap "kill $!" EXIT
python -m pytest -q -p no:cacheprovider tests/test_router_ties.py tests/test_mismatch.py || exit 1
[ -s $P/gen.pt ] || python - $OLD $P/gen.pt <<'PY' || exit 1
import sys, torch
d = torch.load(sys.argv[1], weights_only=False)
torch.save({"gen": {("stock", 1, "sample", 0, 128): {"tokens": d["tokens"], "logp": d["sampler_logp"]}}}, sys.argv[2])
PY
FAIL=0
for R in stock fp32; do
  echo "### breakdown, $R router $(date +%T)"
  [ -s $P/$R.pt ] || python experiments/moe_mismatch_components.py components --model $M --prompts logs/gsm8k_prompts_qwen.pt --gen $P/gen.pt \
    --router $R --only none,dense+norm,attn+dense+router+experts+norm --arms repeat-T1,T1-replay --workers 6 \
    --out $P/$R.pt > $P/$R.log 2>&1 || FAIL=1
  tail -3 $P/$R.log | cut -c1-300
done
python - $OLD $P/stock.pt <<'PY' || FAIL=1
import sys, torch
a, b = (torch.load(f, weights_only=False) for f in sys.argv[1:])
same = torch.equal(a["t2_logp"], b["t2_logp"]) and torch.equal(a["results"]["none"]["logp"], b["results"]["none"]["logp"])
print("stock's numbers equal section 137's bit for bit:", same)
PY
echo "### accuracy $(date +%T)"
[ -s $P/accuracy.json ] || python experiments/moe_router_ties.py accuracy --model $M --test logs/gsm8k_test.jsonl --out $P/accuracy.json || FAIL=1
python experiments/moe_router_ties.py report --stock $P/stock.pt --fp32 $P/fp32.pt --accuracy $P/accuracy.json --out $P/ties.md || FAIL=1
echo "### done $(date +%T), exit $FAIL"
exit $FAIL
