#!/bin/bash
# Ordinary generate(): grouped_mm (the faster stock), tuned SonicMoE, moehotspot.patch(), and
# moehotspot.generate. Last, because the CPU limits these runs and the cluster cancels jobs with low
# GPU use. generate() as shipped is not repeated (sections 130 and 133).
set -uo pipefail
P=logs/fair_${SLURM_JOB_ID}
mkdir -p $P
for R in 1 2 3; do
  for MODEL in mixtral qwen; do
    echo "### $MODEL, process $R $(date +%T)"
    (
      source venv/bin/activate
      export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=$PWD/triton_cache
      source tools/sonicmoe_env.sh
      if [ $MODEL = mixtral ]; then
        M=/scratch/$USER/models/Mixtral-8x7B-Instruct-v0.1; source logs/fused_best.env
      else
        M=/scratch/$USER/models/Qwen3-30B-A3B-Instruct-2507; source logs/qwen_fused_best.env
      fi
      python experiments/mixtral_generate_benchmark.py --model $M --real-text logs/gsm8k_test.jsonl \
        --implementations generate+grouped,generate+sonicmoe,generate+moehotspot,moehotspot+fkv \
        --batch-sizes 1,4,16,32,64,128 --output-csv $P/${MODEL}_generate_r$R.csv 2>&1 | tee $P/${MODEL}_generate_r$R.log
    )
  done
done
# Every SonicMoE tuning of the job, the decode shapes included
source venv/bin/activate
python - logs/quack_${SLURM_JOB_ID} <<'PY' | tee $P/sonicmoe_tuning.txt
import sys
sys.path[:0] = [".", "experiments"]
from moe_layer_fair_bench import sonicmoe_records, untuned
records = sonicmoe_records(sys.argv[1])
print(f"{len(records)} tunings, {sum(r['failed'] for r in records)} of {sum(r['candidates'] for r in records)} "
      f"candidates failed, {len(untuned(records))} tunings not usable")
for r in records:
    print(r["kernel"], r["failed"], "/", r["candidates"], r["best"], r["best_ms"], r["key"])
PY
grep -l "pool worker died" $P/*.log && echo "WARNING: SonicMoE compile workers died"
ls -la $P
