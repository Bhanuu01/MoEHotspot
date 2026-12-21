#!/bin/bash
# Gate: the new code's tests, then every kernel on a few real Mixtral calls, both baselines tuned.
# The benchmark exits with an error if SonicMoE's candidates failed or a CuteDSL lookup found no
# tuned setting, or if our kernels are not equal to stock. Any failure stops the queue.
set -uo pipefail
Q=${QDIR:-queue15}
P=logs/fair_${SLURM_JOB_ID}
mkdir -p $P/gate
fail() { echo "GATE FAILED: $1"; touch $Q/STOP; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
M=/scratch/$USER/models/Mixtral-8x7B-Instruct-v0.1
(
  source venv/bin/activate
  export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=$PWD/triton_cache
  python -m pytest -q -p no:cacheprovider tests/test_fair_bench.py || exit 1
  source tools/sonicmoe_env.sh
  source logs/fused_best.env
  python experiments/moe_layer_fair_bench.py capture --model $M --batch-sizes 1,16 --layers 15 --calls $P/gate/calls.pt &&
  python experiments/moe_layer_fair_bench.py transformers --calls $P/gate/calls.pt --captures 1 \
    --save-stock $P/gate/stock.pt --output $P/gate/transformers.json
) 2>&1 | tee $P/gate/transformers.log || fail "Transformers side"
grep -q "pool worker died" $P/gate/transformers.log && fail "SonicMoE's compile workers died"
(
  source tools/vllm_env.sh
  python experiments/moe_layer_fair_bench.py vllm --calls $P/gate/calls.pt --stock $P/gate/stock.pt --captures 1 \
    --tune-folder $PWD/$P/flashinfer --output $P/gate/vllm.json
) 2>&1 | tee $P/gate/vllm.log || fail "vLLM side"
python3 - $P/gate/transformers.json <<'PY' || fail "our kernels differ from stock"
import json, sys
rows = [r for r in json.load(open(sys.argv[1]))["rows"] if r["implementation"] == "moehotspot"]
sys.exit(0 if rows and all(r["equal_to_stock"] for r in rows) else 1)
PY
rm -f $P/gate/calls.pt $P/gate/stock.pt  # several GB of weights
echo "gate passed"
