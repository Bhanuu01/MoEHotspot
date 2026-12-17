#!/bin/bash
# Download Qwen3-30B-A3B-Instruct-2507 (Apache-2.0, about 61 GB of BF16 safetensors) to /scratch.
# Pinned to one revision so every result refers to the same weights. Run once, on the cluster.
set -euo pipefail
REV=0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe
DEST=/scratch/$USER/models/Qwen3-30B-A3B-Instruct-2507
cd /scratch/$USER/moehotspot
source venv/bin/activate
export HF_HOME=${HF_HOME:-/scratch/$USER/.huggingface}
mkdir -p "$DEST"
hf download Qwen/Qwen3-30B-A3B-Instruct-2507 --revision $REV --local-dir "$DEST"
du -sh "$DEST"
python - "$DEST" <<'PY'
import json, sys
c = json.load(open(sys.argv[1] + "/config.json"))
print({k: c[k] for k in ("hidden_size", "moe_intermediate_size", "num_hidden_layers", "num_experts", "num_experts_per_tok")})
PY
