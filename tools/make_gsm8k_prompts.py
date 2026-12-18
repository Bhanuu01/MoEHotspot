"""Section 127 prompts: the first 128 questions of the GSM8K test set (openai/grade-school-math,
test.jsonl), each wrapped in the model's chat template with one instruction line. Run on the login node
(needs network and the tokenizer only). Writes the prompts and, next to them, the raw file.

Usage: python tools/make_gsm8k_prompts.py [output] [model folder]   (default: Mixtral, logs/gsm8k_prompts.pt)"""
import json
import os
import sys
import urllib.request

import torch
from transformers import AutoTokenizer

URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
MODEL = sys.argv[2] if len(sys.argv) > 2 else f"/scratch/{os.environ.get('USER', 'sa9876')}/models/Mixtral-8x7B-Instruct-v0.1"
N = 128
out = sys.argv[1] if len(sys.argv) > 1 else "logs/gsm8k_prompts.pt"
raw = os.path.join(os.path.dirname(out), "gsm8k_test.jsonl")
if not os.path.exists(raw):
    urllib.request.urlretrieve(URL, raw)
rows = [json.loads(l) for l in open(raw)]
tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
ids = []
for r in rows[:N]:
    msg = [{"role": "user", "content": r["question"] + "\nSolve it step by step, then end with: The answer is <number>."}]
    x = tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=True)
    if hasattr(x, "keys"):
        x = x["input_ids"]
    ids.append([int(t) for t in x])
lens = [len(x) for x in ids]
torch.save({"source": URL, "n_test_rows": len(rows), "questions": [r["question"] for r in rows[:N]],
            "answers": [r["answer"] for r in rows[:N]], "prompt_ids": ids, "eos": tok.eos_token_id}, out)
print(f"{len(ids)} prompts, tokens min {min(lens)} median {sorted(lens)[len(lens)//2]} max {max(lens)}; eos {tok.eos_token_id}")
print(tok.decode(ids[0]))
