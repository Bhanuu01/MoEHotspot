"""Run Mixtral with the MoEHotspot kernels. Needs a CUDA GPU with about 100 GB of memory.

    python examples/quickstart.py /path/to/Mixtral-8x7B-Instruct-v0.1
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import moehotspot

path = sys.argv[1] if len(sys.argv) > 1 else "mistralai/Mixtral-8x7B-Instruct-v0.1"
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}).eval()
chat = [{"role": "user", "content": "Explain mixture-of-experts models in two sentences."}]
inputs = tokenizer.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt", return_dict=True)
ids = inputs["input_ids"].to("cuda")

moehotspot.patch(model)

# 1. Ordinary Transformers generation, now with our expert kernels.
out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=64, do_sample=False)
print(tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True))

# 2. Greedy decoding replayed from a CUDA graph: the faster path, for prompts of equal length.
out = moehotspot.generate(model, ids, max_new_tokens=64, eos_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(out[0], skip_special_tokens=True))
