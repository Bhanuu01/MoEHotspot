"""A sampler process for test_vllm_sampler.py: Transformers in vLLM's place, so training must give the bits of one process."""
import argparse
import os
import sys
from multiprocessing.connection import Connection

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments"), os.path.dirname(os.path.abspath(__file__))]
import conftest  # noqa: F401  without a GPU: the interpreter and its corrections
import moe_grpo as grpo
import moe_vllm_sampler as remote
import torch
from transformers import AutoModelForCausalLM


class Transformers:
    name = "transformers"

    def __init__(self, folder):
        model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16).to("cuda" if torch.cuda.is_available() else "cpu").eval()
        self.model = grpo.prepare(model, "stock")
        self.routes = grpo.Routes(self.model)

    @torch.no_grad()
    def load(self, path):
        new = dict(remote.open_weights(path))
        for name, x in remote.checkpoint_weights(self.model):
            x.copy_(new[name])
        remote.unpin(new[name])

    def generate(self, prompts, steps, eos, seed):
        if steps == 13:
            raise ValueError("unlucky")
        made = grpo.sample(self.model, self.routes, prompts, steps, set(eos), torch.Generator(device=self.model.device).manual_seed(seed))
        return tuple([x[v].tolist() for x, v in zip(made[name], made["valid"])] for name in ("tokens", "logp"))

    def rest(self):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name, kind in (("--model", str), ("--fd", int), ("--slots", int), ("--new-tokens", int)):
        ap.add_argument(name, type=kind)
    args = ap.parse_args()
    remote.serve(Connection(args.fd), Transformers(args.model))
