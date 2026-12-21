"""vLLM as the sampler of moe_grpo.py: a second process on the same GPU, in vLLM's own environment.

The trainer writes its weights into a safetensors file in shared memory (/dev/shm), under the names the checkpoint has. For
every batch vLLM wakes up, loads that file, samples, and sleeps again without weights and cache, so each of the two has the
GPU's memory while it works. Requests and answers go through a pipe.

  python moe_vllm_sampler.py check --model DIR --prompts logs/gsm8k_prompts_olmoe.pt    (the trainer's environment, one GPU)

checks on the GPU that vLLM really samples from the trainer's weights: every weight tensor is changed at random, and vLLM's
log-probs must follow the changed model as closely as they followed the first one. ``serve`` is what SamplerProcess starts.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import ctypes
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pipe
from multiprocessing.connection import Connection

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repository root
SERVER = f"source tools/vllm_env.sh && unset PYTORCH_CUDA_ALLOC_CONF && exec python {shlex.quote(os.path.abspath(__file__))} serve"


# ---------------------------------------------------------------- weights
def checkpoint_weights(model):
    """(name in the checkpoint, view of the parameter) of every weight. Transformers stacks what the files keep per expert.

    For OLMoE and Qwen3. Mixtral's files have other names, which ``SamplerProcess.connect`` would notice.
    """
    for name, p in model.named_parameters():
        base, _, last = name.rpartition(".")
        if base.endswith(".experts") and last in ("gate_up_proj", "down_proj"):
            for i, expert in enumerate(p.detach()):
                parts = {"down_proj": expert} if last == "down_proj" else dict(zip(("gate_proj", "up_proj"), expert.chunk(2)))
                for kind, x in parts.items():
                    yield f"{base}.{i}.{kind}.weight", x
        else:
            yield name, p.detach()


def last_cuda_error():
    """CUDA's last error, which is forgotten with this call. If it stayed, PyTorch would blame its next kernel for it."""
    return ctypes.CDLL(f"libcudart.so.{torch.version.cuda.split('.')[0]}").cudaGetLastError()  # the one PyTorch has loaded


def map_file(path, pin):
    """The bytes of a file in shared memory as a tensor; pinned, so that the GPU reads and writes them fast."""
    data = torch.from_file(path, shared=True, size=os.path.getsize(path), dtype=torch.uint8)
    if pin and torch.cuda.is_available():
        error = int(torch.cuda.cudart().cudaHostRegister(data.data_ptr(), data.numel(), 0))
        if error:
            last_cuda_error()
            print(f"the shared weights stay unpinned (error {error}), which is slower", flush=True)
    return data


def unpin(x):
    """To be called with one view of a pinned file before the last one goes; else its addresses cannot be pinned again."""
    if torch.cuda.is_available() and x.is_pinned():
        torch.cuda.synchronize()
        error = int(torch.cuda.cudart().cudaHostUnregister(x.untyped_storage().data_ptr()))
        if error:
            last_cuda_error()
            print(f"the shared weights stay pinned (error {error})", flush=True)


def open_weights(path, pin=True):
    """[(name, tensor)] of a safetensors file with BF16 weights, as views of the file."""
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    data = map_file(path, pin)[8 + size:]
    return [(name, data[slice(*x["data_offsets"])].view(torch.bfloat16).view(x["shape"])) for name, x in header.items()]


class SharedWeights:
    """The model's weights in one safetensors file that always holds what the last ``write`` put there."""

    def __init__(self, model, path, pin=True):
        mine, header, at = list(checkpoint_weights(model)), {}, 0
        for name, x in mine:
            if x.dtype != torch.bfloat16 or not x.is_contiguous():
                raise ValueError(f"{name}: need contiguous BF16 weights, got {x.dtype}")
            header[name] = {"dtype": "BF16", "shape": list(x.shape), "data_offsets": [at, at + 2 * x.numel()]}
            at += 2 * x.numel()
        text = json.dumps(header).encode()
        text += b" " * (-len(text) % 8)  # the tensors start at a multiple of 8
        with open(path, "wb") as f:
            f.write(len(text).to_bytes(8, "little") + text)
            f.truncate(8 + len(text) + at)
        self.path = path
        self.pairs = [(there, x) for (_, there), (_, x) in zip(open_weights(path, pin), mine, strict=True)]

    @torch.no_grad()
    def write(self):
        for there, x in self.pairs:
            there.copy_(x, non_blocking=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def close(self):
        unpin(self.pairs[0][0])
        self.pairs = []

    def differs_from(self, folder, device):
        """Names whose weights are not bit for bit those of the checkpoint in ``folder``, or that only one of the two has."""
        from safetensors import safe_open
        mine = {name: x for name, x in open_weights(self.path, pin=False)}
        wrong, seen = [], set()
        for file in sorted(f for f in os.listdir(folder) if f.endswith(".safetensors")):
            with safe_open(os.path.join(folder, file), framework="pt") as f:
                for name in f.keys():
                    seen.add(name)
                    if name not in mine or not torch.equal(mine[name].to(device), f.get_tensor(name).to(device, torch.bfloat16)):
                        wrong.append(name)
        return wrong + sorted(mine.keys() - seen)


# ---------------------------------------------------------------- the trainer's side
class SamplerProcess:
    """Starts the sampler, hands it the weights and the prompts, and returns batches like ``moe_grpo.sample``.

    Create it before the trainer takes its share of the GPU, then ``connect`` the trainer's model.
    """

    def __init__(self, folder, slots, new_tokens, command=SERVER, patience=1800):
        self.folder, self.patience, self.weights = folder, patience, None
        self.home = tempfile.TemporaryDirectory(prefix=f"moe_grpo_{os.environ.get('SLURM_JOB_ID', '')}_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        self.line, theirs = Pipe()
        options = ["--model", folder, "--fd", str(theirs.fileno()), "--slots", str(slots), "--new-tokens", str(new_tokens)]
        self.process = subprocess.Popen(["bash", "-c", " ".join([command, *map(shlex.quote, options)])], cwd=HERE, pass_fds=(theirs.fileno(),))
        theirs.close()  # so that the end of the process ends the pipe
        print(f"sampler ready: {self.ask()}", flush=True)

    def ask(self, *request):
        """Send a request, if any, and wait for the answer."""
        try:
            if request:
                self.line.send(request)
            if not self.line.poll(self.patience):
                raise RuntimeError(f"the sampler gave no answer in {self.patience} s")
            answer = self.line.recv()
        except (EOFError, ConnectionError) as error:  # a process that died with a request unread resets the connection
            raise RuntimeError("the sampler process ended") from error
        if isinstance(answer, str):
            raise RuntimeError(f"the sampler failed: {answer}")
        return answer

    def connect(self, model, compare=True):
        """``compare``: the weights must still be the checkpoint's, which shows that every one has the right name and place."""
        if self.weights:
            self.weights.close()
        self.model, self.weights = model, SharedWeights(model, os.path.join(self.home.name, "weights.safetensors"))
        if compare:
            self.weights.write()
            wrong = self.weights.differs_from(self.folder, model.device)
            if wrong:
                raise RuntimeError(f"{len(wrong)} weights are not the checkpoint's, first {wrong[:3]}")

    def sample(self, prompts, steps, eos, seed):
        from moehotspot.sampling import _left_pad
        device, start = self.model.device, time.perf_counter()
        self.weights.write()
        if device.type == "cuda":
            torch.cuda.empty_cache()  # what the trainer does not hold now belongs to the sampler
        pushed = time.perf_counter()
        prompts = [torch.as_tensor(p).tolist() for p in prompts]
        made = self.ask(self.weights.path, prompts, steps, sorted(eos), seed)
        ids, mask = _left_pad(prompts, device)
        lengths = torch.tensor([len(t) for t in made["tokens"]])
        shape = len(prompts), int(lengths.max())
        tokens, logp, valid = torch.zeros(shape, dtype=torch.long), torch.zeros(shape), torch.arange(shape[1]) < lengths[:, None]
        tokens[valid], logp[valid] = (torch.tensor([x for row in made[name] for x in row]) for name in ("tokens", "logprobs"))
        ended = torch.tensor([t[-1] in eos for t in made["tokens"]])
        return {"ids": ids, "mask": mask, "tokens": tokens.to(device), "logp": logp.to(device), "valid": valid.to(device),
                "ended": ended.to(device), "routes": None, "times": {"push_s": pushed - start, **made["times"]}}

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.line.close()  # the sampler leaves when its pipe ends
        try:
            self.process.wait(60)
        except subprocess.TimeoutExpired:
            self.process.kill()
        if self.weights:
            self.weights.close()
        self.weights = None
        self.home.cleanup()


# ---------------------------------------------------------------- the sampler's side
def serve(line, engine):
    """Answers requests until the pipe ends. ``engine``: load(path) and generate(prompts, steps, eos, seed)."""
    line.send({"engine": engine.name})
    while True:
        try:
            path, prompts, steps, eos, seed = line.recv()
        except EOFError:
            return
        try:
            start = time.perf_counter()
            engine.load(path)
            loaded = time.perf_counter()
            tokens, logprobs = engine.generate(prompts, steps, eos, seed)
            made = time.perf_counter()
            engine.rest()
            times = {"load_s": loaded - start, "generate_s": made - loaded, "rest_s": time.perf_counter() - made}
            answer = {"tokens": tokens, "logprobs": logprobs, "times": times}
        except Exception as error:
            line.send(f"{type(error).__name__}: {error}")
            raise
        line.send(answer)


class Vllm:
    """vLLM 0.35 asleep between two batches, at the level that gives up the weights and the cache."""

    def __init__(self, folder, slots, new_tokens, prompt_tokens=512, cache_gib=12):
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # the engine in this process, so that it can take the weights as they are
        import vllm
        from vllm import LLM
        self.vllm, self.weights, self.path = vllm, None, None
        self.llm = LLM(model=folder, dtype="bfloat16", seed=0, max_model_len=prompt_tokens + new_tokens, max_num_seqs=slots,
                       gpu_memory_utilization=0.2, kv_cache_memory_bytes=cache_gib * 2 ** 30, enable_prefix_caching=False,
                       enable_sleep_mode=True, sleep_mode_offload_cudagraph=True)
        self.name = f"vllm {vllm.__version__}"
        self.rest()

    def rest(self):
        self.llm.sleep(level=2)

    def load(self, path):
        if path != self.path:
            self.path, self.weights = path, open_weights(path)
        self.llm.wake_up(tags=["weights"])
        self.llm.collective_rpc("reload_weights", kwargs={"weights_iterator": iter(self.weights)})
        self.llm.wake_up(tags=["kv_cache"])

    def generate(self, prompts, steps, eos, seed):
        params = [self.vllm.SamplingParams(temperature=1.0, seed=seed * 4096 + row, max_tokens=steps, logprobs=0, stop_token_ids=eos,
                                           ignore_eos=True, detokenize=False) for row in range(len(prompts))]
        out = [o.outputs[0] for o in self.llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)]
        tokens = [list(o.token_ids) for o in out]
        return tokens, [[o.logprobs[i][t].logprob for i, t in enumerate(ts)] for o, ts in zip(out, tokens)]


# ---------------------------------------------------------------- check
@torch.no_grad()
def check(args):
    """The gap between vLLM's log-probs and the trainer's, with the checkpoint's weights and with changed ones."""
    import moe_grpo as grpo
    from moehotspot.generation import eos_ids
    prompts = torch.load(args.prompts, weights_only=False)["prompt_ids"][:64]
    with SamplerProcess(args.model, slots=64, new_tokens=256) as sampler:
        _, model = grpo.load(args.model)
        sampler.connect(model)
        grpo.prepare(model, "stock")
        routes, eos, gaps = grpo.Routes(model), set(eos_ids(model)), {}

        def gap(batch):
            trainer = [logp[valid] for logp, valid, _ in (grpo.score(model, routes, batch, rows) for rows in grpo.slices(0, len(prompts), 8))]
            return float((torch.cat(trainer) - batch["logp"][batch["valid"]]).abs().mean())
        first = sampler.sample(prompts, 256, eos, seed=1)
        gaps["checkpoint"] = gap(first)
        before, change = [p.detach().clone() for p in model.parameters()], args.change
        while True:  # a change that moves the trainer too little would show nothing; vLLM has no part in this choice
            noise = torch.Generator(device=model.device).manual_seed(0)
            for p, old in zip(model.parameters(), before):
                p.copy_(old * (1 + change * torch.empty_like(p, dtype=torch.float32).normal_(generator=noise)))
            gaps["old samples, changed trainer"] = gap(first)
            print(f"weights changed by {change:.0%}: the old samples are {gaps['old samples, changed trainer']:.4f} away", flush=True)
            if gaps["old samples, changed trainer"] > 3 * args.limit or change >= 0.4:
                break
            change *= 2
        changed = sampler.sample(prompts, 256, eos, seed=2)
        gaps["changed"] = gap(changed)
        for p, old in zip(model.parameters(), before):
            p.copy_(old)
        again = sampler.sample(prompts, 256, eos, seed=1)
        gaps["checkpoint again"] = gap(again)
        n = min(first["tokens"].shape[1], again["tokens"].shape[1])
        same = float((first["tokens"][:, :n] == again["tokens"][:, :n]).float().mean())
        times, ended = {k: round(v, 2) for k, v in again["times"].items()}, float(first["ended"].float().mean())
        print(f"mean |log-prob gap|: {gaps}; tokens as the first time {same:.1%}; answers that ended {ended:.1%}; seconds {times}", flush=True)
        good = ended > 0.5 and max(gaps["checkpoint"], gaps["checkpoint again"], gaps["changed"]) < args.limit < gaps["old samples, changed trainer"] / 3
        print(f"vLLM samples from the trainer's weights: {good}", flush=True)
    sys.exit(0 if good else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("serve")
    p.add_argument("--fd", type=int, required=True)
    p.add_argument("--slots", type=int, required=True)
    p.add_argument("--new-tokens", type=int, required=True)
    p.add_argument("--model", required=True)
    p = sub.add_parser("check")
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--change", type=float, default=0.05, help="relative size of the random change of every weight, doubled until it is large enough")
    p.add_argument("--limit", type=float, default=0.06, help="largest mean gap that counts as the same model")
    args = ap.parse_args()
    if args.command == "check":
        check(args)
    else:
        serve(Connection(args.fd), Vllm(args.model, args.slots, args.new_tokens))


if __name__ == "__main__":
    main()
