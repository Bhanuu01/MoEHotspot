"""The trainer with its sampler in another process: the weights it hands over, and that the training does not change."""
import json
import shlex
import sys
import tempfile
from pathlib import Path

import moe_grpo as grpo
import moe_vllm_sampler as remote
import pytest
import torch
from helpers import olmoe_config, qwen_config
from test_grpo import EOS, Toy, lines, options, tiny
from transformers import AutoModelForCausalLM

STAND_IN = f"exec {shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).with_name('stand_in_sampler.py')))}"


@pytest.mark.parametrize("config", [olmoe_config, qwen_config], ids=["olmoe", "qwen"])
def test_the_shared_file_is_the_checkpoint(config, device, tmp_path):
    """Names and bits as Transformers itself saves them; a later change of one weight arrives with the next write only."""
    from safetensors.torch import load_file
    model = tiny(device, config)
    model.save_pretrained(tmp_path / "model")
    shared = remote.SharedWeights(model, str(tmp_path / "shared"))
    assert shared.differs_from(tmp_path / "model", device)  # nothing is in it yet
    shared.write()
    assert shared.differs_from(tmp_path / "model", device) == []
    with torch.no_grad():
        model.model.layers[1].mlp.experts.gate_up_proj[2, -1, 3] += 1  # the last row is the up projection's
    assert shared.differs_from(tmp_path / "model", device) == []
    shared.write()
    changed, = shared.differs_from(tmp_path / "model", device)
    assert changed.endswith("experts.2.up_proj.weight")
    assert torch.equal(load_file(tmp_path / "shared")[changed], model.model.layers[1].mlp.experts.gate_up_proj[2].chunk(2)[1].detach().cpu())
    shared.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pins memory for the GPU")
def test_a_failed_pin_leaves_no_error_and_a_closed_file_can_be_pinned_again():
    file = tempfile.NamedTemporaryFile(dir="/dev/shm")
    file.write(bytes(range(256)) * 64)
    file.flush()
    for _ in range(3):  # a new mapping often gets the address of the last one
        data = remote.map_file(file.name, pin=True)
        assert data.is_pinned() and int(data.cuda().long().sum()) == 64 * 255 * 128
        assert int(torch.cuda.cudart().cudaHostRegister(data.data_ptr(), data.numel(), 0)) == 712  # it is pinned already
        assert remote.last_cuda_error() == 712 and remote.last_cuda_error() == 0
        remote.unpin(data[100:])
        assert not data.is_pinned()
        del data


@pytest.mark.parametrize("arm", ["stock", "corrected"])
def test_training_is_the_same_with_the_sampler_in_another_process(arm, device, tmp_path):
    """Three updates: from the second step on the samples depend on the weights that were handed over."""
    tiny(device).save_pretrained(tmp_path / "model")

    def load():  # as the trainer does; ``tiny`` itself has rotary frequencies in BF16, which no file holds
        return AutoModelForCausalLM.from_pretrained(tmp_path / "model", dtype=torch.bfloat16).to(device).eval()
    one = grpo.train(load(), Toy(), Toy(), options(tmp_path / "one", arm, micro_batch=3), EOS)
    with remote.SamplerProcess(str(tmp_path / "model"), slots=6, new_tokens=8, command=STAND_IN) as sampler:
        model = load()
        sampler.connect(model)
        two = grpo.train(model, Toy(), Toy(), options(tmp_path / "two", arm, micro_batch=3, sampler="vllm"), EOS, sampler)
    assert sampler.process.returncode == 0
    start = list(load().parameters())
    assert all(torch.equal(a, b) for a, b in zip(one.parameters(), two.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(one.parameters(), start))
    for mine, theirs in zip(lines(tmp_path / "one"), lines(tmp_path / "two"), strict=True):
        assert theirs["flips"] is None and theirs["push_s"] > 0 and theirs["generate_s"] > 0
        assert all(mine[k] == theirs[k] for k in mine if not k.endswith("_s") and k not in ("flips", "peak_gib"))


def test_failures_of_the_sampler_reach_the_trainer(device, tmp_path):
    tiny(device).save_pretrained(tmp_path / "model")
    start = dict(slots=2, new_tokens=8, command=STAND_IN)
    with remote.SamplerProcess(str(tmp_path / "model"), **start) as sampler:
        other = tiny(device)
        with torch.no_grad():
            other.lm_head.weight[0, 0] += 1
        with pytest.raises(RuntimeError, match="1 weights are not the checkpoint's, first .*lm_head"):
            sampler.connect(other)
        sampler.connect(other, compare=False)
        with pytest.raises(RuntimeError, match="the sampler failed: ValueError: unlucky"):
            sampler.sample([[40, 41], [42]], 13, EOS, seed=0)
        with pytest.raises(RuntimeError, match="the sampler process ended"):
            sampler.sample([[40, 41], [42]], 4, EOS, seed=0)
    with pytest.raises(RuntimeError, match="the sampler process ended"):
        remote.SamplerProcess("nothing here", slots=2, new_tokens=8, command="exit 3 #")


@pytest.mark.parametrize("wrong", ["--arm invariant", "--arm replay", "--arm stock --objective clipped"])
def test_arms_that_vllm_cannot_sample_for_are_refused(wrong, capsys):
    with pytest.raises(SystemExit):
        grpo.arguments("--model m --train a --test b --out o --sampler vllm".split() + wrong.split())
    assert "vLLM can sample for the arms stock and corrected" in capsys.readouterr().err


def test_the_instruction_is_part_of_the_prompt_and_of_the_settings():
    class Tokenizer:
        def apply_chat_template(self, chat, **how):
            return json.dumps(chat)

        def __call__(self, text, add_special_tokens):
            return type("Encoded", (), {"input_ids": list(map(ord, text))})
    text = lambda task: "".join(map(chr, task.prompt(0).tolist()))
    problems = [("How many?", "3")]
    assert json.loads(text(grpo.Gsm8k(Tokenizer(), problems)))[0]["content"] == "How many?" + grpo.INSTRUCTION
    assert json.loads(text(grpo.Gsm8k(Tokenizer(), problems, "\nBriefly.")))[0]["content"] == "How many?\nBriefly."
    given = "--model m --train a --test b --out o --arm stock".split()
    assert grpo.arguments(given).instruction == grpo.INSTRUCTION and grpo.arguments([*given, "--instruction", "\nBriefly."]).instruction == "\nBriefly."
