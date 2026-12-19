"""moehotspot.sample and moehotspot.score: equal log-probs, plain decoding, temperature, ends, gradients.

The GRPO tests (test_grpo.py) run the same sampler against a loop with plain masks and against its CUDA graph.
"""
import moehotspot
import pytest
import torch
from helpers import mixtral_config, olmoe_config, qwen_config
from moehotspot.sampling import token_logprobs
from transformers import AutoModelForCausalLM

MODELS = pytest.mark.parametrize("config", [olmoe_config, mixtral_config, qwen_config], ids=["olmoe", "mixtral", "qwen"])
EOS = [5, 7, 11, 13, 17, 19, 23, 29]


def tiny(device, config=olmoe_config, dtype=torch.bfloat16):
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config()).to(device, dtype).eval()


def prompts():
    return [torch.randint(30, 90, (n,), generator=torch.Generator().manual_seed(n)).tolist() for n in (9, 3, 14, 6)]


def drawn(model, steps=8, seed=0, **how):
    return moehotspot.sample(model, prompts(), steps, generator=torch.Generator(device=model.device).manual_seed(seed), **how)


@MODELS
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_one_pass_gives_the_samplers_log_probs(config, temperature, device):
    model = moehotspot.patch_invariant(tiny(device, config))
    batch = drawn(model, eos_token_id=EOS, temperature=temperature)
    for rows in (slice(None), [2], [3, 1], slice(1, 4)):  # other company, other padding
        again, valid = moehotspot.score(model, batch, rows), batch["valid"][rows]
        assert torch.equal(again[valid], batch["logprobs"][rows][valid]) and again.shape == valid.shape


def test_temperature_zero_is_greedy_and_alone_gives_the_same(device):
    model = moehotspot.patch_invariant(tiny(device))
    together = moehotspot.sample(model, prompts(), 5, temperature=0)
    for row, p in enumerate(prompts()):
        ids = list(p)
        for t in range(5):
            with torch.no_grad():
                logits = model(torch.tensor([ids], device=device)).logits[0, -1:]
            token = logits.argmax(-1)
            assert token == together["tokens"][row, t] and token_logprobs(logits, token)[0] == together["logprobs"][row, t]
            ids.append(int(token))


def test_valid_ends_at_the_first_end_id(device):
    batch = drawn(tiny(device), steps=20, eos_token_id=EOS)
    for tokens, valid, ended in zip(batch["tokens"].tolist(), batch["valid"].tolist(), batch["ended"].tolist()):
        n = sum(valid)
        assert valid == [True] * n + [False] * (len(valid) - n)
        assert (tokens[n - 1] in EOS) == ended and not any(t in EOS for t in tokens[:n - 1]) and (ended or n == 20)
    assert bool(batch["valid"].any(0).all()) and bool(batch["ended"].any())
    assert bool(drawn(tiny(device), steps=6)["valid"].all())  # without end ids every token counts


def test_the_generator_decides_the_samples(device):
    model = tiny(device)
    a, b, c = drawn(model, seed=1), drawn(model, seed=1), drawn(model, seed=2)
    assert torch.equal(a["tokens"], b["tokens"]) and torch.equal(a["logprobs"], b["logprobs"]) and not torch.equal(a["tokens"], c["tokens"])


@pytest.mark.parametrize("temperature", [1.0, 0.5])
def test_samples_follow_the_distribution_at_this_temperature(temperature, device):
    model = tiny(device)
    prompt = prompts()[0]
    with torch.no_grad():
        want = (model(torch.tensor([prompt], device=device)).logits[0, -1].float() / temperature).softmax(-1)
    n = 4000
    batch = moehotspot.sample(model, [prompt] * n, 1, temperature=temperature, generator=torch.Generator(device=device).manual_seed(0))
    got = torch.bincount(batch["tokens"][:, 0], minlength=len(want)) / n
    assert float((got - want).abs().max()) < 5 * float((want.max() / n) ** 0.5)
    torch.testing.assert_close(batch["logprobs"][:, 0].exp(), want[batch["tokens"][:, 0]], atol=1e-3, rtol=2e-2)


def test_score_has_gradients(device):
    model = moehotspot.patch_invariant(tiny(device).requires_grad_(True))
    batch = drawn(model, eos_token_id=EOS)
    (moehotspot.score(model, batch) * batch["valid"]).sum().backward()
    assert all(p.grad is not None and bool(p.grad.isfinite().all()) for p in model.parameters())


@pytest.mark.parametrize("wrong", [dict(prompts=[]), dict(prompts=[[1], []]), dict(steps=0), dict(temperature=-1)])
def test_wrong_input_is_refused(wrong, device):
    with pytest.raises(ValueError):
        moehotspot.sample(tiny(device), wrong.get("prompts", [[1, 2]]), wrong.get("steps", 2), temperature=wrong.get("temperature", 1.0))
