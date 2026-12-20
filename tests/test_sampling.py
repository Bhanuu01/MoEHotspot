"""moehotspot.sample and moehotspot.score: equal log-probs, plain decoding, temperature, ends, gradients.

The GRPO tests (test_grpo.py) run the same sampler against a loop with plain masks and against its CUDA graph.
"""
import moehotspot
import pytest
import torch
from helpers import mixtral_config, olmoe_config, qwen_config
from moehotspot import sampling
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


# ---------------------------------------------------------------- slots: a finished sequence makes place for the next prompt
def many(n):
    return [torch.randint(30, 90, (3 + 5 * i % 13,), generator=torch.Generator().manual_seed(i)).tolist() for i in range(n)]


def small_steps(monkeypatch, check_every=3, slack=3):
    """The cache is full every few steps, so it moves often."""
    monkeypatch.setattr(sampling, "CHECK_EVERY", check_every)
    monkeypatch.setattr(sampling, "SLACK", slack)


@MODELS
@pytest.mark.parametrize("slots", [1, 3])
def test_one_pass_gives_the_log_probs_of_sequences_that_join_and_leave(config, slots, device, monkeypatch):
    small_steps(monkeypatch)
    model = moehotspot.patch_invariant(tiny(device, config))
    batch = moehotspot.sample(model, many(7), 11, EOS, generator=torch.Generator(device=device).manual_seed(1), slots=slots)
    lengths = batch["valid"].sum(1).tolist()
    assert min(lengths) < max(lengths) == batch["tokens"].shape[1]  # some ended early, so places were reused
    for rows in (slice(None), [6, 0, 3]):
        again, valid = moehotspot.score(model, batch, rows), batch["valid"][rows]
        assert torch.equal(again[valid], batch["logprobs"][rows][valid])


@pytest.mark.parametrize("slots, check_every, slack", [(2, 3, 3), (5, 2, 7), (12, 1, 1), (40, 4, 4)])
def test_greedy_with_slots_is_greedy_without(slots, check_every, slack, device, monkeypatch):
    small_steps(monkeypatch, check_every, slack)
    model = moehotspot.patch_invariant(tiny(device))
    plain = moehotspot.sample(model, many(14), 9, EOS, temperature=0)
    places = moehotspot.sample(model, many(14), 9, EOS, temperature=0, slots=slots)
    assert torch.equal(plain["valid"], places["valid"]) and torch.equal(plain["ended"], places["ended"])
    assert torch.equal(plain["prompt_ids"], places["prompt_ids"]) and torch.equal(plain["prompt_mask"], places["prompt_mask"])
    for name in ("tokens", "logprobs"):
        assert torch.equal(plain[name][plain["valid"]], places[name][plain["valid"]])
        assert not bool(places[name][~plain["valid"]].any())


def test_the_batch_shrinks_when_nobody_waits(device, monkeypatch):
    """One sequence goes on long after the others, and its numbers stay those of one pass."""
    small_steps(monkeypatch, check_every=2, slack=2)
    sizes, shrink = [], sampling._Slots.shrink
    monkeypatch.setattr(sampling._Slots, "shrink", lambda self, keep: (sizes.append(len(keep)), shrink(self, keep))[1])
    model = moehotspot.patch_invariant(tiny(device))
    batch = moehotspot.sample(model, many(12), 60, EOS, generator=torch.Generator(device=device).manual_seed(0), slots=10)
    assert sizes and sizes[0] <= 5
    assert torch.equal(moehotspot.score(model, batch)[batch["valid"]], batch["logprobs"][batch["valid"]])


def test_slots_with_one_token_without_ends_and_with_stock(device):
    model = tiny(device)
    one = moehotspot.sample(model, many(5), 1, EOS, temperature=0, slots=2)
    assert one["tokens"].shape == (5, 1) and bool(one["valid"].all())
    batch = moehotspot.sample(model, many(5), 6, generator=torch.Generator(device=device).manual_seed(0), slots=2)
    assert batch["tokens"].shape == (5, 6) and bool(batch["valid"].all()) and not bool(batch["ended"].any())
    with pytest.raises(ValueError):
        moehotspot.sample(model, many(5), 6, slots=0)
