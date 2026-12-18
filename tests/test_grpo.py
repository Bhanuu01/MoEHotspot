"""The training experiment: task, sampler against trainer, each arm's gradient, optimiser, resuming."""
import argparse
import json

import moe_grpo as grpo
import pytest
import torch
from helpers import mixtral_config, olmoe_config, qwen_config
from transformers import AutoModelForCausalLM

EOS = {5}
MODELS = pytest.mark.parametrize("config", [olmoe_config, mixtral_config, qwen_config], ids=["olmoe", "mixtral", "qwen"])


def tiny(device, config=olmoe_config, dtype=torch.bfloat16, **changes):
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config(**changes)).to(device, dtype).eval()


class Toy:
    """Prompts of different lengths; the reward is the share of sampled tokens below 40."""

    def __len__(self):
        return 5

    def prompt(self, i):
        return torch.randint(6, 90, (4 + 3 * i,), generator=torch.Generator().manual_seed(i))

    def reward(self, i, tokens, ended):
        return sum(t < 40 for t in tokens) / len(tokens)


def options(out, arm, **changes):
    values = dict(model="tiny", train="", test="", arm=arm, out=str(out), seed=0, steps=3, questions=2, group=3, new_tokens=8,
                  micro_batch=4, lr=1e-3, cap=2.0, eval_every=0, eval_questions=5, eval_batch=3, checkpoint_every=0, stop_after=0)
    return argparse.Namespace(**{**values, **changes})


def sampled(model, routes, steps=8, seed=3, **how):
    noise = torch.Generator(device=model.device).manual_seed(seed)
    return grpo.sample(model, routes, [Toy().prompt(i) for i in (0, 3, 1, 4)], steps, EOS, noise, **how)


# ---------------------------------------------------------------- task
@pytest.mark.parametrize("text, number", [
    ("so 3 + 4 = 7\n#### 7", "7"), ("#### 1,234", "1234"), ("#### $12.50", "12.5"), ("#### -3", "-3"), ("#### 18.0", "18"),
    ("first #### 5 then\n#### 6", "6"), ("#### 7 of the 9 apples", "7"), ("The answer is 42.", "42"), ("it costs 3.", "3"),
    ("no digits", None), ("", None)])
def test_final_number(text, number):
    assert grpo.final_number(text) == number


def test_reward_needs_the_right_number_and_an_end():
    class Tokenizer:
        def decode(self, tokens, skip_special_tokens):
            return "".join(map(chr, tokens))
    task = grpo.Gsm8k(Tokenizer(), [("q", "12")])
    assert [task.reward(0, list(map(ord, t)), ended) for t, ended in
            (("#### 12", True), ("#### 12", False), ("#### 13", True), ("#### 112", True))] == [1, 0, 0, 0]


def test_questions_are_a_seeded_order_without_repeats_in_a_pass():
    steps = [grpo.questions(10, s, 4, seed=1) for s in range(5)]
    flat = sum(steps, [])
    assert len(flat) == 20 and sorted(flat[:10]) == sorted(flat[10:]) == list(range(10)) and flat[:10] != flat[10:]
    assert steps == [grpo.questions(10, s, 4, seed=1) for s in range(5)] != [grpo.questions(10, s, 4, seed=2) for s in range(5)]


def test_advantages_by_hand():
    got = grpo.advantages(torch.tensor([1., 0, 0, 0, 1, 1, 1, 1]), 4)
    assert torch.allclose(got, torch.tensor([3 ** 0.5, -1 / 3 ** 0.5, -1 / 3 ** 0.5, -1 / 3 ** 0.5, 0, 0, 0, 0]), atol=1e-4)


# ---------------------------------------------------------------- sampler against trainer
@MODELS
def test_invariant_trainer_has_the_samplers_bits(config, device):
    """Left padding, different lengths, an early EOS, and micro-batches cut to other widths."""
    model = grpo.prepare(tiny(device, config), "invariant")
    routes = grpo.Routes(model)
    batch = sampled(model, routes)
    batch["valid"][0, 3:] = batch["valid"][2, 5:] = False  # as after an EOS
    for rows in (slice(0, 4), slice(0, 1), slice(2, 4), slice(1, 3)):
        logp, valid, flips = grpo.score(model, routes, batch, rows)
        assert torch.equal(logp[valid], batch["logp"][rows, :logp.shape[1]][valid]) and flips == 0


@pytest.mark.parametrize("arm", ["stock", "invariant"])
@MODELS
def test_sampler_equals_plain_decoding(config, arm, device):
    """Against a loop that gives the model a new mask at every step, on a static cache of the same size."""
    from transformers import StaticCache
    model = grpo.prepare(tiny(device, config), arm)
    routes, steps = grpo.Routes(model), 8
    batch = sampled(model, routes, steps)
    ids, mask, width = batch["ids"], batch["mask"], batch["ids"].shape[1]
    cache = StaticCache(config=model.config, max_cache_len=width + steps)
    for t in range(batch["tokens"].shape[1]):
        with torch.no_grad(), routes.record() as chosen:
            logits = model(input_ids=ids[:, -1 if t else 0:], attention_mask=mask, past_key_values=cache, use_cache=True,
                           position_ids=(mask.cumsum(1) - 1).clamp_min(0)[:, -1 if t else 0:]).logits[:, -1]
        live, token = batch["valid"][:, t], batch["tokens"][:, t]
        assert torch.equal(grpo.token_logps(logits, token)[live], batch["logp"][:, t][live])
        place = slice(0, width) if t == 0 else slice(width + t - 1, width + t)
        for mine, theirs in zip(batch["routes"], chosen):
            assert torch.equal(mine[:, place].flatten(0, 1), theirs[0])
        ids, mask = torch.cat([ids, token[:, None]], 1), torch.cat([mask, mask.new_ones(len(mask), 1)], 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
@pytest.mark.parametrize("arm", ["stock", "invariant"])
@pytest.mark.parametrize("greedy", [False, True])
@MODELS
def test_sampler_is_the_same_from_a_cuda_graph(config, arm, greedy):
    model = grpo.prepare(tiny("cuda", config), arm)
    routes, prompts = grpo.Routes(model), [Toy().prompt(i) for i in (0, 3, 1, 4)]
    noise = lambda: None if greedy else torch.Generator(device="cuda").manual_seed(3)
    for _ in range(2):  # a second call must not see the first one's graph or cache
        plain, graph = (grpo.sample(model, routes, prompts, 40, EOS, noise(), use_graph=g) for g in (False, True))
        assert plain["tokens"].shape[1] > 8
        for name in ("tokens", "logp", "valid", "ended"):
            assert torch.equal(plain[name], graph[name]), name
        assert all(torch.equal(a, b) for a, b in zip(plain["routes"], graph["routes"]))


def test_sampler_stops_at_eos_and_greedy_is_greedy(device):
    model = grpo.prepare(tiny(device), "stock")
    with torch.no_grad():
        model.lm_head.weight[5] = model.lm_head.weight.mean(0)
    batch = grpo.sample(model, grpo.Routes(model), [Toy().prompt(1), Toy().prompt(2)], 6, set(range(97)))
    assert batch["tokens"].shape == (2, 1) and batch["ended"].all() and batch["valid"].all()
    prompt = Toy().prompt(2)
    greedy = grpo.sample(model, grpo.Routes(model), [prompt], 4, {96})["tokens"][0]
    ids = prompt.to(device)
    for token in greedy:
        with torch.no_grad():
            assert model(ids[None]).logits[0, -1].argmax() == token
        ids = torch.cat([ids, token[None]])


def test_samples_follow_the_models_distribution(device):
    model = grpo.prepare(tiny(device, dtype=torch.float32), "stock")
    with torch.no_grad():
        model.lm_head.weight.mul_(8)
    prompt, n = Toy().prompt(0), 4000
    tokens = grpo.sample(model, grpo.Routes(model), [prompt] * n, 1, {96}, torch.Generator(device=device).manual_seed(0))["tokens"][:, 0]
    with torch.no_grad():
        p = model(prompt[None].to(device)).logits[0, -1].float().softmax(-1)
    seen = torch.bincount(tokens, minlength=97) / n
    assert p.max() > 0.03 and (seen - p).abs().max() < 5 * float((p * (1 - p) / n).sqrt().max())


@MODELS
def test_replay_uses_the_given_experts(config, device):
    model = grpo.prepare(tiny(device, config), "replay")
    routes = grpo.Routes(model)
    batch = sampled(model, routes)
    own, _, none = grpo.score(model, routes, batch, slice(0, 4))
    same, _, _ = grpo.score(model, routes, batch, slice(0, 4), replay=True)
    assert none < 0.1 and torch.allclose(own, same, atol=0.3)
    count = model.config.num_experts if hasattr(model.config, "num_experts") else model.config.num_local_experts
    batch["routes"] = [(layer + 1) % count for layer in batch["routes"]]
    planted = []
    handles = [m.register_forward_pre_hook(lambda m, a: planted.append(a[1])) for n, m in model.named_modules() if n.endswith("experts")]
    other, _, flips = grpo.score(model, routes, batch, slice(0, 4), replay=True)
    assert flips > 0.9 and not torch.allclose(own, other, atol=1e-3)
    assert all(torch.equal(a.view(4, -1, a.shape[-1]), b[:, :a.shape[0] // 4]) for a, b in zip(planted, batch["routes"]))
    for h in handles:
        h.remove()


# ---------------------------------------------------------------- gradients
def test_weights_of_the_corrected_arm():
    logp = torch.tensor([[0., 0., 0.]], requires_grad=True)
    sampler, advantage = torch.tensor([[0.5, -0.5, -3.0]]), torch.tensor([2.0])
    valid = torch.tensor([[True, True, True]])
    grad = lambda arm: torch.autograd.grad(grpo.loss_of(arm, logp, sampler, advantage, valid, 4, cap=2.0), logp)[0]
    assert torch.allclose(grad("corrected"), -2 / 4 * torch.tensor([[2.718281 ** -0.5, 2.718281 ** 0.5, 2.0]]))
    for arm in ("stock", "invariant", "replay"):
        assert torch.allclose(grad(arm), torch.full((1, 3), -0.5))


def test_gradient_is_the_policy_gradient_whatever_the_micro_batch(device):
    """Against a plain FP32 computation, one sequence at a time without padding."""
    model = grpo.prepare(tiny(device, dtype=torch.float32), "stock")
    routes = grpo.Routes(model)
    batch = sampled(model, routes, use_graph=False)  # stock's FP32 experts copy from the CPU, which a graph cannot record
    advantage = torch.tensor([1.0, -0.5, 0.25, -1.5], device=device)
    total = int(batch["valid"].sum())
    expected = 0
    for row in range(4):
        prompt, tokens = batch["ids"][row][batch["mask"][row] == 1], batch["tokens"][row][batch["valid"][row]]
        logits = model(torch.cat([prompt, tokens])[None]).logits[0, len(prompt) - 1:-1]
        expected = expected + advantage[row] * torch.nn.functional.cross_entropy(logits, tokens, reduction="sum") / total
    parameters = [p for p in model.parameters()]
    reference = torch.autograd.grad(expected, parameters)
    for size in (1, 2, 4):
        optimiser = grpo.MasterAdamW(model, 1e-3)
        for first in range(0, 4, size):
            rows = slice(first, first + size)
            logp, valid, _ = grpo.score(model, routes, batch, rows)
            grpo.loss_of("stock", logp, batch["logp"][rows, :logp.shape[1]], advantage[rows], valid, total, 2.0).backward()
        assert all(p.grad is None for p in parameters)
        for got, want in zip(optimiser.grad, reference):
            assert torch.allclose(got, want, atol=1e-5, rtol=1e-3)
        for handle in optimiser.handles:
            handle.remove()


# ---------------------------------------------------------------- optimiser
def test_master_adamw_is_adamw_with_clipping(device):
    make = lambda: torch.nn.Linear(7, 5, bias=False).to(device)
    torch.manual_seed(1)
    ours, theirs = make(), make()
    theirs.load_state_dict(ours.state_dict())
    optimiser = grpo.MasterAdamW(ours, 1e-2, weight_decay=0.1, max_norm=0.5)
    reference = torch.optim.AdamW(theirs.parameters(), lr=1e-2, weight_decay=0.1)
    for step in range(6):
        x = torch.randn(9, 7, generator=torch.Generator().manual_seed(step)).to(device) * (10 if step % 2 else 0.01)
        for part in x.split(4):
            ours(part).square().sum().backward()
        theirs(x).square().sum().backward()
        norms = optimiser.step(), float(torch.nn.utils.clip_grad_norm_(theirs.parameters(), 0.5))
        reference.step()
        reference.zero_grad()
        assert norms[0] == pytest.approx(norms[1], rel=1e-4) and torch.allclose(ours.weight, theirs.weight, atol=1e-6)


def test_steps_below_one_bf16_step_add_up(device):
    layer = torch.nn.Linear(1, 1, bias=False).to(device, torch.bfloat16)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    optimiser = grpo.MasterAdamW(layer, 1e-4)
    for step in range(100):
        layer(torch.ones(1, 1, device=device, dtype=torch.bfloat16)).sum().backward()
        optimiser.step()
        if step == 5:
            assert layer.weight.item() == 1.0  # one step is far below BF16's 2^-8 here
    assert abs(optimiser.master[0].item() - 0.99) < 1e-4 and abs(layer.weight.item() - 0.99) < 2 ** -8


def test_a_gradient_that_is_not_finite_stops_the_run(device):
    layer = torch.nn.Linear(2, 1, bias=False).to(device)
    optimiser = grpo.MasterAdamW(layer, 1e-3)
    (layer(torch.ones(1, 2, device=device)) * float("inf")).sum().backward()
    with pytest.raises(FloatingPointError):
        optimiser.step()


# ---------------------------------------------------------------- whole runs
def lines(out):
    return [json.loads(line) for line in open(out / "log.jsonl")]


@pytest.mark.parametrize("arm", grpo.ARMS)
def test_every_arm_runs_and_records(arm, device, tmp_path):
    args = options(tmp_path, arm, steps=2, eval_every=2)
    grpo.train(tiny(device), Toy(), Toy(), args, EOS)
    log = lines(tmp_path)
    assert [("accuracy" in line, line["step"]) for line in log] == [(True, 0), (False, 0), (False, 1), (True, 2)]
    for line in log[1:3]:
        raw = torch.load(tmp_path / "steps" / f"{line['step']:05d}.pt", weights_only=True)
        gap = (raw["trainer_logp"] - raw["sampler_logp"])[raw["valid"]].abs()
        assert float(gap.max()) == pytest.approx(line["gap_max"]) and line["grad_norm"] > 0
        assert arm != "invariant" or (line["gap_max"] == line["flips"] == 0 and line["equal"] == 1)


def test_the_arms_see_the_same_questions_and_first_samples(device, tmp_path):
    raw = {}
    for arm in ("stock", "corrected", "replay"):
        grpo.train(tiny(device), Toy(), Toy(), options(tmp_path / arm, arm, steps=1), EOS)
        raw[arm] = torch.load(tmp_path / arm / "steps" / "00000.pt", weights_only=True)
    assert raw["stock"]["questions"] == raw["corrected"]["questions"] == raw["replay"]["questions"]
    assert torch.equal(raw["stock"]["tokens"], raw["corrected"]["tokens"]) and torch.equal(raw["stock"]["tokens"], raw["replay"]["tokens"])


def test_the_gate_stops_an_invariant_arm_that_is_not(device, tmp_path, monkeypatch):
    from moehotspot import invariant
    exact = invariant.linear
    monkeypatch.setattr(invariant, "linear", lambda x, w: exact(x, w) * (1 + x.shape[-2] / 64))
    with pytest.raises(SystemExit) as stop:
        grpo.train(tiny(device), Toy(), Toy(), options(tmp_path, "invariant"), EOS)
    assert stop.value.code == 4


def test_an_interrupted_run_continues_bit_for_bit(device, tmp_path):
    whole = grpo.train(tiny(device), Toy(), Toy(), options(tmp_path / "a", "stock", steps=4), EOS)
    # stopped one step after its checkpoint: that step must run again and leave one line
    grpo.train(tiny(device), Toy(), Toy(), options(tmp_path / "b", "stock", steps=4, checkpoint_every=2, stop_after=3), EOS)
    resumed = grpo.train(tiny(device), Toy(), Toy(), options(tmp_path / "b", "stock", steps=4, checkpoint_every=2), EOS)
    assert all(torch.equal(a, b) for a, b in zip(whole.parameters(), resumed.parameters()))
    keep = lambda out: [{k: v for k, v in line.items() if not k.endswith("_s") and k != "peak_gib"} for line in lines(out)]
    assert keep(tmp_path / "a") == keep(tmp_path / "b") and not (tmp_path / "b" / "latest.pt").exists()
    # stopped before any checkpoint: everything runs again, nothing is logged twice; a complete run is left alone
    grpo.train(tiny(device), Toy(), Toy(), options(tmp_path / "c", "stock", steps=4, stop_after=1), EOS)
    for _ in range(2):
        grpo.train(tiny(device), Toy(), Toy(), options(tmp_path / "c", "stock", steps=4), EOS)
        assert keep(tmp_path / "a") == keep(tmp_path / "c")
    with pytest.raises(AssertionError, match="other settings"):
        grpo.train(tiny(device), Toy(), Toy(), options(tmp_path / "b", "stock", lr=2e-3), EOS)


def test_training_raises_the_reward(device, tmp_path):
    args = options(tmp_path, "stock", steps=40, questions=5, group=8, micro_batch=40, lr=3e-3)
    grpo.train(tiny(device), Toy(), Toy(), args, {96})
    reward = [line["reward"] for line in lines(tmp_path)]
    assert sum(reward[:5]) / 5 < 0.5 and sum(reward[-5:]) / 5 > 0.7, reward
