"""The breakdown of the one-pass vs decode mismatch must blame the component that causes it.

An error that depends on the row count is planted in one component of a small FP64 model (whose own
rounding is far below it). Only the sets of switched components that include it may remove it.
"""
import contextlib

import pytest
import torch
from helpers import mixtral_config, olmoe_config, qwen_config
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import moe_mismatch_components as mismatch

P, S = 9, 6
PLANTS = {"attn": None, "qkv": "self_attn.q_proj", "o": "self_attn.o_proj", "head": "lm_head",
          "router": "mlp.gate", "experts": "mlp.experts", "norm": "post_attention_layernorm"}


@pytest.fixture(params=[mixtral_config, qwen_config, olmoe_config], ids=["mixtral", "qwen", "olmoe"])
def model(request, device):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(request.param(), dtype=torch.float64).to(device).eval()
    model.set_experts_implementation("eager")
    return model


@pytest.fixture
def sequence(device):
    ids = torch.randint(3, 90, (P + S,), generator=torch.Generator().manual_seed(1)).to(device)
    return ids[:P], ids[P:]


def plant(model, component, monkeypatch):
    """Corrupts the component's output whenever it is called on more rows than decoding would."""
    def off(out, rows):
        return out + 0.1 * out.flip(-1) if rows > P else out
    if component == "attn":
        stock = ALL_ATTENTION_FUNCTIONS["sdpa"]
        monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa",
                            lambda m, q, *a, **k: (off(stock(m, q, *a, **k)[0], q.shape[2]), None))
        return
    for name, module in model.named_modules():
        if name.endswith(PLANTS[component]):
            def forward(x, *args, stock=module.forward):
                out, rows = stock(x, *args), x.reshape(-1, x.shape[-1]).shape[0]
                if isinstance(out, tuple):  # the router: perturb its probabilities too
                    return tuple(off(o, rows) if o.is_floating_point() else o for o in out)
                return off(out, rows)
            module.forward = forward


def distances(model, sequence):
    ctl = mismatch.Controller(model)
    try:
        reference = mismatch.decode(ctl, *sequence)
        return {name: float((mismatch.one_pass(ctl, *sequence, on).logits - reference.logits).abs().max())
                for name, on in mismatch.configurations().items()}
    finally:
        ctl.close()


@pytest.mark.parametrize("component", mismatch.COMPONENTS)
def test_planted_error_is_attributed_to_its_component(model, sequence, component, monkeypatch):
    plant(model, component, monkeypatch)
    found = distances(model, sequence)
    for name, on in mismatch.configurations().items():
        if component in on:
            assert found[name] < 1e-5, (name, found[name])
        else:
            assert found[name] > 1e-4, (name, found[name])


def test_without_a_planted_error_nothing_is_blamed(model, sequence):
    assert max(distances(model, sequence).values()) < 1e-5


@pytest.mark.parametrize("config", [mixtral_config, qwen_config, olmoe_config])
def test_every_component_switched_is_decoding_bit_for_bit(config, sequence, device):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config()).to(device, torch.bfloat16).eval()
    ctl = mismatch.Controller(model)
    # On a GPU the default attention backend does not repeat itself (log section 127), so pin one.
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]) if device == "cuda" else contextlib.nullcontext():
        reference = mismatch.decode(ctl, *sequence)
        other = mismatch.one_pass(ctl, *sequence, mismatch.COMPONENTS)
    result = mismatch.compare(reference, other, sequence[1])
    ctl.close()
    assert result["logits_equal"] and result["router_equal"]
    assert not result["flips"].any() and not result["kl"].any() and result["top1"].all()
    assert result["flips"].shape == (model.config.num_hidden_layers, S - 1)
    layers = model.config.num_hidden_layers
    norms = sum(type(m).__name__.endswith("RMSNorm") for m in model.modules())
    assert norms == (2 if config is mixtral_config else 4) * layers + 1
    assert ctl.calls == {"attn": layers, "qkv": 3 * layers, "o": layers, "head": 1, "router": layers,
                         "experts": layers, "norm": norms}


def test_decode_reference_is_the_stock_kv_cache_loop(model, sequence):
    """Against an independent implementation: one cached forward per token without the controller."""
    prompt, tokens = sequence
    with torch.inference_mode():
        out = model(prompt[None], use_cache=True)
        expected = [out.logits[0, -1]]
        for token in tokens[:-1]:
            out = model(token.view(1, 1), past_key_values=out.past_key_values, use_cache=True)
            expected.append(out.logits[0, -1])
    ctl = mismatch.Controller(model)
    logits = mismatch.decode(ctl, prompt, tokens).logits
    ctl.close()
    assert torch.equal(logits, torch.stack(expected).float())


def test_attention_is_switched_even_if_something_else_assigned_it(model, sequence, monkeypatch):
    """moehotspot's KV caches assign their own attention function, which hides registered ones."""
    stock = ALL_ATTENTION_FUNCTIONS["sdpa"]
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", lambda *args, **kwargs: stock(*args, **kwargs))
    ctl = mismatch.Controller(model)
    mismatch.one_pass(ctl, *sequence, ("attn",))
    ctl.close()
    assert ctl.calls["attn"] == model.config.num_hidden_layers


def test_close_restores_the_model(model):
    stock = ALL_ATTENTION_FUNCTIONS["sdpa"]
    mismatch.Controller(model).close()
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is stock
    assert not any("forward" in m.__dict__ for m in model.modules())


def test_configurations_are_the_full_factorial_plus_single_projections():
    configs = mismatch.configurations()
    assert len(configs) == 32 + 6 and configs["none"] == () and len(set(configs.values())) == 38
    assert set(configs[mismatch.EVERYTHING]) == set(mismatch.COMPONENTS)


def test_replay_forces_the_given_experts_and_only_those(model, sequence):
    """Replaying a forward's own routes changes nothing; replaying others gives exactly those."""
    ctl = mismatch.Controller(model)
    plain = mismatch.one_pass(ctl, *sequence)
    same = mismatch.one_pass(ctl, *sequence, replay=plain.routes)
    assert torch.allclose(same.logits, plain.logits, atol=1e-5)
    count = model.config.num_local_experts if hasattr(model.config, "num_local_experts") else model.config.num_experts
    other = [(r + 1) % count for r in plain.routes]
    moved = mismatch.one_pass(ctl, *sequence, replay=other)
    ctl.close()
    assert all(torch.equal(a, b) for a, b in zip(moved.routes, other))
    assert not torch.allclose(moved.logits, plain.logits, atol=1e-5)


def test_one_ulp_moves_one_element_of_the_prefill_only(device):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(mixtral_config()).to(device, torch.bfloat16).eval()
    prompt, later = torch.arange(3, 3 + P, device=device)[None], torch.tensor([[5]], device=device)
    embed = model.get_input_embeddings()
    with torch.inference_mode():
        before, before_later = embed(prompt), embed(later)
        handle = mismatch.one_ulp(model, prompt[0], seed=3)
        after, after_later = embed(prompt), embed(later)
        handle.remove()
        assert torch.equal(embed(prompt), before) and torch.equal(after_later, before_later)
    changed = before != after
    assert int(changed.sum()) == 1
    step = (after[changed] / before[changed] - 1).float()
    assert 2 ** -8 <= float(step) <= 2 ** -7  # one BF16 step, away from zero


def test_workers_and_an_interrupted_run_give_the_result_of_one_process(model, tmp_path, monkeypatch):
    """Two processes sharing the weights, then the same folder with one sequence missing."""
    import argparse

    import moe_rl_study as study
    n, steps = 3, 4
    g = torch.Generator().manual_seed(2)
    prompts = [torch.randint(3, 90, (P + i,), generator=g).tolist() for i in range(n)]
    tokens = torch.randint(3, 90, (n, steps), generator=g)
    torch.save({"prompt_ids": prompts}, tmp_path / "prompts.pt")
    torch.save({"gen": {("stock", 1, "sample", 0, 128): {"tokens": tokens, "logp": torch.zeros(n, steps)}}}, tmp_path / "gen.pt")
    monkeypatch.setattr(study.Setting, "load", lambda self, path: model)

    def run(out, workers):
        args = argparse.Namespace(model="tiny", setting="default", prompts=tmp_path / "prompts.pt", gen=tmp_path / "gen.pt",
                                  n=n, steps=steps, only=None, arms="repeat-T2", workers=workers, out=str(tmp_path / out),
                                  router="stock")
        with pytest.raises(SystemExit) as stop:
            mismatch.cmd_components(args)
        assert stop.value.code == 0  # closure
        return torch.load(args.out, weights_only=False)

    one, two = run("one.pt", 1), run("two.pt", 2)
    parts = tmp_path / "two.pt.parts"
    kept = (parts / "0000.pt").stat().st_mtime_ns
    (parts / "0001.pt").unlink()
    resumed = run("two.pt", 1)
    assert (parts / "0000.pt").stat().st_mtime_ns == kept and (parts / "0001.pt").exists()
    for other in (two, resumed):
        assert torch.equal(one["t2_logp"], other["t2_logp"]) and one["calls"] == other["calls"]
        for name, values in one["results"].items():
            for key, value in values.items():
                same = torch.equal(value, other["results"][name][key]) if torch.is_tensor(value) else value == other["results"][name][key]
                assert same, (name, key)
