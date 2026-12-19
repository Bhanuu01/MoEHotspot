"""The invariant forward: a token's result must not depend on what is computed with it."""
import importlib.util
import inspect

import pytest
import torch
from helpers import mixtral_config, olmoe_config, qwen_config, same_bits
from transformers import AutoModelForCausalLM, DynamicCache, StaticCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import moehotspot.invariant as invariant

P, S = 9, 6


def qwen_group8(**changes):
    return qwen_config(num_attention_heads=16, num_key_value_heads=2, **changes)


def olmoe_clamped(**changes):
    """Some OLMoE checkpoints clamp q, k and v in place, which must also work with gradients."""
    return olmoe_config(clip_qkv=0.5, **changes)


MODELS = pytest.mark.parametrize("config", [mixtral_config, qwen_group8, olmoe_config, olmoe_clamped],
                                 ids=["mixtral", "qwen", "olmoe", "olmoe-clamped"])


# ---------------------------------------------------------------- kernels against references
@pytest.mark.parametrize("rows,out,inner", [(1, 8, 64), (3, 97, 64), (70, 130, 200), (64, 128, 128)])
def test_linear_is_the_correctly_rounded_product(rows, out, inner, device):
    """On inputs whose sums are exact in FP32 there is one right answer, whatever the order."""
    g = torch.Generator().manual_seed(rows)
    x = (torch.randint(-127, 128, (rows, inner), generator=g) / 256).to(device, torch.bfloat16)
    w = torch.randint(-3, 4, (out, inner), generator=g).to(device, torch.bfloat16)
    expected = (x.double() @ w.double().T).float().bfloat16()
    assert same_bits(invariant.linear(x, w), expected)


@pytest.mark.parametrize("dim", [16, 72, 128, 700])
def test_rms_norm_is_the_formula_and_each_row_stands_alone(dim, device):
    g = torch.Generator().manual_seed(dim)
    x = torch.randn(2, 5, dim, generator=g).to(device, torch.bfloat16) * 3
    weight = torch.rand(dim, generator=g).to(device, torch.bfloat16) + 0.5
    got = invariant.rms_norm(x, weight, 1e-5)
    wide = x.double()
    expected = weight.double() * wide / (wide.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()
    assert torch.allclose(got.double(), expected, rtol=2 ** -7, atol=1e-30)  # two roundings to BF16
    assert same_bits(got, torch.stack([invariant.rms_norm(row, weight, 1e-5) for row in x.flatten(0, 1)]).view_as(got))


def qkv(batch, heads, groups, length, dim, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    make = lambda h: torch.randn(batch, h, length, dim, generator=g).to(device, torch.bfloat16)
    return make(heads), make(heads // groups), make(heads // groups)


def ranges(first, length, device):
    """Causal key ranges of sequences that start at first[b]."""
    end = torch.arange(1, length + 1, dtype=torch.int32).expand(len(first), length).contiguous()
    return torch.tensor(first, dtype=torch.int32, device=device), end.to(device)


def reference_attention(q, k, v, first, end, scale):
    """Straight from the definition, in FP64."""
    groups = q.shape[1] // k.shape[1]
    k, v = (t.double().repeat_interleave(groups, 1) for t in (k, v))
    score = q.double() @ k.transpose(-1, -2) * scale
    keys = torch.arange(k.shape[2], device=q.device)
    seen = (keys >= first[:, None, None]) & (keys < end[:, :, None])
    return (score.masked_fill(~seen[:, None], float("-inf")).softmax(-1) @ v).transpose(1, 2)


@pytest.mark.parametrize("heads,groups,length,dim", [(4, 1, 5, 16), (8, 4, 40, 16), (8, 4, 70, 8), (16, 8, 33, 24)])
def test_attention_matches_the_definition(heads, groups, length, dim, device):
    q, k, v = qkv(2, heads, groups, length, dim, device)
    first, end = ranges([0, 3], length, device)
    got = invariant.attention(q, k, v, first, end, dim ** -0.5, block_q=16, block_kv=16)
    expected = reference_attention(q, k, v, first, end, dim ** -0.5)
    real = torch.arange(length) >= 3  # sequence 1 has no key before row 3
    assert torch.allclose(got[0].double(), expected[0], atol=0.02)
    assert torch.allclose(got[1][real].double(), expected[1][real], atol=0.02)
    assert not got[1][~real].any()


def attention_rows_alone(q, k, v, first, end, scale, **blocks):
    """Every row by itself, reading only the keys it may see, as decoding does."""
    parts = []
    for row in range(q.shape[2]):
        parts.append(invariant.attention(q[:, :, row:row + 1], k[:, :, :row + 1], v[:, :, :row + 1],
                                         first, end[:, row:row + 1].contiguous(), scale, **blocks))
    return torch.cat(parts, 1)


def shifted(q, k, v, pad):
    """The same sequence after `pad` padding positions."""
    return tuple(torch.cat([torch.randn_like(t[:, :, :pad]), t], 2) for t in (q, k, v))


@pytest.fixture
def attention_case(device):
    q, k, v = qkv(1, 8, 4, 40, 16, device)
    return q, k, v, *ranges([0], 40, device)


SMALL = {"block_q": 16, "block_kv": 16}


def check_invariance(q, k, v, first, end, device):
    whole = invariant.attention(q, k, v, first, end, 0.25, **SMALL)
    assert same_bits(whole, attention_rows_alone(q, k, v, first, end, 0.25, **SMALL)), "one pass vs decoding"
    for pad in (1, 5, 16, 21):
        padded = invariant.attention(*shifted(q, k, v, pad), *ranges([pad], 40 + pad, device), 0.25, **SMALL)
        assert same_bits(padded[:, pad:], whole), f"left padding {pad}"


def test_a_row_does_not_depend_on_its_company(attention_case, device):
    check_invariance(*attention_case, device)


def test_unused_cache_slots_are_never_read(attention_case):
    q, k, v, first, end = attention_case
    junk = lambda t: torch.cat([t, torch.full_like(t[:, :, :24], float("nan"))], 2)
    assert same_bits(invariant.attention(q, junk(k), junk(v), first, end, 0.25, **SMALL),
                     invariant.attention(q, k, v, first, end, 0.25, **SMALL))


def test_later_tokens_do_not_leak(attention_case, device):
    q, k, v, first, end = attention_case
    whole = invariant.attention(q, k, v, first, end, 0.25, **SMALL)
    changed = [t.clone() for t in (q, k, v)]
    for t in changed:
        t[:, :, 25:] = 7.0
    other = invariant.attention(*changed, first, end, 0.25, **SMALL)
    assert same_bits(other[:, :25], whole[:, :25]) and not same_bits(other[:, 25:], whole[:, 25:])


MUTATIONS = {
    "blocks counted from zero": ("for start in range(first, last, BLOCK_KV)", "for start in range(0, last, BLOCK_KV)"),
    "future keys of the tile visible": ("seen = kv[None, :] < end[:, None]", "seen = kv[None, :] < last"),
    "padding visible": ("first = tl.load(First + batch)", "first = 0"),
    "no rescaling between blocks": ("acc * decay[:, None]", "acc"),  # once with the guard, once without
}


def kernel_from_source(source, folder):
    """The attention kernel compiled from changed source. Triton on a GPU only takes kernels from a file."""
    path = folder / "changed_kernel.py"
    path.write_text("import triton\nimport triton.language as tl\n\n\n" + source)
    spec = importlib.util.spec_from_file_location("changed_kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.attention_kernel


def check_attention(q, k, v, first, end, device):
    check_invariance(q, k, v, first, end, device)
    expected = reference_attention(q, k, v, first, end, 0.25)
    assert torch.allclose(invariant.attention(q, k, v, first, end, 0.25, **SMALL).double(), expected, atol=0.02)


def test_the_unchanged_kernel_passes_when_loaded_like_the_broken_ones(attention_case, device, monkeypatch, tmp_path):
    source = inspect.getsource(invariant.attention_kernel.fn)
    monkeypatch.setattr(invariant, "attention_kernel", kernel_from_source(source, tmp_path))
    check_attention(*attention_case, device)


@pytest.mark.parametrize("guard", [False, True])
@pytest.mark.parametrize("name", MUTATIONS)
def test_broken_attention_kernels_are_caught(name, guard, attention_case, device, monkeypatch, tmp_path):
    old, new = MUTATIONS[name]
    monkeypatch.setattr(invariant, "needs_guard", lambda device: guard)
    source = inspect.getsource(invariant.attention_kernel.fn)
    assert source.count(old) == (2 if "rescaling" in name else 1)
    monkeypatch.setattr(invariant, "attention_kernel", kernel_from_source(source.replace(old, new), tmp_path))
    with pytest.raises(AssertionError):
        check_attention(*attention_case, device)


def test_the_guard_keeps_finished_rows_and_every_bit(attention_case, device, monkeypatch, tmp_path):
    """A block past a row's end is made to change the row's sum, as seen on the B200: only the guarded kernel may pass."""
    q, k, v, first, end = attention_case
    assert same_bits(*(invariant.attention(q, k, v, first, end, 0.25, guard=g, **SMALL) for g in (False, True)))
    monkeypatch.setattr(invariant, "needs_guard", lambda device: True)
    check_attention(*attention_case, device)
    old = "        value = tl.load(Value"
    source = inspect.getsource(invariant.attention_kernel.fn)
    assert source.count(old) == 1
    faulty = source.replace(old, "        weight = tl.where((start < end)[:, None], weight, 0.05)\n" + old)
    monkeypatch.setattr(invariant, "attention_kernel", kernel_from_source(faulty, tmp_path))
    check_attention(*attention_case, device)
    monkeypatch.setattr(invariant, "needs_guard", lambda device: False)
    with pytest.raises(AssertionError):
        check_attention(*attention_case, device)


@pytest.mark.parametrize("rows", [1, 63, 64, 65, 200])
def test_large_calls_run_in_pieces_with_the_same_bits(rows, device, monkeypatch):  # 16 is the smallest K tile a GPU takes
    x, weight = torch.randn(rows, 24, device=device).bfloat16(), torch.randn(40, 24, device=device).bfloat16()
    whole, calls, kernel = invariant.linear(x, weight, (16, 16, 16)), [], invariant.linear_kernel

    class Counted:
        def __getitem__(self, grid):
            calls.append(grid)
            return kernel[grid]
    monkeypatch.setattr(invariant, "linear_kernel", Counted())
    monkeypatch.setattr(invariant, "MAX_ELEMENTS", 64 * 40 + 39)  # 64 rows at a time
    assert same_bits(invariant.linear(x, weight, (16, 16, 16)), whole) and len(calls) == -(-rows // 64)
    monkeypatch.setattr(invariant, "MAX_ELEMENTS", 15 * 40)
    with pytest.raises(ValueError, match="32-bit"):
        invariant.linear(x, weight, (16, 16, 16))


@pytest.mark.parametrize("capability, guard", [((8, 0), False), ((8, 9), False), ((9, 0), False), ((10, 0), True), ((12, 0), True)])
def test_which_gpus_get_the_guard(capability, guard, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    assert invariant.needs_guard(torch.device("cuda", 0)) is guard and not invariant.needs_guard(torch.device("cpu"))


# ---------------------------------------------------------------- whole models
def tiny(config, device, mode="kernels", **changes):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config(**changes)).to(device, torch.bfloat16).eval()
    return invariant.patch_invariant(model, mode)


def tokens(device, batch=3):
    return torch.randint(3, 90, (batch, P + S), generator=torch.Generator().manual_seed(1)).to(device)


@torch.no_grad()
def decode(model, ids, cache, mask=None, prompt=P):
    """Prefill, then one token at a time. Logits of the last prompt row and of every later row."""
    kwargs = {}
    if mask is not None:
        kwargs = {"attention_mask": mask[:, :prompt], "position_ids": (mask.cumsum(1) - 1).clamp_min(0)[:, :prompt]}
    out = [model(ids[:, :prompt], past_key_values=cache, use_cache=True, **kwargs).logits[:, -1]]
    for t in range(prompt, ids.shape[1]):
        if mask is not None:
            kwargs = {"attention_mask": mask[:, :t + 1], "position_ids": mask[:, :t + 1].sum(1, keepdim=True) - 1}
        out.append(model(ids[:, t:t + 1], past_key_values=cache, use_cache=True, **kwargs).logits[:, -1])
    return torch.stack(out, 1)


@MODELS
def test_one_pass_equals_decoding_bit_for_bit(config, device):
    model, ids = tiny(config, device), tokens(device)
    with torch.no_grad():
        one_pass = model(ids).logits[:, P - 1:]
        alone = torch.cat([model(row[None]).logits[:, P - 1:] for row in ids])
    assert same_bits(one_pass, alone)
    assert same_bits(one_pass, decode(model, ids, DynamicCache(config=model.config)))
    assert same_bits(one_pass, decode(model, ids, StaticCache(config=model.config, max_cache_len=P + S + 11)))


@MODELS
def test_left_padded_batch_equals_each_sequence_alone(config, device):
    model, ids = tiny(config, device), tokens(device)
    pads = [0, 4, 7]
    with torch.no_grad():
        alone = [model(row[pad:][None]).logits[0, P - 1 - pad:] for row, pad in zip(ids, pads)]
    mask = torch.ones_like(ids)
    for row, pad in enumerate(pads):
        mask[row, :pad] = 0
    batched = decode(model, ids * mask, DynamicCache(config=model.config), mask)
    assert same_bits(batched, torch.stack(alone))


@pytest.mark.parametrize("mode", invariant.MODES)
@MODELS
def test_stays_close_to_stock(config, mode, device):
    model, ids = tiny(config, device, mode), tokens(device)
    with torch.no_grad():
        ours = model(ids).logits
        stock = invariant.unpatch_invariant(model)(ids).logits
    assert torch.allclose(ours.float(), stock.float(), atol=0.06)


@MODELS
def test_training_has_the_same_forward_and_stock_gradients(config, device):
    model, ids = tiny(config, device), tokens(device)

    def step():
        model.zero_grad()
        logits = model(ids).logits
        torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1).float(), ids[:, 1:].flatten()).backward()
        return logits.detach(), {n: p.grad.float().clone() for n, p in model.named_parameters() if p.grad is not None}
    with torch.no_grad():
        expected = model(ids).logits
    logits, ours = step()
    assert same_bits(logits, expected)
    invariant.unpatch_invariant(model)
    _, stock = step()
    assert ours.keys() == stock.keys()
    a, b = (torch.cat([g[n].flatten() for n in stock]) for g in (ours, stock))
    assert torch.nn.functional.cosine_similarity(a, b, dim=0) > 0.999 and abs(a.norm() / b.norm() - 1) < 0.01


def test_unpatch_restores_stock(device):
    model = tiny(mixtral_config, device)
    invariant.patch_invariant(model, "minimal")  # switching modes starts from stock again
    replaced = {n.rsplit(".", 1)[-1] for n, m in model.named_modules() if "forward" in m.__dict__}
    assert replaced == {*invariant.PROJECTIONS, "input_layernorm", "post_attention_layernorm", "norm"}
    assert model.config._attn_implementation == invariant.attention_name("minimal")
    invariant.unpatch_invariant(model)
    assert model.config._attn_implementation == "sdpa" and ALL_ATTENTION_FUNCTIONS["sdpa"] is not None
    assert not any("forward" in m.__dict__ for m in model.modules())


def test_where_stock_experts_depend_on_the_rows_ours_are_used(device, monkeypatch):
    """As on an A100: mode "kernels" brings its own experts and takes them away again; the others say that they cannot."""
    import moehotspot
    from moehotspot import experts
    monkeypatch.setattr(experts, "stock_depends_on_rows", lambda device: True)
    model = AutoModelForCausalLM.from_config(mixtral_config()).to(device, torch.bfloat16).eval()
    before = model.get_experts_implementation()
    invariant.patch_invariant(model)
    assert experts.NAME in model.get_experts_implementation().values()
    moehotspot.unpatch(moehotspot.patch(model))  # e.g. a sampler switching its own experts on and off
    assert experts.NAME in model.get_experts_implementation().values()
    invariant.unpatch_invariant(model)
    assert model.get_experts_implementation() == before
    every_size = lambda: [hasattr(m, experts.EVERY_SIZE) for m in experts.expert_modules(model)]
    assert every_size() == [False, False]
    # In any order the kernels stay for as long as one of the two patches needs them, at every size while the invariant one does.
    for steps in ("patch patch_invariant unpatch unpatch_invariant", "patch patch_invariant unpatch_invariant unpatch",
                  "patch_invariant patch unpatch_invariant unpatch", "patch_invariant patch unpatch unpatch_invariant"):
        on = set()
        for step in steps.split():
            getattr(moehotspot, step)(model)
            on = on | {step} if step.startswith("patch") else on - {step[2:]}
            assert (experts.NAME in model.get_experts_implementation().values()) == bool(on), (steps, step)
            assert every_size() == ["patch_invariant" in on] * 2, (steps, step)
        assert model.get_experts_implementation() == before
    for mode in ("minimal", "grouped"):
        with pytest.warns(UserWarning, match="depends on the shape"):
            invariant.patch_invariant(model, mode)
        assert model.get_experts_implementation() == before


def test_refuses_models_it_cannot_make_invariant(device):
    make = lambda config, dtype: AutoModelForCausalLM.from_config(config).to(device, dtype)
    with pytest.raises(ValueError, match="bfloat16"):
        invariant.patch_invariant(make(mixtral_config(), torch.float32))
    with pytest.raises(ValueError, match="sliding"):
        invariant.patch_invariant(make(mixtral_config(sliding_window=4), torch.bfloat16))
    with pytest.raises(ValueError, match="no supported"):
        invariant.patch_invariant(torch.nn.ModuleDict({"config": torch.nn.Identity()}))


@MODELS
def test_the_gpu_check_passes_the_invariant_forward_and_catches_a_shape_dependent_one(config, device, monkeypatch):
    import moe_invariant_check as check
    model = tiny(config, device, num_hidden_layers=1)
    pool = tokens(device, batch=3).flatten()
    sequences = [pool[:11], pool[12:26], pool[27:39]]

    def suites():
        recorder = check.Recorder(model)
        found = dict(check.suites(model, recorder, sequences, 4, 2, first_chunk=5))
        for handle in recorder.handles:
            handle.remove()
        reference = found.pop("one pass, alone")
        return {name: check.compare(reference, results) for name, results in found.items()}
    for name, result in suites().items():
        assert result["logits_equal"] == result["router_equal"] == 3, (name, result)
    exact = invariant.linear
    monkeypatch.setattr(invariant, "linear", lambda x, w: exact(x, w) * (1 + x.shape[-2] / 8))
    broken = suites()
    assert broken["decoding, alone"]["logits_equal"] == 0 and broken["one pass, alone, again"]["logits_equal"] == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped_mm and SDPA have other kernels on a CPU")
@pytest.mark.parametrize("mode", ["minimal", "grouped"])
@MODELS
def test_stock_operations_alone_equal_decoding_on_a_gpu(config, mode, device):
    model, ids = tiny(config, device, mode), tokens(device)[:1]
    with torch.no_grad():
        one_pass = model(ids).logits[:, P - 1:]
    assert same_bits(one_pass, decode(model, ids, DynamicCache(config=model.config)))


def test_grouped_linear_is_linear_with_its_gradients(device):
    x = torch.randn(3, 5, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(48, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    got = invariant.grouped_linear(x, w)
    expected = torch.nn.functional.linear(x, w)
    assert got.shape == expected.shape and torch.allclose(got, expected, atol=0.1)
    a, b = (torch.autograd.grad(y.float().square().sum(), (x, w)) for y in (got, expected))
    assert all(torch.allclose(p, q, rtol=0.05, atol=2.0) for p, q in zip(a, b))


def test_long_sequences_have_the_length_asked_for():
    import moe_invariant_check as check
    prompts = [list(range(100))] * 8
    assert [len(s) for s in check.long_sequences(prompts, 3, 300)] == [298, 299, 300]
    with pytest.raises(ValueError, match="too few"):
        check.long_sequences(prompts, 8, 300)  # the old code returned shorter sequences here
