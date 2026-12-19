"""The kernels against Transformers' own grouped_mm, bit for bit."""
import importlib.util
import inspect
import sys

import pytest
import torch
from helpers import mixtral_config, moe_block, olmoe_config, qwen_config, rows_for, same_bits
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

from moehotspot import experts, kernels
from moehotspot.experts import experts_forward, stock_depends_on_rows

STOCK = ALL_EXPERTS_FUNCTIONS["grouped_mm"]
ROWS = [1, 2, 3, 4, 7, 16, 17, 32, 33, 64, 65, 100, 128]
ROW_LIMITS = dict(experts.MAX_ROWS_OF)


@pytest.fixture(autouse=True)
def kernels_up_to_128_rows(monkeypatch):
    """An L40S hands over at 64 rows because stock is faster there; the kernels must be right up to 128 on every GPU."""
    monkeypatch.setattr(experts, "MAX_ROWS_OF", {})


@pytest.mark.parametrize("sort", ["pairs", "counting"])
@pytest.mark.parametrize("rows", ROWS)
def test_mixtral_layer_equals_stock(rows, sort, device, monkeypatch):
    monkeypatch.setenv("MOE_ROUTE_SORT", sort)
    block = moe_block(mixtral_config(), device)
    call = rows_for(block, rows, device)
    assert same_bits(experts_forward(block.experts, *call), STOCK(block.experts, *call))


@pytest.mark.parametrize("rows", [1, 2, 3, 8, 17, 32])
def test_top8_layer_equals_stock(rows, device):
    """Eight experts per token, BF16 gates: the order of the final sum matters."""
    block = moe_block(qwen_config(), device)
    call = rows_for(block, rows, device)
    assert call[2].dtype == torch.bfloat16 and call[1].shape == (rows, 8)
    assert same_bits(experts_forward(block.experts, *call), STOCK(block.experts, *call))


def test_all_rows_on_one_expert_pair(device):
    block = moe_block(mixtral_config(), device)
    x, ids, gates = rows_for(block, 100, device)
    ids = torch.tensor([[5, 2]], device=device).expand(100, 2).contiguous()
    assert same_bits(experts_forward(block.experts, x, ids, gates), STOCK(block.experts, x, ids, gates))


def test_output_of_a_row_does_not_depend_on_the_batch(device):
    block = moe_block(mixtral_config(), device)
    x, ids, gates = rows_for(block, 70, device)
    batch = experts_forward(block.experts, x, ids, gates)
    for row in (0, 33, 69):
        one = slice(row, row + 1)
        assert same_bits(experts_forward(block.experts, x[one], ids[one], gates[one]), batch[one])


# Small tiles for every kernel path: the tiny weights then need several K blocks and several
# column tiles, as Mixtral's and Qwen's do with the real tiles.
SMALL_TILES = {key: "32,32,4,0" for key in (
    "MOE_FUSED_GATE_UP_CONFIG", "MOE_FUSED_DOWN_CONFIG", "MOE_FUSED_TALL_GATE_UP_CONFIG",
    "MOE_FUSED_TALL_DOWN_CONFIG", "MOE_SMALL_TC_FUSED_GATE_UP_CONFIG", "MOE_SMALL_TC_FUSED_DOWN_CONFIG")}


def small_tiles(monkeypatch):
    for key, value in SMALL_TILES.items():
        monkeypatch.setenv(key, value)


# hidden 72: not a multiple of any K block, so the masked last block is exercised
@pytest.mark.parametrize("hidden", [64, 72])
@pytest.mark.parametrize("config, rows", [
    (mixtral_config, 1), (mixtral_config, 2), (mixtral_config, 24), (mixtral_config, 100),
    (mixtral_config, 128), (qwen_config, 1), (qwen_config, 9), (qwen_config, 32),
    (olmoe_config, 1), (olmoe_config, 9), (olmoe_config, 32)])
def test_layer_with_small_tiles_equals_stock(config, rows, hidden, device, monkeypatch):
    small_tiles(monkeypatch)
    block = moe_block(config(hidden_size=hidden), device)
    call = rows_for(block, rows, device)
    assert same_bits(experts_forward(block.experts, *call), STOCK(block.experts, *call))


def exactly_rounded(experts, x, ids, gates):
    """Stock's steps with the two products in FP64. moe_block's sums are exact in FP32, so this is the one right answer."""
    rows, top_k = ids.shape
    flat, routed = ids.reshape(-1), x.repeat_interleave(top_k, 0)

    def product(inputs, weights):
        out = torch.empty(len(flat), weights.shape[1], dtype=x.dtype, device=x.device)
        for e in flat.unique().tolist():
            out[flat == e] = (inputs[flat == e].double() @ weights[e].double().T).float().to(x.dtype)
        return out

    out = product(experts._apply_gate(product(routed, experts.gate_up_proj)), experts.down_proj)
    return (out * gates.reshape(-1, 1)).view(rows, top_k, -1).sum(1).to(x.dtype)


def check_exact(block, rows, device):
    call = rows_for(block, rows, device)
    expected = exactly_rounded(block.experts, *call)
    assert same_bits(experts_forward(block.experts, *call), expected)
    if not stock_depends_on_rows(call[0].device):  # on an L40S stock misses the exact result for many rows
        assert same_bits(STOCK(block.experts, *call), expected)


@pytest.mark.parametrize("config, rows", [(mixtral_config, 1), (mixtral_config, 100), (olmoe_config, 9)])
def test_layer_is_exactly_rounded(config, rows, device):
    check_exact(moe_block(config(), device), rows, device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the default tiles loop only over real sizes, slow in the interpreter")
@pytest.mark.parametrize("config, rows", [(mixtral_config, 1), (mixtral_config, 2), (mixtral_config, 24), (mixtral_config, 128),
                                          (olmoe_config, 1), (olmoe_config, 9), (olmoe_config, 32)])
def test_layer_of_real_size_with_the_default_tiles_is_exactly_rounded(config, rows, device):
    """OLMoE's hidden and expert sizes. With the tiny ones the default tiles never loop over K and need no buffers,
    which hid that they did not fit an L40S's shared memory (checklist step 7). The sums here are exact, so another
    order of additions, as on an A100, shows only in moehotspot_stress.py."""
    check_exact(moe_block(config(hidden_size=2048, intermediate_size=1024), device), rows, device)


@pytest.mark.parametrize("limit, fewer", [(232448, False), (166912, False), (101376, True)], ids=["h200", "a100", "l40s"])
def test_every_launch_fits_the_gpus_shared_memory(limit, fewer, device, monkeypatch):
    """On an H200 and an A100 nothing changes; on an L40S the stages go down until the tiles fit."""
    monkeypatch.setattr(kernels, "_shared_budget", lambda device: min(kernels.FUSED_SHARED_BUDGET, limit))
    real, seen = kernels._fit_stages, []

    def fit(stages, tile_elements, x):
        fitted = real(stages, tile_elements, x)
        seen.append((stages, fitted, (fitted or 3) * tile_elements * 2))
        return fitted

    monkeypatch.setattr(kernels, "_fit_stages", fit)
    for config, rows in ((mixtral_config, 1), (mixtral_config, 24), (mixtral_config, 100), (olmoe_config, 9)):
        block = moe_block(config(), device)
        call = rows_for(block, rows, device)
        assert same_bits(experts_forward(block.experts, *call), STOCK(block.experts, *call))
    assert len(seen) == 8 and all(size <= limit for _, _, size in seen)
    assert any(before != after for before, after, _ in seen) == fewer


@pytest.mark.parametrize("sort", ["pairs", "counting"])
@pytest.mark.parametrize("rows", [1, 16, 17, 31, 32])
def test_qwen_shapes_with_both_sorts_equal_stock(rows, sort, device, monkeypatch):
    """Qwen3-30B-A3B's 128 experts and top-8 (here with small weights), at the 256-route limit."""
    monkeypatch.setenv("MOE_ROUTE_SORT", sort)
    block = moe_block(qwen_config(num_experts=128), device)
    call = rows_for(block, rows, device)
    assert same_bits(experts_forward(block.experts, *call), STOCK(block.experts, *call))


@pytest.mark.parametrize("config, rows", [
    (lambda: qwen_config(num_experts=12), 3), (lambda: qwen_config(num_experts=12), 32),
    (lambda: mixtral_config(num_local_experts=6), 5), (lambda: mixtral_config(num_local_experts=6), 100),
    (lambda: mixtral_config(num_experts_per_tok=1), 1), (lambda: mixtral_config(num_experts_per_tok=1), 50)],
    ids=["12 experts r3", "12 experts r32", "6 experts r5", "6 experts r100", "top-1 r1", "top-1 r50"])
def test_other_expert_counts_and_top_k_equal_stock(config, rows, device):
    """Expert counts that are not a power of two (the route sort pads them), and top-1."""
    block = moe_block(config(), device)
    call = rows_for(block, rows, device)
    assert same_bits(experts_forward(block.experts, *call), STOCK(block.experts, *call))


@pytest.mark.parametrize("capability, depends", [((8, 0), True), ((8, 9), True), ((9, 0), False), ((10, 0), False), ((12, 0), True)])
def test_gpus_whose_stock_experts_depend_on_the_rows(capability, depends, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    assert stock_depends_on_rows(torch.device("cuda:0")) == depends and not stock_depends_on_rows(torch.device("cpu"))


@pytest.mark.parametrize("config, rows", [(mixtral_config, 1), (mixtral_config, 130), (mixtral_config, 300), (olmoe_config, 33), (olmoe_config, 70)])
def test_for_the_invariant_forward_the_kernels_take_every_size(config, rows, device, monkeypatch):
    """As on an A100 after patch_invariant: never stock, however many rows, and the gradients of stock's formula."""
    block = moe_block(config(), device)
    x, ids, gates = rows_for(block, rows, device)
    expected = STOCK(block.experts, x, ids, gates)
    monkeypatch.setattr(experts, "stock_depends_on_rows", lambda device: True)
    setattr(block.experts, experts.EVERY_SIZE, True)
    calls = []
    monkeypatch.setitem(ALL_EXPERTS_FUNCTIONS._global_mapping, "grouped_mm", lambda *a: calls.append(1) or STOCK(*a))
    assert same_bits(experts_forward(block.experts, x, ids, gates), expected) and not calls

    def gradients(forward):
        inputs = [x.clone().requires_grad_(), gates.clone().requires_grad_()]
        weights = [block.experts.gate_up_proj.requires_grad_(), block.experts.down_proj.requires_grad_()]
        out = forward(block.experts, inputs[0], ids, inputs[1])
        return out, torch.autograd.grad(out, inputs + weights, torch.ones_like(out))

    (out, ours), (_, stock) = gradients(experts_forward), gradients(STOCK)
    assert same_bits(out.detach(), expected) and calls == [1]  # stock ran once, for the backward pass
    assert all(torch.equal(a, b) for a, b in zip(ours, stock))


@pytest.mark.parametrize("config, rows, limit, kernels_run", [
    (mixtral_config, 128, 128, True), (mixtral_config, 129, 128, False), (olmoe_config, 70, 128, True), (olmoe_config, 129, 128, False),
    (olmoe_config, 64, 64, True), (olmoe_config, 65, 64, False)])
def test_where_stock_depends_on_the_rows_patch_alone_leaves_large_calls_to_stock(config, rows, limit, kernels_run, device, monkeypatch):
    """As on an A100 or L40S: the kernels up to the limit, in pieces beyond 256 routes; the prompt and training go to stock."""
    block = moe_block(config(), device)
    x, ids, gates = rows_for(block, rows, device)
    expected, calls = STOCK(block.experts, x, ids, gates), []
    monkeypatch.setattr(experts, "stock_depends_on_rows", lambda device: True)
    monkeypatch.setattr(experts, "max_rows", lambda device: limit)
    monkeypatch.setitem(ALL_EXPERTS_FUNCTIONS._global_mapping, "grouped_mm", lambda *a: calls.append(1) or STOCK(*a))
    assert same_bits(experts_forward(block.experts, x, ids, gates), expected) and calls == [1] * (not kernels_run)
    calls.clear()
    assert same_bits(experts_forward(block.experts, x.clone().requires_grad_(), ids, gates).detach(), expected) and calls == [1]


def test_row_limit_of_each_gpu(monkeypatch):
    monkeypatch.setattr(experts, "MAX_ROWS_OF", ROW_LIMITS)
    for capability, limit in (((8, 0), 128), ((8, 9), 64), ((9, 0), 128), ((10, 0), 128)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
        assert experts.max_rows(torch.device("cuda:0")) == limit
    assert experts.max_rows(torch.device("cpu")) == 128


@pytest.mark.parametrize("method", ["pairs", "counting"])
@pytest.mark.parametrize("experts", [8, 12, 60, 128])
@pytest.mark.parametrize("routes", [1, 16, 17, 200, 256])
def test_route_sort_is_the_stable_sort(routes, experts, method, device):
    g = torch.Generator().manual_seed(routes * 1000 + experts)
    ids = torch.randint(0, experts, (routes,), generator=g)
    ids[: routes // 3] = experts - 1  # a crowded expert, and usually some empty ones
    order, counts, offsets = kernels.route_sort(ids.to(device), routes, experts, method=method)
    want_counts = torch.bincount(ids, minlength=experts)
    assert torch.equal(order.cpu().long(), torch.sort(ids, stable=True).indices)
    assert torch.equal(counts.cpu().long(), want_counts)
    assert torch.equal(offsets.cpu().long(), torch.cumsum(want_counts, 0) - want_counts)


@pytest.mark.parametrize("case", [
    # (config, rows, how the input is altered, whether the kernels must run)
    ("mixtral", 128, None, True), ("mixtral", 129, None, False),
    ("qwen", 32, None, True), ("qwen", 33, None, False),  # 256 and 264 routes
    ("mixtral", 0, None, False), ("mixtral", 8, "strided input", False),
    ("mixtral", 8, "input needs grad", False), ("mixtral", 8, "weights need grad, no_grad", True)],
    ids=lambda case: f"{case[0]}-{case[1]}-{case[2] or 'plain'}")
def test_dispatch_falls_back_to_stock_outside_the_kernels_range(case, device, monkeypatch):
    name, rows, change, kernels_run = case
    monkeypatch.setattr(experts, "stock_depends_on_rows", lambda device: False)  # the rule of an H200, on any GPU
    block = moe_block((mixtral_config if name == "mixtral" else qwen_config)(), device)
    x, ids, gates = rows_for(block, rows, device)
    calls = []
    for fn in ("fused_small_moe", "small_tc_fused_moe"):
        original = getattr(kernels, fn)
        monkeypatch.setattr(kernels, fn, lambda *a, original=original: calls.append(fn) or original(*a))
    grad = torch.no_grad() if change == "weights need grad, no_grad" else torch.enable_grad()
    if change == "strided input":
        x = torch.cat([x, x], 1)[:, ::2]
        assert not x.is_contiguous()
    if change == "input needs grad":
        x = x.clone().requires_grad_(True)
    if change == "weights need grad, no_grad":
        block.experts.requires_grad_(True)
    with grad:
        got = experts_forward(block.experts, x, ids, gates)
        want = STOCK(block.experts, x, ids, gates)
    assert bool(calls) == kernels_run
    assert same_bits(got.detach(), want.detach())


# Deliberately broken kernels. If the comparisons above accepted one of these, they would prove
# nothing. Each: (text in kernels.py, how often it occurs, replacement, the call that must catch it).
MIXTRAL_24 = dict(config="mixtral", rows=24, run="fused")
MUTATIONS = {
    "gate not rounded to BF16": (
        "gate = acc_g.to(tl.bfloat16).to(tl.float32)", 1, "gate = acc_g", MIXTRAL_24),
    "SiLU not rounded to BF16": (
        "silu_bf16 = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)\n        value", 1,
        "silu_bf16 = gate * tl.sigmoid(gate)\n        value", MIXTRAL_24),
    "projection not rounded before the combine": (
        "y = acc.to(tl.bfloat16).to(tl.float32) * gate[:, None]", 1, "y = acc * gate[:, None]", MIXTRAL_24),
    "gates of the two experts swapped": (
        "gate = tl.load(Gates + route, mask", 1, "gate = tl.load(Gates + (route ^ 1), mask", MIXTRAL_24),
    "last K block skipped": (
        "for k_start in range(tl.cdiv(K, BLOCK_K)):", None,
        "for k_start in range(tl.cdiv(K, BLOCK_K) - 1):", MIXTRAL_24),
    "weights of the wrong expert": (
        "w_base = W + expert * (2 * INTER)", None, "w_base = W + (expert ^ 1) * (2 * INTER)", MIXTRAL_24),
    "small-tc projection not rounded (batch-1 decode)": (
        "y = tl.sum(acc, axis=0).to(tl.bfloat16).to(tl.float32) * gate", 1, "y = tl.sum(acc, axis=0) * gate",
        dict(config="mixtral", rows=2, run="small_tc")),
    "token of a route off by one (Qwen)": (
        "        token = route // TOP_K", 2, "        token = (route // TOP_K) ^ 1",
        dict(config="qwen", rows=8, run="fused")),
    "per-route store indexed by token (Qwen)": (
        "tl.store(Out + route[:, None] * N + cols[None, :], acc.to(tl.bfloat16),", 1,
        "tl.store(Out + token[:, None] * N + cols[None, :], acc.to(tl.bfloat16),",
        dict(config="qwen", rows=8, run="fused")),
    "tall tile grid skips each expert's first tile": (
        "hit = (pid >= seen) & (pid < seen + nt)", 1, "hit = (pid > seen) & (pid < seen + nt)",
        dict(config="mixtral", rows=100, run="fused")),
    # The sorts below stay a permutation (every write in bounds) but are not stable. The layer
    # output does not depend on that order, so the sort itself is checked against torch.sort.
    "pairs sort reverses routes of an expert": (
        "(r[None, :] < r[:, None])", 1, "(r[None, :] > r[:, None])", dict(sort="pairs")),
    "counting sort reverses routes of an expert": (
        "rank - 1 + offsets[:, None]", 1, "counts[:, None] - rank + offsets[:, None]",
        dict(sort="counting")),
}


@pytest.mark.parametrize("name", MUTATIONS)
def test_broken_kernel_is_caught(name, device, monkeypatch, tmp_path):
    old, count, new, case = MUTATIONS[name]
    source = inspect.getsource(kernels)
    found = source.count(old)
    assert found and (count is None or found == count), "the kernel source changed: update this mutation"
    # Triton compiles a kernel from its source file, so the broken copy is written to one.
    path = tmp_path / "broken_kernels.py"
    path.write_text(source.replace(old, new))
    spec = importlib.util.spec_from_file_location("broken_kernels", path)
    broken = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "broken_kernels", broken)
    spec.loader.exec_module(broken)
    small_tiles(monkeypatch)
    if "config" not in case:  # a sort mutation: the stable-sort reference must reject it
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(0, 8, (48,), generator=g).to(device)
        reference = torch.sort(ids.cpu(), stable=True).indices
        for module, want in ((kernels, True), (broken, False)):
            order, _, _ = module.route_sort(ids, 48, 8, method=case["sort"])
            assert torch.equal(order.cpu().long(), reference) == want
        return
    block = moe_block(mixtral_config() if case["config"] == "mixtral" else qwen_config(), device)
    x, ids, gates = rows_for(block, case["rows"], device)
    top_k = ids.shape[1]
    expected = STOCK(block.experts, x, ids, gates)

    def run(module):
        fn = module.small_tc_fused_moe if case["run"] == "small_tc" else module.fused_small_moe
        out, _ = fn(x, ids, gates, block.experts.gate_up_proj, block.experts.down_proj, top_k)
        return out.to(x.dtype)

    assert same_bits(run(kernels), expected)
    assert not same_bits(run(broken), expected)


def test_unordered_combine_is_refused_for_top8(device):
    block = moe_block(qwen_config(), device)
    x, ids, gates = rows_for(block, 2, device)
    with pytest.raises(ValueError, match="top-2"):
        kernels.small_tc_fused_moe(x, ids, gates, block.experts.gate_up_proj, block.experts.down_proj, 8)


def test_weights_beyond_32_bit_offsets_are_refused():
    deepseek_v3 = torch.empty(256, 2 * 2048, 7168, device="meta")
    mixtral = torch.empty(8, 2 * 14336, 4096, device="meta")
    kernels.check_weight_offsets(mixtral)
    with pytest.raises(ValueError, match="32-bit"):
        kernels.check_weight_offsets(deepseek_v3)
