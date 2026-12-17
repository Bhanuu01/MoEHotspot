"""The kernels against Transformers' own grouped_mm, bit for bit."""
import importlib.util
import inspect
import sys

import pytest
import torch
from helpers import mixtral_config, moe_block, qwen_config, rows_for, same_bits
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

from moehotspot import kernels
from moehotspot.experts import experts_forward

STOCK = ALL_EXPERTS_FUNCTIONS["grouped_mm"]
ROWS = [1, 2, 3, 4, 7, 16, 17, 32, 33, 64, 65, 100, 128]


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


# Deliberately broken kernels. If the comparison above accepted one of these, it would prove nothing.
MUTATIONS = {
    "gate not rounded to BF16": (
        "gate = acc_g.to(tl.bfloat16).to(tl.float32)", "gate = acc_g"),
    "SiLU not rounded to BF16": (
        "silu_bf16 = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)\n        value",
        "silu_bf16 = gate * tl.sigmoid(gate)\n        value"),
    "projection not rounded before the combine": (
        "y = acc.to(tl.bfloat16).to(tl.float32) * gate[:, None]", "y = acc * gate[:, None]"),
    "gates of the two experts swapped": (
        "gate = tl.load(Gates + route, mask", "gate = tl.load(Gates + (route ^ 1), mask"),
    "last K block skipped": (
        "for k_start in range(tl.cdiv(K, BLOCK_K)):", "for k_start in range(tl.cdiv(K, BLOCK_K) - 1):"),
    "weights of the wrong expert": (
        "w_base = W + expert * (2 * INTER)", "w_base = W + (expert ^ 1) * (2 * INTER)"),
}


@pytest.mark.parametrize("name", MUTATIONS)
def test_broken_kernel_is_caught(name, device, monkeypatch, tmp_path):
    old, new = MUTATIONS[name]
    source = inspect.getsource(kernels)
    assert old in source, "the kernel source changed: update this mutation"
    # Triton compiles a kernel from its source file, so the broken copy is written to one.
    path = tmp_path / "broken_kernels.py"
    path.write_text(source.replace(old, new))
    spec = importlib.util.spec_from_file_location("broken_kernels", path)
    broken = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "broken_kernels", broken)
    spec.loader.exec_module(broken)
    # Small tiles: the tiny test weights then need more than one K block, as Mixtral's do.
    for key in ("MOE_FUSED_GATE_UP_CONFIG", "MOE_FUSED_DOWN_CONFIG"):
        monkeypatch.setenv(key, "32,32,4,0")
    block = moe_block(mixtral_config(), device)
    x, ids, gates = rows_for(block, 24, device)
    expected = STOCK(block.experts, x, ids, gates)

    def run(module):
        out, _ = module.fused_small_moe(x, ids, gates, block.experts.gate_up_proj, block.experts.down_proj, 2)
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
