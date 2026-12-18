import torch
from transformers import MixtralConfig, OlmoeConfig, Qwen3MoeConfig
from transformers.models.mixtral.modeling_mixtral import MixtralSparseMoeBlock
from transformers.models.olmoe.modeling_olmoe import OlmoeSparseMoeBlock
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

TINY = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2,
            vocab_size=97, max_position_embeddings=256)


def mixtral_config(**kwargs):
    return MixtralConfig(**{**TINY, "intermediate_size": 96, "num_local_experts": 8,
                            "num_experts_per_tok": 2, **kwargs})


def qwen_config(**kwargs):
    return Qwen3MoeConfig(**{**TINY, "intermediate_size": 96, "moe_intermediate_size": 48, "head_dim": 8,
                             "num_experts": 32, "num_experts_per_tok": 8, "norm_topk_prob": True, **kwargs})


def olmoe_config(**kwargs):
    """No grouped key/value heads, norms over all heads of q and k, expert weights that do not sum to one."""
    return OlmoeConfig(**{**TINY, "num_key_value_heads": 8, "intermediate_size": 48, "num_experts": 16,
                          "num_experts_per_tok": 8, "norm_topk_prob": False, "pad_token_id": 1,
                          "eos_token_id": None, **kwargs})


def moe_block(config, device):
    """An expert layer whose sums are exact in FP32, so no correct kernel can differ from stock.

    gate/up: small integers times inputs on a 1/256 grid, so partial sums are exact but need
    more bits than BF16 has (the rounding points matter). down: two power-of-two
    weights per output, so there is one addition and its order cannot matter.
    """
    g = torch.Generator().manual_seed(0)
    config._experts_implementation = "grouped_mm"
    block = {MixtralConfig: MixtralSparseMoeBlock, Qwen3MoeConfig: Qwen3MoeSparseMoeBlock,
             OlmoeConfig: OlmoeSparseMoeBlock}[type(config)](config)
    experts = block.experts
    with torch.no_grad():
        block.gate.weight.normal_(std=0.1, generator=g)
        experts.gate_up_proj.copy_(torch.randint(-3, 4, experts.gate_up_proj.shape, generator=g))
        count, hidden, inter = experts.down_proj.shape
        down = torch.zeros(count, hidden, inter)
        for _ in range(2):
            column = torch.randint(0, inter, (count, hidden, 1), generator=g)
            sign = torch.randint(0, 2, (count, hidden, 1), generator=g) * 2.0 - 1
            down.scatter_(2, column, sign * 2.0 ** torch.randint(-3, 3, (count, hidden, 1), generator=g))
        experts.down_proj.copy_(down)
    return block.bfloat16().to(device).eval().requires_grad_(False)


def rows_for(block, rows, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    hidden = block.experts.gate_up_proj.shape[-1]
    x = (torch.randint(-127, 128, (rows, hidden), generator=g) / 256).bfloat16().to(device)
    _, gates, ids = block.gate(x)
    return x, ids, gates


def same_bits(a, b):
    return a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))
