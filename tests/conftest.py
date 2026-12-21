"""Without a GPU the tests run the real kernels in Triton's CPU interpreter.

Triton 3.9's interpreter mishandles BF16 in two places, both corrected here for the tests
only: ``dot`` multiplies the raw 16-bit patterns, and FP32 -> BF16 truncates where the GPU
rounds to nearest even. It also runs other matrix code than a GPU, so these tests check
routing, indexing, rounding points and the combine. Equality with stock on real inputs is
checked on the GPU by moehotspot_stress.py (moe_exact_stress.py: Mixtral only).
"""
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
GPU = torch.cuda.is_available()
if not GPU:
    os.environ["TRITON_INTERPRET"] = "1"

pytest.importorskip("triton")


def _fix_interpreter():
    import numpy as np
    import triton.language as tl
    from triton.runtime import interpreter

    builder = interpreter.InterpreterBuilder
    stock_cast, stock_dot = builder.cast_impl, builder.create_dot

    def to_fp32(handle):
        bits = torch.from_numpy(np.ascontiguousarray(handle.data).astype(np.int32).astype(np.int16))
        return bits.view(torch.bfloat16).float().numpy()

    def cast_impl(self, src, dst_type):
        if src.dtype.scalar == tl.float32 and dst_type.scalar == tl.bfloat16:
            rounded = torch.from_numpy(np.array(src.data, dtype=np.float32)).bfloat16()
            data = rounded.view(torch.int16).numpy().view(np.uint16)
            return interpreter.TensorHandle(data.reshape(np.shape(src.data)), tl.bfloat16)
        return stock_cast(self, src, dst_type)

    def create_dot(self, a, b, d, *args):
        if a.dtype.scalar == tl.bfloat16:
            a = interpreter.TensorHandle(to_fp32(a), tl.float32)
            b = interpreter.TensorHandle(to_fp32(b), tl.float32)
        return stock_dot(self, a, b, d, *args)

    builder.cast_impl, builder.create_dot = cast_impl, create_dot


if not GPU:
    _fix_interpreter()


@pytest.fixture
def device():
    return "cuda" if GPU else "cpu"


@pytest.fixture(autouse=True)
def restore_sdpa_attention():
    """kv_cache installs its attention function process-wide; give every test stock's back."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    stock = ALL_ATTENTION_FUNCTIONS["sdpa"]
    yield
    ALL_ATTENTION_FUNCTIONS["sdpa"] = stock
