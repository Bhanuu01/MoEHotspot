"""Bit-exact Triton expert kernels for Hugging Face Transformers MoE models.

    import moehotspot
    moehotspot.patch(model)                 # works with model.generate()
    moehotspot.generate(model, input_ids)   # greedy decoding from a CUDA graph, faster
"""
from .experts import NAME, patch, register, unpatch, unsupported_reason
from .generation import generate

__all__ = ["NAME", "generate", "patch", "register", "unpatch", "unsupported_reason"]
__version__ = "0.1.0"
