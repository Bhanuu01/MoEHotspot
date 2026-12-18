"""Bit-exact Triton expert kernels for Hugging Face Transformers MoE models.

    import moehotspot
    moehotspot.patch(model)                 # works with model.generate()
    moehotspot.generate(model, input_ids)   # greedy decoding from a CUDA graph, faster
    moehotspot.patch_invariant(model)       # the same bits in one pass, in decoding and in any batch
"""
from .experts import NAME, patch, register, unpatch, unsupported_reason
from .generation import generate
from .invariant import patch_invariant, unpatch_invariant

__all__ = ["NAME", "generate", "patch", "patch_invariant", "register", "unpatch", "unpatch_invariant",
           "unsupported_reason"]
__version__ = "0.1.0"
