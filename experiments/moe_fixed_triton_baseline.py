"""The kernels now live in ``moehotspot/kernels.py``; this name keeps every script working."""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import sys

from moehotspot import kernels

if __name__ == "__main__":
    kernels.main()
else:
    sys.modules[__name__] = kernels
