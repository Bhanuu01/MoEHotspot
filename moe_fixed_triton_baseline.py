"""The kernels now live in ``moehotspot/kernels.py``; this name keeps every script working."""
import sys

from moehotspot import kernels

if __name__ == "__main__":
    kernels.main()
else:
    sys.modules[__name__] = kernels
