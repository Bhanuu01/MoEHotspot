"""The KV caches now live in ``moehotspot/kv_cache.py``; this name keeps every script working."""
import sys

from moehotspot import kv_cache

sys.modules[__name__] = kv_cache
