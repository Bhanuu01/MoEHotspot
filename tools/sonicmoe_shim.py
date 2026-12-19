"""Make SonicMoE's compile workers able to import the kernel, so that its autotuner works.

The `kernels` package loads SonicMoE under a generated module name (the "id" in its metadata.json)
that exists only in the loading process. SonicMoE's autotuner compiles its candidates in worker
processes that import the kernel by that name: they died with ModuleNotFoundError, the process pool
broke, and 21-22 of 22 candidates counted as failed (log section 130). This writes a module of that
name whose import loads the same kernel files through `kernels`. The kernel itself is not changed.

    python tools/sonicmoe_shim.py <folder>      # then put <folder> on PYTHONPATH

Needs LOCAL_KERNELS=kernels-community/sonic-moe=<path>:... (tools/sonicmoe_env.sh).
"""
import json
import os
import sys
from pathlib import Path

REPO = "kernels-community/sonic-moe"
SHIM = '''"""Written by tools/sonicmoe_shim.py: loads SonicMoE for its own compile workers."""
import kernels

# `kernels` puts the real module in sys.modules under this file's name; the import returns that one.
kernels.get_kernel("{repo}", revision="ep-support")
'''


def local_kernel(repo, setting):
    """Path of `repo` in a LOCAL_KERNELS value, repo=path:repo=path."""
    for item in setting.split(":"):
        name, _, path = item.partition("=")
        if name == repo and path:
            return Path(path)
    raise SystemExit(f"LOCAL_KERNELS does not name {repo}: {setting!r}")


def kernel_id(path):
    """The generated module name, from the one CUDA build in the local copy."""
    found = sorted(path.glob("build/*/metadata.json"))
    if len(found) != 1:
        raise SystemExit(f"expected one build in {path}, found {[str(f) for f in found]}")
    return json.loads(found[0].read_text())["id"]


def main():
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    name = kernel_id(local_kernel(REPO, os.environ.get("LOCAL_KERNELS", "")))
    (folder / f"{name}.py").write_text(SHIM.format(repo=REPO))
    print(name)


if __name__ == "__main__":
    main()
