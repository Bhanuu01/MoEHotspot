"""Which matmuls give the same bits on this GPU, and from which shape on do they differ?

Found by step 7 of docs/results_checklist.md: on an A100 every real OLMoE decode call of the expert kernels differs
from stock's grouped_mm, while the tests with tiny weights pass. Compared here, on real weights and normal inputs:

  stock      torch._grouped_mm as one group (what stock's experts use)
  bmm        torch.bmm (stock's other experts implementation), linear: F.linear
  triton     moehotspot's plain matmul kernel with several tiles
  order c    sums of c consecutive products, exact, added in FP32 one after another (a model of the hardware)

Prints, per K and N, the share of BF16 outputs equal to stock's, and the mean error against FP64.

Usage: python tools/diagnostics/other_gpu_matmul.py --model DIR [--json out.json]
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

TILES = [(64, 128, 64, 4), (16, 64, 32, 4), (16, 64, 64, 4), (16, 64, 128, 4), (16, 32, 256, 4), (16, 64, 64, 2), (16, 64, 64, 1)]


def stock(x, w):
    offsets = torch.tensor([x.shape[0]], dtype=torch.int32, device=x.device)
    return torch._grouped_mm(x, w[None].transpose(-2, -1), offs=offsets)


def triton_mm(x, w, tile):
    import triton

    from moehotspot.invariant import linear_kernel
    bm, bn, bk, warps = tile
    out = torch.empty(x.shape[0], w.shape[0], dtype=x.dtype, device=x.device)
    linear_kernel[(triton.cdiv(x.shape[0], bm), triton.cdiv(w.shape[0], bn))](
        x, w, out, x.shape[0], w.shape[0], x.shape[1], bm, bn, bk, num_warps=warps)
    return out


def ordered(x, w, chunk, start=0):
    """FP32 sum over chunks of K, each chunk's own sum exact (FP64)."""
    total = torch.zeros(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    for k in range(start, x.shape[1], chunk):
        total += (x[:, k:k + chunk].double() @ w[:, k:k + chunk].double().T).float()
    return total


def candidates(x, w):
    yield "stock again", stock(x, w)
    yield "bmm", torch.bmm(x[None], w[None].transpose(-2, -1))[0]
    yield "linear", F.linear(x, w)
    for tile in TILES:
        yield f"triton {tile}", triton_mm(x, w, tile)
    if x.shape[1] % 8 == 0:
        for chunk in (8, 16, 32, 64):
            yield f"order {chunk}", ordered(x, w, chunk).to(x.dtype)
        half = x.shape[1] // 2
        yield "order 16, two halves", (ordered(x[:, :half], w[:, :half], 16) + ordered(x[:, half:], w[:, half:], 16)).to(x.dtype)
        yield "order 16, odd and even apart", (ordered(x.unflatten(1, (-1, 16))[:, ::2].flatten(1), w.unflatten(1, (-1, 16))[:, ::2].flatten(1), 16)
                                               + ordered(x.unflatten(1, (-1, 16))[:, 1::2].flatten(1), w.unflatten(1, (-1, 16))[:, 1::2].flatten(1), 16)).to(x.dtype)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--json")
    args = p.parse_args()
    from transformers import AutoModelForCausalLM

    from moehotspot.experts import expert_modules
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True).eval()
    weight = expert_modules(model)[0].gate_up_proj[3].contiguous()  # [2 * intermediate, hidden]
    print(torch.cuda.get_device_name(), torch.__version__, "weight", tuple(weight.shape), flush=True)
    g, rows = torch.Generator(device="cuda").manual_seed(0), []
    shapes = [(k, 1024) for k in (64, 128, 256, 512, 1024, 2048)] + [(2048, n) for n in (64, 128, 256, 512, 2048)]
    for k, n in shapes:
        w = weight[:n, :k].contiguous()
        for m in (1, 8, 16, 64):
            inputs = [(torch.randn(m, k, generator=g, device="cuda") * 0.2).bfloat16() for _ in range(max(1, 64 // m))]
            found = {}
            for x in inputs:
                truth, reference = x.double() @ w.double().T, stock(x, w)
                found.setdefault("stock", []).append((1.0, float((reference.double() - truth).abs().mean())))
                for name, out in candidates(x, w):
                    found.setdefault(name, []).append((float((out == reference).double().mean()), float((out.double() - truth).abs().mean())))
            row = {name: [sum(v[i] for v in values) / len(values) for i in (0, 1)] for name, values in found.items()}
            rows.append({"k": k, "n": n, "rows": m, "found": row})
            print(f"K {k} N {n} rows {m}: " + ", ".join(f"{name} {100 * v[0]:.3f}%" for name, v in row.items() if name != "stock"), flush=True)
    last = rows[-1]["found"]
    print("mean abs error to FP64, last shape:", {name: f"{v[1]:.4e}" for name, v in last.items()})
    if args.json:
        json.dump({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "rows": rows}, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
