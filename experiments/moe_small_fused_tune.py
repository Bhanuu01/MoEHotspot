"""Check and tune the fused per-route decode kernels (small-tc-fused, 1-2 tokens) on H200.

Reference: execution="small-tc" (per-route GEMM, separate SwiGLU kernel, index_add
combine). Every candidate launch config must give a bitwise-equal layer output at
every token count. Sweeps the gate_up config (down at its default), then the down
config (gate_up at its best), and writes the best exact pair as shell exports.

Run on a CUDA GPU:  python moe_small_fused_tune.py [--tokens 1,2] [--env-out FILE]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot

import argparse
import csv
import itertools
import os

import torch

from moe_fixed_triton_baseline import fixed_grouped_moe
from moe_grouped_small_check import time_graph

KEYS = ("MOE_SMALL_TC_FUSED_GATE_UP_CONFIG", "MOE_SMALL_TC_FUSED_DOWN_CONFIG")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="1,2")
    parser.add_argument("--trials", type=int, default=20, help="random route draws per token count")
    parser.add_argument("--output-csv", default="small_fused_tune.csv")
    parser.add_argument("--env-out", default="small_fused_best.env")
    args = parser.parse_args()
    torch.manual_seed(0)
    device = "cuda"
    experts, hidden, inter, top_k = 8, 4096, 14336, 2
    w_gate_up = (torch.randn(experts, 2 * inter, hidden, device=device) * 0.02).bfloat16()
    w_down = (torch.randn(experts, hidden, inter, device=device) * 0.02).bfloat16()
    router = torch.randn(experts, hidden, device=device).bfloat16()
    cases = []
    for tokens in (int(t) for t in args.tokens.split(",")):
        for _ in range(args.trials):
            x = torch.randn(tokens, hidden, device=device).bfloat16()
            ids = torch.stack([torch.randperm(experts, device=device)[:top_k] for _ in range(tokens)])
            gates = torch.randn(tokens, top_k, device=device).softmax(-1)  # FP32, as Mixtral's router gives them; BF16 gates take the per-route path, which these checks do not test
            cases.append((tokens, x, ids, gates))
    timed = {}
    for case in cases:  # time the first draw of each token count
        timed.setdefault(case[0], case)
    timed = list(timed.values())

    def run(case, execution):
        _, x, ids, gates = case
        out, _, _, counts = fixed_grouped_moe(
            x, router, w_gate_up[:, :inter], w_gate_up[:, inter:], w_down, top_k=top_k,
            forced_experts=ids, forced_gates=gates, w_gate_up=w_gate_up,
            execution=execution, combine_mode="fp32", activation_mode="bf16-silu",
        )
        return out, counts

    for key in KEYS:
        os.environ[key] = ""  # empty = small-tc configs
    refs = [run(case, "small-tc") for case in cases]
    base = [time_graph(lambda c=case: run(c, "small-tc"), iters=200) for case in timed]
    names = [f"t{c[0]}" for c in timed]
    print("small-tc (unfused) us: " + ", ".join(f"{n} {t:.1f}" for n, t in zip(names, base)), flush=True)
    rows = []

    def evaluate(settings, phase):
        for key in KEYS:
            os.environ[key] = ""  # empty = small-tc configs
        os.environ.update(settings)
        try:
            outs = [run(case, "small-tc-fused") for case in cases]
            exact = all(torch.equal(o, r) for (o, _), (r, _) in zip(outs, refs))
            counts_ok = all(torch.equal(oc, rc) for (_, oc), (_, rc) in zip(outs, refs))
            times = [time_graph(lambda c=case: run(c, "small-tc-fused"), iters=200) for case in timed]
        except Exception as error:
            rows.append({"phase": phase, **settings, "status": type(error).__name__})
            return None
        rows.append({"phase": phase, **settings, "status": "ok", "exact": exact, "counts_ok": counts_ok,
                     **{f"us_{n}": f"{t:.1f}" for n, t in zip(names, times)},
                     "total_us": f"{sum(times):.1f}"})
        return (sum(times), times) if exact and counts_ok else None

    default = evaluate({}, "default")
    print("fused, small-tc configs: " + (", ".join(f"{n} {t:.1f}" for n, t in zip(names, default[1]))
                                         if default else "NOT EXACT"), flush=True)
    grid = [",".join(map(str, c)) for c in
            itertools.product((16, 32, 64, 128), (64, 128, 256), (2, 4), (0, 3, 4))]
    best = (default[0], {}) if default else (None, {})
    for key in KEYS:
        for cfg in grid:
            settings = dict(best[1], **{key: cfg})
            result = evaluate(settings, key)
            if result and (best[0] is None or result[0] < best[0]):
                best = (result[0], settings)
        print(f"after {key}: {best}", flush=True)
    for key in KEYS:
        os.environ[key] = ""  # empty = small-tc configs
    fields = sorted({k for r in rows for k in r})
    with open(args.output_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    ran = [r for r in rows if r.get("status") == "ok"]
    print(f"{sum(1 for r in ran if r['exact'] is True)} exact of {len(ran)} candidates that ran "
          f"({len(rows) - len(ran)} failed to launch)", flush=True)
    best_times = next(r for r in rows if r.get("status") == "ok" and r.get("exact") is True
                      and all(r.get(k, "") == best[1].get(k, "") for k in KEYS)) if best[0] else None
    print(f"BEST exact: {best[1] or 'small-tc configs'} total {best[0]:.1f} us vs unfused {sum(base):.1f} us; "
          + (", ".join(f"{n} {best_times['us_' + n]} us (unfused {b:.1f})" for n, b in zip(names, base))
             if best_times else ""), flush=True)
    with open(args.env_out, "w") as handle:
        for key in KEYS:
            if key in best[1]:
                handle.write(f"export {key}={best[1][key]}\n")
    print(f"Saved {args.output_csv} and {args.env_out}", flush=True)


if __name__ == "__main__":
    main()
