"""Check that the counting route sort equals the all-pairs route sort, and time both.

GPU (default): for routings with 2-512 routes (uniform, skewed, one hot expert, empty experts),
runs route_sort(method="pairs") and route_sort(method="counting") and requires an identical
permutation, counts and offsets, also equal to torch's stable sort. Then times both in CUDA graphs.
--cpu: checks the counting algorithm itself (same arithmetic in torch on the CPU) against a
stable sort, without Triton, so it can run anywhere.
Prints "route sort identical for all cases: True" when every case matches.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, for moehotspot
import argparse
import statistics

import torch

E = 8


def routings(seed=0):
    g = torch.Generator().manual_seed(seed)
    for routes in (2, 3, 4, 8, 16, 31, 32, 64, 96, 128, 129, 192, 255, 256, 384, 512):
        yield routes, "uniform", torch.randint(0, E, (routes,), generator=g)
        p = torch.tensor([0.4, 0.2, 0.15, 0.1, 0.08, 0.05, 0.02, 0.0])
        yield routes, "skewed", torch.multinomial(p, routes, replacement=True, generator=g)
        yield routes, "one-expert", torch.full((routes,), int(torch.randint(0, E, (1,), generator=g)))
        tokens = routes // 2
        if tokens:  # real top-2 shape: two distinct experts per token
            ids = torch.stack([torch.randperm(E, generator=g)[:2] for _ in range(tokens)]).reshape(-1)
            yield ids.numel(), "top2-distinct", ids


def reference(ids):
    order = torch.sort(ids, stable=True).indices.to(torch.int32)
    counts = torch.bincount(ids, minlength=E).to(torch.int32)
    offsets = (torch.cumsum(counts, 0) - counts).to(torch.int32)
    return order, counts, offsets


def counting_cpu(ids):
    """The arithmetic of fused_route_sort_counting_kernel, in torch on the CPU."""
    onehot = (ids[None, :] == torch.arange(E)[:, None]).to(torch.int32)
    counts = onehot.sum(1)
    offsets = torch.cumsum(counts, 0) - counts
    rank = torch.cumsum(onehot, 1)
    pos = (onehot * (rank - 1 + offsets[:, None])).sum(0)
    out = torch.empty(ids.numel(), dtype=torch.int32)
    out[pos] = torch.arange(ids.numel(), dtype=torch.int32)
    return out, counts.to(torch.int32), offsets.to(torch.int32)


def graph_us(fn, iters=500):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for _ in range(5):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            graph.replay()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000 / iters)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    ok_all, n = True, 0
    if args.cpu:
        for routes, kind, ids in routings():
            ref = reference(ids)
            got = counting_cpu(ids)
            ok = all(torch.equal(a, b) for a, b in zip(ref, got))
            ok_all &= ok
            n += 1
            if not ok:
                print("MISMATCH", routes, kind)
        print(f"{n} cases (CPU arithmetic of the counting kernel vs stable sort)")
        print(f"route sort identical for all cases: {ok_all}")
        return
    from moe_fixed_triton_baseline import route_sort
    for routes, kind, ids in routings():
        d = ids.cuda()
        ref = [t.cuda() for t in reference(ids)]
        pairs = route_sort(d, routes, E, method="pairs")
        counting = route_sort(d, routes, E, method="counting")
        auto = route_sort(d, routes, E, method="auto")
        ok = all(torch.equal(a, b) and torch.equal(a, c) and torch.equal(a, x)
                 for a, b, c, x in zip(ref, pairs, counting, auto))
        ok_all &= ok
        n += 1
        if not ok:
            print("MISMATCH", routes, kind)
    torch.cuda.synchronize()
    print(f"{n} cases on the GPU (pairs kernel, counting kernel, auto default, torch stable sort)")
    print(f"route sort identical for all cases: {ok_all}")
    print("| routes | pairs us | counting us |")
    print("|---|---|---|")
    for routes in (2, 32, 64, 96, 128, 192, 256, 512):
        d = torch.randint(0, E, (routes,), device="cuda")
        t_p = graph_us(lambda: route_sort(d, routes, E, method="pairs"))
        t_c = graph_us(lambda: route_sort(d, routes, E, method="counting"))
        print(f"| {routes} | {t_p:.2f} | {t_c:.2f} |", flush=True)


if __name__ == "__main__":
    main()
