"""Triton execution paths for one MoE layer (developed and tuned on Mixtral shapes).

The route sort, packing and the fused expert kernels are Triton kernels. The earlier paths (grouped GEMM, SIMT
small-M GEMV, Tensor Core small-M projections) and their dispatchers are kept for the benchmarks of the log;
the package uses fused_small_moe and small_tc_fused_moe through moehotspot.experts.

Run on a CUDA GPU:
    python -m moehotspot.kernels --tokens 16 --iterations 20
"""

import argparse
import math
import os
import statistics
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.compiler.compiler import max_shared_mem


@triton.jit
def grouped_mm_kernel(
    X, W, Y,
    Counts, Offsets,
    TileExperts, TileRows,
    N: tl.constexpr, K: tl.constexpr, TOTAL_ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Compute variable-M GEMMs, one expert per group, on a fixed tile shape."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    expert = tl.load(TileExperts + pid_m)
    tile_m = tl.load(TileRows + pid_m)
    count = tl.load(Counts + expert)
    row_start = tl.load(Offsets + expert)

    rows_local = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = row_start + rows_local
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_block in range(tl.cdiv(K, BLOCK_K)):
        k = k_block * BLOCK_K + ks
        a = tl.load(
            X + rows[:, None] * K + k[None, :],
            mask=(rows_local[:, None] < count) & (k[None, :] < K),
            other=0,
        )
        b = tl.load(
            W + expert * N * K + k[:, None] + cols[None, :] * K,
            mask=(k[:, None] < K) & (cols[None, :] < N),
            other=0,
        )
        acc += tl.dot(a, b)

    tl.store(
        Y + rows[:, None] * N + cols[None, :],
        acc,
        mask=(rows_local[:, None] < count) & (cols[None, :] < N),
    )


@triton.jit
def small_m_gemv_kernel(
    X, W, Y, TokenIds, ExpertIds,
    N: tl.constexpr, K: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Compute one routed row per program using a SIMT reduction.

    This is an experimental small-M path: unlike grouped_mm_kernel, it does
    not pad the routed-token dimension to a matrix tile. Each program computes
    one token/expert row and one output-feature tile. It may lose at larger M
    because it gives up matrix-multiply tile reuse and Tensor Core execution.
    """
    route = tl.program_id(0)
    pid_n = tl.program_id(1)
    token = tl.load(TokenIds + route)
    expert = tl.load(ExpertIds + route)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k_start in range(tl.cdiv(K, BLOCK_K)):
        k = k_start * BLOCK_K + ks
        x = tl.load(X + token * K + k, mask=k < K, other=0).to(tl.float32)
        w = tl.load(
            W + expert * N * K + cols[:, None] * K + k[None, :],
            mask=(cols[:, None] < N) & (k[None, :] < K),
            other=0,
        ).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)

    tl.store(Y + route * N + cols, acc, mask=cols < N)


@triton.jit
def swiglu_kernel(Z, H, TOTAL_ROWS: tl.constexpr, INTERMEDIATE: tl.constexpr,
                  BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = TOTAL_ROWS * INTERMEDIATE
    mask = idx < total
    row = idx // INTERMEDIATE
    col = idx % INTERMEDIATE
    gate = tl.load(Z + row * (2 * INTERMEDIATE) + col, mask=mask, other=0).to(tl.float32)
    up = tl.load(
        Z + row * (2 * INTERMEDIATE) + INTERMEDIATE + col,
        mask=mask,
        other=0,
    ).to(tl.float32)
    value = gate * tl.sigmoid(gate) * up
    tl.store(H + idx, value, mask=mask)


@triton.jit
def swiglu_kernel_bf16_silu_round(
    Z, H, TOTAL_ROWS: tl.constexpr, INTERMEDIATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """SwiGLU variant that rounds SiLU to BF16 before multiplying by up."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = TOTAL_ROWS * INTERMEDIATE
    mask = idx < total
    row = idx // INTERMEDIATE
    col = idx % INTERMEDIATE
    gate = tl.load(
        Z + row * (2 * INTERMEDIATE) + col, mask=mask, other=0
    ).to(tl.float32)
    up = tl.load(
        Z + row * (2 * INTERMEDIATE) + INTERMEDIATE + col,
        mask=mask,
        other=0,
    ).to(tl.float32)
    silu_bf16 = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    value = silu_bf16 * up
    tl.store(H + idx, value, mask=mask)


@triton.jit
def _lower_bound_expert(ExpertIds, target, TOTAL_ROUTES: tl.constexpr):
    """Find the first sorted route whose expert ID is at least target."""
    lo = 0
    hi = TOTAL_ROUTES
    while lo < hi:
        mid = (lo + hi) // 2
        value = tl.load(ExpertIds + mid)
        if value < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@triton.jit
def _expert_pack_metadata_kernel(
    ExpertIds,
    Counts,
    Offsets,
    RouteStarts,
    TileExperts,
    TileRows,
    TOTAL_ROUTES: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    MAX_TILES: tl.constexpr,
):
    """Build padded expert segments and grouped-GEMM tile metadata."""
    expert = tl.program_id(0)
    route_start = _lower_bound_expert(ExpertIds, expert, TOTAL_ROUTES)
    route_end = _lower_bound_expert(ExpertIds, expert + 1, TOTAL_ROUTES)
    count = route_end - route_start

    offset = 0
    for previous in tl.static_range(0, NUM_EXPERTS):
        if previous < expert:
            previous_start = _lower_bound_expert(
                ExpertIds, previous, TOTAL_ROUTES
            )
            previous_end = _lower_bound_expert(
                ExpertIds, previous + 1, TOTAL_ROUTES
            )
            previous_count = previous_end - previous_start
            offset += tl.cdiv(previous_count, BLOCK_M) * BLOCK_M

    tl.store(Counts + expert, count)
    tl.store(Offsets + expert, offset)
    tl.store(RouteStarts + expert, route_start)

    tile_base = offset // BLOCK_M
    expert_tiles = tl.cdiv(count, BLOCK_M)
    if expert == NUM_EXPERTS - 1:
        # The launch grid uses a safe upper bound. Fill unused tail tiles with
        # masked rows for the final expert so every metadata read is defined.
        for tile_idx in range(0, MAX_TILES - tile_base):
            tile_row = tl.minimum(tile_idx, expert_tiles)
            tl.store(TileExperts + tile_base + tile_idx, expert)
            tl.store(TileRows + tile_base + tile_idx, tile_row)
    else:
        for tile_idx in range(0, expert_tiles):
            tl.store(TileExperts + tile_base + tile_idx, expert)
            tl.store(TileRows + tile_base + tile_idx, tile_idx)


@triton.jit
def _expert_pack_rows_kernel(
    X,
    TokenIds,
    ExpertIds,
    Counts,
    Offsets,
    RouteStarts,
    PackedX,
    ValidPositions,
    HIDDEN: tl.constexpr,
    X_ROW_STRIDE: tl.constexpr,
    X_HIDDEN_STRIDE: tl.constexpr,
    TOTAL_ROUTES: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
):
    """Copy sorted routed rows directly into padded expert segments."""
    route = tl.program_id(0) * BLOCK_ROUTES + tl.arange(0, BLOCK_ROUTES)
    pid_h = tl.program_id(1)
    route_mask = route < TOTAL_ROUTES
    token = tl.load(TokenIds + route, mask=route_mask, other=0).to(tl.int32)
    expert = tl.load(ExpertIds + route, mask=route_mask, other=0).to(tl.int32)
    route_start = tl.load(RouteStarts + expert)
    offset = tl.load(Offsets + expert)
    count = tl.load(Counts + expert)
    destination = offset + route - route_start

    h = pid_h * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
    values = tl.load(
        X + token[:, None] * X_ROW_STRIDE + h[None, :] * X_HIDDEN_STRIDE,
        mask=route_mask[:, None] & (h[None, :] < HIDDEN),
        other=0,
    )
    tl.store(
        PackedX + destination[:, None] * HIDDEN + h[None, :],
        values,
        mask=route_mask[:, None]
        & (h[None, :] < HIDDEN)
        & ((route - route_start) < count)[:, None],
    )
    if pid_h == 0:
        tl.store(
            ValidPositions + route,
            destination.to(tl.int64),
            mask=route_mask,
        )


def _pack_expert_tiles(x, token_ids, packed_gates, packed_experts,
                       num_experts, block_m, packing="padded"):
    """Pack expert rows into padded or compact per-expert segments.

    ``padded`` reserves an integral number of BLOCK_M rows for each expert.
    ``padded-vectorized`` builds this layout with PyTorch GPU tensor operations.
    ``padded-fused`` builds padded metadata and copies routed rows with two
    Triton launches, avoiding the many small PyTorch operations in the
    vectorized path. ``compact`` stores only routed rows. All layouts use the
    same grouped GEMM kernel.
    """
    if packing not in ("padded", "padded-vectorized", "padded-fused", "compact"):
        raise ValueError(f"Unsupported packing mode: {packing}")
    if packing == "padded-vectorized":
        # Keep counts, offsets, and route placement on the GPU. The previous
        # padded path copied counts to the CPU and built each expert segment
        # with Python loops and per-expert indexed assignments.
        counts = torch.zeros(num_experts, device=x.device, dtype=torch.int32)
        counts.scatter_add_(
            0,
            packed_experts.to(torch.long),
            torch.ones_like(packed_experts, dtype=torch.int32),
        )
        padded_counts = ((counts + block_m - 1) // block_m) * block_m
        offsets = padded_counts.cumsum(0) - padded_counts
        total_routes = token_ids.numel()
        max_padded_rows = total_routes + (block_m - 1) * num_experts
        packed_x = torch.empty(
            (max_padded_rows, x.shape[1]), device=x.device, dtype=x.dtype
        )

        route_starts = counts.cumsum(0) - counts
        local_positions = torch.arange(
            total_routes, device=x.device, dtype=torch.int32
        ) - route_starts[packed_experts.to(torch.long)]
        packed_positions = (
            offsets[packed_experts.to(torch.long)] + local_positions
        ).to(torch.long)
        packed_x[packed_positions] = x[token_ids]

        tile_counts = padded_counts // block_m
        tile_ends = tile_counts.cumsum(0)
        max_tiles = triton.cdiv(total_routes, block_m) + num_experts - 1
        tile_ids = torch.arange(max_tiles, device=x.device, dtype=torch.int32)
        tile_experts = (tile_ids[:, None] >= tile_ends[None, :]).sum(dim=1)
        tile_experts = tile_experts.clamp(max=num_experts - 1).to(torch.int32)
        tile_starts = tile_ends - tile_counts
        tile_rows = tile_ids - tile_starts[tile_experts.to(torch.long)]
        return (
            packed_x,
            counts,
            offsets.to(torch.int32),
            tile_experts,
            tile_rows.to(torch.int32),
            packed_positions,
            packed_gates,
        )

    if packing == "padded-fused":
        total_routes = token_ids.numel()
        hidden = x.shape[1]
        max_padded_rows = total_routes + (block_m - 1) * num_experts
        max_tiles = triton.cdiv(total_routes, block_m) + num_experts - 1
        counts = torch.empty(num_experts, device=x.device, dtype=torch.int32)
        offsets = torch.empty(num_experts, device=x.device, dtype=torch.int32)
        route_starts = torch.empty(
            num_experts, device=x.device, dtype=torch.int32
        )
        tile_experts = torch.empty(
            max_tiles, device=x.device, dtype=torch.int32
        )
        tile_rows = torch.empty(max_tiles, device=x.device, dtype=torch.int32)
        packed_x = torch.empty(
            (max_padded_rows, hidden), device=x.device, dtype=x.dtype
        )
        valid_positions = torch.empty(
            total_routes, device=x.device, dtype=torch.long
        )

        _expert_pack_metadata_kernel[(num_experts,)](
            packed_experts,
            counts,
            offsets,
            route_starts,
            tile_experts,
            tile_rows,
            total_routes,
            num_experts,
            block_m,
            max_tiles,
            num_warps=1,
        )
        block_routes = 4
        _expert_pack_rows_kernel[
            (triton.cdiv(total_routes, block_routes), triton.cdiv(hidden, 256))
        ](
            x,
            token_ids,
            packed_experts,
            counts,
            offsets,
            route_starts,
            packed_x,
            valid_positions,
            hidden,
            x.stride(0),
            x.stride(1),
            total_routes,
            block_routes,
            256,
            num_warps=4,
        )
        return (
            packed_x,
            counts,
            offsets,
            tile_experts,
            tile_rows,
            valid_positions,
            packed_gates,
        )

    counts = torch.bincount(packed_experts, minlength=num_experts).to(torch.int32)
    counts_list = counts.detach().cpu().tolist()

    if packing == "padded":
        stored_counts = [triton.cdiv(count, block_m) * block_m for count in counts_list]
    else:
        stored_counts = counts_list
    offsets_list = [0]
    for stored_count in stored_counts[:-1]:
        offsets_list.append(offsets_list[-1] + stored_count)
    total_stored_rows = sum(stored_counts)

    packed_x = torch.zeros(
        (total_stored_rows, x.shape[1]), device=x.device, dtype=x.dtype
    )
    padded_offsets = torch.tensor(
        offsets_list, device=x.device, dtype=torch.int32
    )
    tile_experts = []
    tile_rows = []
    valid_positions = []
    gates_parts = []

    cursor = 0
    for expert, count in enumerate(counts_list):
        segment_start = offsets_list[expert]
        stored_count = stored_counts[expert]
        if count:
            packed_x[segment_start:segment_start + count] = x[
                token_ids[cursor:cursor + count]
            ]
            valid_positions.extend(range(segment_start, segment_start + count))
            gates_parts.append(packed_gates[cursor:cursor + count])
            cursor += count
        tile_experts.extend([expert] * triton.cdiv(count, block_m))
        tile_rows.extend(range(triton.cdiv(count, block_m)))

    if not tile_experts:
        raise RuntimeError("No routed token assignments to process")
    return (
        packed_x,
        counts,
        padded_offsets,
        torch.tensor(tile_experts, device=x.device, dtype=torch.int32),
        torch.tensor(tile_rows, device=x.device, dtype=torch.int32),
        torch.tensor(valid_positions, device=x.device, dtype=torch.long),
        torch.cat(gates_parts),
    )


def grouped_mm(x, weights, counts, offsets, tile_experts, tile_rows,
               block_m=16, block_n=64, block_k=64, num_warps=4):
    """Grouped X @ W[e].T for packed rows, with W shaped [E, N, K]."""
    total_rows, k = x.shape
    experts, n, weight_k = weights.shape
    assert k == weight_k
    y = torch.empty((total_rows, n), device=x.device, dtype=x.dtype)
    grid = (tile_experts.numel(), triton.cdiv(n, block_n))
    grouped_mm_kernel[grid](
        x, weights, y,
        counts, offsets,
        tile_experts, tile_rows,
        n, k, total_rows,
        block_m, block_n, block_k,
        num_warps=num_warps,
    )
    return y


def small_m_gemv(x, weights, token_ids, expert_ids, block_n=32, block_k=128):
    """Run the experimental one-routed-row-per-program SIMT GEMV kernel."""
    routes = token_ids.numel()
    experts, n, k = weights.shape
    y = torch.empty((routes, n), device=x.device, dtype=x.dtype)
    grid = (routes, triton.cdiv(n, block_n))
    small_m_gemv_kernel[grid](
        x, weights, y, token_ids, expert_ids,
        n, k, block_n, block_k,
        num_warps=4,
    )
    return y


@triton.jit
def small_m_tc_kernel(
    X, W, Y, TokenIds, ExpertIds,
    N: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Tensor Core projection for one routed row, padded to grouped-MM M."""
    route = tl.program_id(0)
    pid_n = tl.program_id(1)
    token = tl.load(TokenIds + route)
    expert = tl.load(ExpertIds + route)
    rows = tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(tl.cdiv(K, BLOCK_K)):
        k = k_start * BLOCK_K + ks
        a = tl.load(
            X + (token + rows[:, None]) * K + k[None, :],
            mask=(rows[:, None] == 0) & (k[None, :] < K),
            other=0,
        )
        b = tl.load(
            W + expert * N * K + k[:, None] + cols[None, :] * K,
            mask=(k[:, None] < K) & (cols[None, :] < N),
            other=0,
        )
        acc += tl.dot(a, b)

    # Only row zero contains nonzero input; summing M selects that output row.
    result = tl.sum(acc, axis=0)
    tl.store(Y + route * N + cols, result, mask=cols < N)


# Decode-kernel launch configs (BLOCK_N, BLOCK_K, warps, stages; stages 0 =
# Triton default), from the Section 89 H200 sweep. Every swept config was
# bitwise equal to the original (64, 64, 4 warps) launch on Mixtral shapes.
# Override with MOE_SMALL_TC_CONFIG / MOE_GROUPED_SMALL_CONFIG="n,k,warps,stages";
# "64,64,4,0" restores the original launch.
SMALL_M_CONFIGS = {
    "small-tc": (32, 128, 2, 0),
    "grouped-small": (128, 128, 2, 4),
}


def _small_m_config(kernel):
    env = "MOE_SMALL_TC_CONFIG" if kernel == "small-tc" else "MOE_GROUPED_SMALL_CONFIG"
    text = os.environ.get(env, "")
    block_n, block_k, warps, stages = (
        (int(v) for v in text.split(",")) if text else SMALL_M_CONFIGS[kernel]
    )
    return block_n, block_k, warps, (stages or None)


FUSED_SHARED_BUDGET = 200 * 1024  # bytes; H200 limit is 227 KiB per block


def _shared_budget(device):
    """Shared memory the tiles of one program may use: the H200's setting, or a smaller GPU's limit (L40S: 99 KiB)."""
    if device.type != "cuda":
        return FUSED_SHARED_BUDGET
    return min(FUSED_SHARED_BUDGET, max_shared_mem(torch.cuda.current_device() if device.index is None else device.index))


def _fit_stages(stages, tile_elements, x):
    """Fewest pipeline-stage reductions that keep the tiles (BF16 elements per stage) within shared memory.

    Stage count only changes prefetch depth, not the K accumulation order, so the
    result stays bit-identical (verified by the bitwise gates)."""
    fitted, budget = stages or 3, _shared_budget(x.device)
    while fitted > 1 and fitted * tile_elements * x.element_size() > budget:
        fitted -= 1
    return stages if fitted == (stages or 3) else fitted


def _launch_options(num_warps, num_stages):
    options = {"num_warps": num_warps}
    if num_stages:
        options["num_stages"] = num_stages
    return options


def small_m_tc(x, weights, token_ids, expert_ids,
               block_m=16, block_n=None, block_k=None, num_warps=None, num_stages=None):
    """Tensor Core small-M path using the same dot tile as grouped_mm."""
    cfg_n, cfg_k, cfg_w, cfg_s = _small_m_config("small-tc")
    block_n = block_n or cfg_n
    block_k = block_k or cfg_k
    num_warps = num_warps or cfg_w
    num_stages = _fit_stages(num_stages if num_stages is not None else cfg_s, block_m * block_k + block_k * block_n, x)
    routes = token_ids.numel()
    experts, n, k = weights.shape
    y = torch.empty((routes, n), device=x.device, dtype=x.dtype)
    grid = (routes, triton.cdiv(n, block_n))
    small_m_tc_kernel[grid](
        x, weights, y, token_ids, expert_ids,
        n, k, block_m, block_n, block_k,
        **_launch_options(num_warps, num_stages),
    )
    return y


@triton.jit
def grouped_small_kernel(
    X, W, Y, TokenIds, SortedRoutes, Counts, Offsets,
    N: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Tensor Core projection for all routes of one expert per program.

    Routes are sorted by expert on the GPU. Program (expert, n-tile) gathers
    up to BLOCK_M of that expert's routed rows and runs the same K loop and
    dot tile as small_m_tc_kernel, so each expert weight tile is read once per
    call instead of once per routed row. Experts with no routes exit at once.
    Output rows are written back in the original route order.
    """
    expert = tl.program_id(0)
    pid_n = tl.program_id(1)
    count = tl.load(Counts + expert)
    if count == 0:
        return
    start = tl.load(Offsets + expert)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    for m_start in range(0, count, BLOCK_M):
        local = m_start + tl.arange(0, BLOCK_M)
        valid = local < count
        route = tl.load(SortedRoutes + start + local, mask=valid, other=0)
        token = tl.load(TokenIds + route, mask=valid, other=0)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(tl.cdiv(K, BLOCK_K)):
            k = k_start * BLOCK_K + ks
            a = tl.load(
                X + token[:, None] * K + k[None, :],
                mask=valid[:, None] & (k[None, :] < K),
                other=0,
            )
            b = tl.load(
                W + expert * N * K + k[:, None] + cols[None, :] * K,
                mask=(k[:, None] < K) & (cols[None, :] < N),
                other=0,
            )
            acc += tl.dot(a, b)
        tl.store(
            Y + route[:, None] * N + cols[None, :],
            acc,
            mask=valid[:, None] & (cols[None, :] < N),
        )


def expert_route_order(expert_ids, experts):
    """Sync-free sort of routes by expert: (sorted route ids, counts, offsets)."""
    sorted_routes = expert_ids.argsort(stable=True).to(torch.int32)
    counts = torch.zeros(experts, device=expert_ids.device, dtype=torch.int32)
    counts.scatter_add_(
        0,
        expert_ids.to(torch.long),
        torch.ones_like(expert_ids, dtype=torch.int32),
    )
    offsets = (torch.cumsum(counts, 0) - counts).to(torch.int32)
    return sorted_routes, counts, offsets


def grouped_small(x, weights, token_ids, route_order,
                  block_m=16, block_n=None, block_k=None, num_warps=None, num_stages=None):
    """Expert-grouped small-M path; same output layout as small_m_tc."""
    cfg_n, cfg_k, cfg_w, cfg_s = _small_m_config("grouped-small")
    block_n = block_n or cfg_n
    block_k = block_k or cfg_k
    num_warps = num_warps or cfg_w
    num_stages = _fit_stages(num_stages if num_stages is not None else cfg_s, block_m * block_k + block_k * block_n, x)
    sorted_routes, counts, offsets = route_order
    routes = token_ids.numel()
    experts, n, k = weights.shape
    y = torch.empty((routes, n), device=x.device, dtype=x.dtype)
    grid = (experts, triton.cdiv(n, block_n))
    grouped_small_kernel[grid](
        x, weights, y, token_ids, sorted_routes, counts, offsets,
        n, k, block_m, block_n, block_k,
        **_launch_options(num_warps, num_stages),
    )
    return y


SMALL_TC_MAX_ROWS = 2


@triton.jit
def small_tc_gate_up_swiglu_kernel(
    X, W, H, ExpertIds, Counts,
    INTER: tl.constexpr, K: tl.constexpr, TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """small_m_tc_kernel for the gate and up rows of one route, with the SwiGLU epilogue.

    Same padded dot tile and K loop as small_m_tc_kernel (only row 0 is nonzero),
    the gate and up results are rounded to BF16 exactly as the stored gate_up tensor
    was, then the bf16-silu SwiGLU of swiglu_kernel_bf16_silu_round is applied and
    stored to H in BF16. Program (route, 0) also counts the route for its expert.
    """
    route = tl.program_id(0)
    pid_n = tl.program_id(1)
    token = route // TOP_K
    expert = tl.load(ExpertIds + route)
    if pid_n == 0:
        tl.atomic_add(Counts + expert, 1)
    rows = tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    col_ok = cols < INTER
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(tl.cdiv(K, BLOCK_K)):
        k = k_start * BLOCK_K + ks
        a = tl.load(
            X + (token + rows[:, None]) * K + k[None, :],
            mask=(rows[:, None] == 0) & (k[None, :] < K),
            other=0,
        )
        w_base = W + expert * (2 * INTER) * K + k[:, None]
        bg = tl.load(w_base + cols[None, :] * K, mask=(k[:, None] < K) & col_ok[None, :], other=0)
        bu = tl.load(w_base + (INTER + cols[None, :]) * K,
                     mask=(k[:, None] < K) & col_ok[None, :], other=0)
        acc_g += tl.dot(a, bg)
        acc_u += tl.dot(a, bu)
    gate = tl.sum(acc_g, axis=0).to(tl.bfloat16).to(tl.float32)
    up = tl.sum(acc_u, axis=0).to(tl.bfloat16).to(tl.float32)
    silu_bf16 = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    tl.store(H + route * INTER + cols, silu_bf16 * up, mask=col_ok)


@triton.jit
def small_tc_down_combine_kernel(
    Hbuf, W, Out, Gates, ExpertIds,
    N: tl.constexpr, K: tl.constexpr, TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """small_m_tc_kernel for the down projection of one route, with the FP32 combine.

    The BF16-rounded route output is scaled by the FP32 gate and atomically added
    into the zeroed FP32 output; with top-2 each element gets two additions onto 0,
    which is order independent (see fused_down_combine_kernel).
    """
    route = tl.program_id(0)
    pid_n = tl.program_id(1)
    token = route // TOP_K
    expert = tl.load(ExpertIds + route)
    gate = tl.load(Gates + route).to(tl.float32)
    rows = tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(tl.cdiv(K, BLOCK_K)):
        k = k_start * BLOCK_K + ks
        a = tl.load(
            Hbuf + (route + rows[:, None]) * K + k[None, :],
            mask=(rows[:, None] == 0) & (k[None, :] < K),
            other=0,
        )
        b = tl.load(
            W + expert * N * K + k[:, None] + cols[None, :] * K,
            mask=(k[:, None] < K) & (cols[None, :] < N),
            other=0,
        )
        acc += tl.dot(a, b)
    y = tl.sum(acc, axis=0).to(tl.bfloat16).to(tl.float32) * gate
    tl.atomic_add(Out + token * N + cols, y, mask=cols < N)


# Best exact launch configs of the section 105 H200 sweep (job 26393975; all 139
# candidates that launched were bitwise equal to execution="small-tc").
SMALL_TC_FUSED_CONFIGS = {"gate_up": "32,256,2,3", "down": "64,128,4,4"}


def _small_fused_config(stage):
    """MOE_SMALL_TC_FUSED_{GATE_UP,DOWN}_CONFIG, else the section 105 tuned config;
    an empty value means the small-tc config."""
    text = os.environ.get(f"MOE_SMALL_TC_FUSED_{stage.upper()}_CONFIG",
                          SMALL_TC_FUSED_CONFIGS[stage])
    if not text:
        return _small_m_config("small-tc")
    block_n, block_k, warps, stages = (int(v) for v in text.split(","))
    return block_n, block_k, warps, (stages or None)


def small_tc_fused_moe(x, top_experts, gates, w_gate_up, w_down, top_k):
    """Per-route decode MoE (1-2 tokens) in four launches: two zero-fills, gate+up+SwiGLU,
    down+combine. Bit-exact with execution="small-tc" (bf16-silu, fp32 combine) by
    construction; returns the FP32 combined output and per-expert route counts."""
    tokens, hidden = x.shape
    experts, two_inter, k = w_gate_up.shape
    check_weight_offsets(w_gate_up, w_down)
    if not atomic_combine_is_exact(top_k, gates):
        raise ValueError("small-tc-fused needs at most top-2 routing with FP32 gates")
    inter = two_inter // 2
    routes = tokens * top_k
    expert_ids = top_experts.reshape(-1)
    route_gates = gates.reshape(-1)
    counts = torch.zeros(experts, device=x.device, dtype=torch.int32)
    out = torch.zeros((tokens, hidden), device=x.device, dtype=torch.float32)
    h = torch.empty((routes, inter), device=x.device, dtype=x.dtype)
    bn, bk, warps, stages = _small_fused_config("gate_up")
    stages = _fit_stages(stages, 16 * bk + 2 * bk * bn, x)
    small_tc_gate_up_swiglu_kernel[(routes, triton.cdiv(inter, bn))](
        x, w_gate_up, h, expert_ids, counts, inter, k, top_k, 16, bn, bk,
        **_launch_options(warps, stages),
    )
    bn, bk, warps, stages = _small_fused_config("down")
    stages = _fit_stages(stages, 16 * bk + bk * bn, x)
    small_tc_down_combine_kernel[(routes, triton.cdiv(hidden, bn))](
        h, w_down, out, route_gates, expert_ids, hidden, inter, top_k, 16, bn, bk,
        **_launch_options(warps, stages),
    )
    return out, counts


@triton.jit
def fused_route_sort_kernel(
    ExpertIds, SortedRoutes, Counts, Offsets,
    ROUTES: tl.constexpr, RB: tl.constexpr, E: tl.constexpr, EB: tl.constexpr,
):
    """One-program stable sort of <=RB routes by expert, with counts and offsets.

    Replaces argsort + scatter_add + cumsum (several launches) for decode-sized
    calls. Position of route r = (#routes with smaller expert) + (#earlier
    routes with the same expert), which is exactly a stable sort.
    """
    r = tl.arange(0, RB)
    valid = r < ROUTES
    ids = tl.load(ExpertIds + r, mask=valid, other=E).to(tl.int32)
    same = (ids[:, None] == ids[None, :]) & (r[None, :] < r[:, None])
    smaller = (ids[None, :] < ids[:, None]) & valid[None, :]
    pos = tl.sum(same.to(tl.int32), axis=1) + tl.sum(smaller.to(tl.int32), axis=1)
    tl.store(SortedRoutes + pos, r.to(tl.int32), mask=valid)
    e = tl.arange(0, EB)  # EB: E rounded up to a power of two (tl.arange needs one)
    counts = tl.sum(((ids[None, :] == e[:, None]) & valid[None, :]).to(tl.int32), axis=1)
    offsets = tl.sum(((ids[None, :] < e[:, None]) & valid[None, :]).to(tl.int32), axis=1)
    tl.store(Counts + e, counts, mask=e < E)
    tl.store(Offsets + e, offsets, mask=e < E)


@triton.jit
def fused_route_sort_counting_kernel(
    ExpertIds, SortedRoutes, Counts, Offsets,
    ROUTES: tl.constexpr, RB: tl.constexpr, E: tl.constexpr, EB: tl.constexpr,
):
    """Same stable sort as fused_route_sort_kernel in O(E * RB) work instead of O(RB^2).

    Position of route r = offsets[expert_r] + (#earlier routes with the same expert).
    The second term is an inclusive prefix count over a [E, RB] one-hot matrix minus one.
    A stable sort of integer keys has one result, so the permutation, counts and offsets
    are identical to the all-pairs kernel (checked by moe_route_sort_check.py).
    Section 115: the all-pairs kernel took 75-94 us at 192-256 routes.
    """
    r = tl.arange(0, RB)
    valid = r < ROUTES
    ids = tl.load(ExpertIds + r, mask=valid, other=E).to(tl.int32)
    e = tl.arange(0, EB)  # EB: E rounded up to a power of two; rows e >= E are all zero
    onehot = ((ids[None, :] == e[:, None]) & valid[None, :]).to(tl.int32)  # [EB, RB]
    counts = tl.sum(onehot, axis=1)
    offsets = tl.cumsum(counts, axis=0) - counts
    rank = tl.cumsum(onehot, axis=1)  # inclusive, per expert
    pos = tl.sum(onehot * (rank - 1 + offsets[:, None]), axis=0)
    tl.store(SortedRoutes + pos, r.to(tl.int32), mask=valid)
    tl.store(Counts + e, counts, mask=e < E)
    tl.store(Offsets + e, offsets, mask=e < E)


ROUTE_SORT_COUNTING_MIN_ROUTES = 128  # "auto": counting sort above 128 routes (> 64 rows)


def route_sort(expert_ids, routes, experts, method=None):
    """Stable sort of routes by expert: (sorted_routes, counts, offsets), one launch.

    method: "pairs" (all-pairs comparison, the section 94-112 kernel), "counting"
    (O(E * routes), section 116) or "auto" (default since section 121): counting above
    ROUTE_SORT_COUNTING_MIN_ROUTES routes (more than 64 rows at top-2), pairs at or below it,
    where the two cost the same (section 116). Both give the one stable order, so the choice
    never changes a bit (sections 116, 119). Override with MOE_ROUTE_SORT=pairs|counting|auto.
    """
    method = method or os.environ.get("MOE_ROUTE_SORT", "auto")
    if method == "auto":
        method = "counting" if routes > ROUTE_SORT_COUNTING_MIN_ROUTES else "pairs"
    sorted_routes = torch.empty(routes, device=expert_ids.device, dtype=torch.int32)
    counts = torch.empty(experts, device=expert_ids.device, dtype=torch.int32)
    offsets = torch.empty(experts, device=expert_ids.device, dtype=torch.int32)
    route_block = max(16, triton.next_power_of_2(routes))
    if method == "counting":
        fused_route_sort_counting_kernel[(1,)](
            expert_ids, sorted_routes, counts, offsets, routes, route_block, experts,
            triton.next_power_of_2(experts),
            num_warps=1 if route_block <= 64 else 4,
        )
    elif method == "pairs":
        fused_route_sort_kernel[(1,)](
            expert_ids, sorted_routes, counts, offsets, routes, route_block, experts,
            triton.next_power_of_2(experts),
            num_warps=1 if route_block <= 64 else 4,
        )
    else:
        raise ValueError(f"MOE_ROUTE_SORT must be pairs, counting or auto, got {method!r}")
    return sorted_routes, counts, offsets


@triton.jit
def _fused_tile(Counts, Offsets, BLOCK_M: tl.constexpr, E: tl.constexpr, TILE_GRID: tl.constexpr):
    """Rows this program handles: (expert, start, count, m_lo, m_hi).

    TILE_GRID=False: program axis 0 is the expert and the program loops over all of
    its row tiles. TILE_GRID=True: axis 0 enumerates row tiles of all experts in
    expert order (tiles of expert e are ceil(count_e / BLOCK_M)), so each program
    does one tile and tall batches get more parallel programs. Either way each
    output element sees the same K loop, so results are bit-identical.
    """
    pid = tl.program_id(0)
    if TILE_GRID:
        expert = -1
        m_lo = 0
        seen = 0
        for e in tl.static_range(E):
            c = tl.load(Counts + e)
            nt = (c + BLOCK_M - 1) // BLOCK_M
            hit = (pid >= seen) & (pid < seen + nt)
            expert = tl.where(hit, e, expert)
            m_lo = tl.where(hit, (pid - seen) * BLOCK_M, m_lo)
            seen += nt
        safe = tl.maximum(expert, 0)
        count = tl.where(expert >= 0, tl.load(Counts + safe), 0)
        start = tl.load(Offsets + safe)
        m_hi = tl.minimum(m_lo + BLOCK_M, count)
        return safe, start, count, m_lo, m_hi
    count = tl.load(Counts + pid)
    start = tl.load(Offsets + pid)
    return pid, start, count, 0, count


@triton.jit
def fused_gate_up_swiglu_kernel(
    X, W, H, SortedRoutes, Counts, Offsets,
    INTER: tl.constexpr, K: tl.constexpr, TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    E: tl.constexpr = 8, TILE_GRID: tl.constexpr = False,
):
    """Expert-grouped gate+up projection with the bf16-silu SwiGLU in the epilogue.

    Computes the gate rows [cols] and up rows [INTER + cols] of W[expert] with
    the same dot tile and K order as grouped_small_kernel, rounds each to BF16
    exactly as storing the gate_up tensor did, then applies the same SwiGLU
    arithmetic as swiglu_kernel_bf16_silu_round. Only H is written.
    """
    expert, start, count, m_lo, m_hi = _fused_tile(Counts, Offsets, BLOCK_M, E, TILE_GRID)
    if m_hi <= m_lo:
        return
    pid_n = tl.program_id(1)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    col_ok = cols < INTER
    for m_start in range(m_lo, m_hi, BLOCK_M):
        local = m_start + tl.arange(0, BLOCK_M)
        valid = local < count
        route = tl.load(SortedRoutes + start + local, mask=valid, other=0)
        token = route // TOP_K
        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(tl.cdiv(K, BLOCK_K)):
            k = k_start * BLOCK_K + ks
            a = tl.load(
                X + token[:, None] * K + k[None, :],
                mask=valid[:, None] & (k[None, :] < K),
                other=0,
            )
            w_base = W + expert * (2 * INTER) * K + k[:, None]
            bg = tl.load(w_base + cols[None, :] * K,
                         mask=(k[:, None] < K) & col_ok[None, :], other=0)
            bu = tl.load(w_base + (INTER + cols[None, :]) * K,
                         mask=(k[:, None] < K) & col_ok[None, :], other=0)
            acc_g += tl.dot(a, bg)
            acc_u += tl.dot(a, bu)
        gate = acc_g.to(tl.bfloat16).to(tl.float32)
        up = acc_u.to(tl.bfloat16).to(tl.float32)
        silu_bf16 = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
        value = silu_bf16 * up
        tl.store(H + route[:, None] * INTER + cols[None, :], value,
                 mask=valid[:, None] & col_ok[None, :])


@triton.jit
def fused_down_combine_kernel(
    Hbuf, W, Out, Gates, SortedRoutes, Counts, Offsets,
    N: tl.constexpr, K: tl.constexpr, TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    E: tl.constexpr = 8, TILE_GRID: tl.constexpr = False, PER_ROUTE: tl.constexpr = False,
):
    """Expert-grouped down projection with the router-weighted FP32 combine.

    The projection is rounded to BF16 (as the stored route output was), scaled
    by the FP32 gate, and atomically added into the zeroed FP32 output. With
    top-2 routing each output element receives exactly two additions onto 0,
    and FP32 addition is commutative, so the result is identical to index_add_
    in any order: (0 + a) + b == (0 + b) + a == a + b.

    That argument fails for three or more experts per token, and for gates that are
    not FP32. PER_ROUTE=True then stores the BF16 projection of each route to
    Out[route] instead, and the caller combines them with stock's own operations.
    """
    expert, start, count, m_lo, m_hi = _fused_tile(Counts, Offsets, BLOCK_M, E, TILE_GRID)
    if m_hi <= m_lo:
        return
    pid_n = tl.program_id(1)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    for m_start in range(m_lo, m_hi, BLOCK_M):
        local = m_start + tl.arange(0, BLOCK_M)
        valid = local < count
        route = tl.load(SortedRoutes + start + local, mask=valid, other=0)
        token = route // TOP_K
        gate = tl.load(Gates + route, mask=valid, other=0).to(tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(tl.cdiv(K, BLOCK_K)):
            k = k_start * BLOCK_K + ks
            a = tl.load(
                Hbuf + route[:, None] * K + k[None, :],
                mask=valid[:, None] & (k[None, :] < K),
                other=0,
            )
            b = tl.load(
                W + expert * N * K + k[:, None] + cols[None, :] * K,
                mask=(k[:, None] < K) & (cols[None, :] < N),
                other=0,
            )
            acc += tl.dot(a, b)
        if PER_ROUTE:
            tl.store(Out + route[:, None] * N + cols[None, :], acc.to(tl.bfloat16),
                     mask=valid[:, None] & (cols[None, :] < N))
        else:
            y = acc.to(tl.bfloat16).to(tl.float32) * gate[:, None]
            tl.atomic_add(Out + token[:, None] * N + cols[None, :], y,
                          mask=valid[:, None] & (cols[None, :] < N))


# Short-call (<= 64 routes, or any call outside the tall path) launch settings for
# fused_small_moe: (BLOCK_N, BLOCK_K, warps, stages; 0 = Triton default). These are the
# best bit-exact configs of the H200 sweep in section 94 (job 26360965), used in every
# reported run (formerly only via logs/fused_best.env). Env MOE_FUSED_GATE_UP_CONFIG /
# MOE_FUSED_DOWN_CONFIG still override them. The untuned first guess used before section
# 94 (and by the "untuned" ablation stages) is gate_up 64,128,2,4 and down 128,128,2,4.
FUSED_CONFIGS = {
    "gate_up": (32, 256, 4, 4),
    "down": (128, 128, 4, 0),
}
FUSED_CONFIGS_UNTUNED = {
    "gate_up": (64, 128, 2, 4),
    "down": (128, 128, 2, 4),
}


# Calls with more than FUSED_TALL_MIN_ROUTES routes (more than 32 tokens with top-2)
# may use their own launch settings ("tall"): MOE_FUSED_TALL_{GATE_UP,DOWN}_CONFIG,
# MOE_FUSED_TALL_BLOCK_M and MOE_FUSED_TALL_GRID ("tiles" or "loop"). The defaults are
# the best exact settings of the section 104 H200 sweep (job 26393975; all 190 candidates
# were bitwise exact). MOE_FUSED_TALL_GRID=loop with MOE_FUSED_TALL_BLOCK_M=0 and the
# tall configs set to the short ones restores the behaviour before section 104.
FUSED_TALL_MIN_ROUTES = 64
FUSED_TALL_DEFAULTS = {
    "MOE_FUSED_TALL_GRID": "tiles",
    "MOE_FUSED_TALL_BLOCK_M": "64",
    "MOE_FUSED_TALL_GATE_UP_CONFIG": "64,64,4,3",
    "MOE_FUSED_TALL_DOWN_CONFIG": "64,64,4,3",
}


def _tall_setting(key):
    return os.environ.get(key, FUSED_TALL_DEFAULTS[key])


def _fused_config(stage, tall=False):
    text = _tall_setting(f"MOE_FUSED_TALL_{stage.upper()}_CONFIG") if tall else ""
    text = text or os.environ.get(f"MOE_FUSED_{stage.upper()}_CONFIG", "")
    block_n, block_k, warps, stages = (
        (int(v) for v in text.split(",")) if text else FUSED_CONFIGS[stage]
    )
    return block_n, block_k, warps, (stages or None)


MAX_FUSED_ROUTES = 256  # route_sort handles this many routes in one program
# Above this many experts a call has few rows per expert, so the tall-call settings
# (64-row tiles found by scanning all experts) do not apply. Not tuned for such models.
FUSED_TALL_MAX_EXPERTS = 16


def atomic_combine_is_exact(top_k, gates):
    """Whether adding weighted routes in any order gives stock's bits (two FP32 terms onto 0)."""
    return top_k <= 2 and gates.dtype == torch.float32


def check_weight_offsets(*weights):
    """The kernels index weights with 32-bit offsets; refuse tensors where those would wrap."""
    for weight in weights:
        if weight.numel() > 2**31 - 1:
            raise ValueError(
                f"expert weights of shape {tuple(weight.shape)} need more than 32-bit offsets")


def fused_small_moe(x, top_experts, gates, w_gate_up, w_down, top_k):
    """Decode MoE in four launches: route sort, zero-fill, gate+up+SwiGLU, down+combine.

    Bit-exact with execution="grouped-small" (bf16-silu, fp32 combine) by
    construction; returns the FP32 combined output [tokens, hidden].

    When the order of additions could matter (top_k > 2, or gates that are not FP32),
    the down kernel stores every route and the combine is stock's own: weight, reshape,
    sum. The result then has the dtype stock's sum has before its final cast.
    """
    tokens, hidden = x.shape
    experts, two_inter, k = w_gate_up.shape
    check_weight_offsets(w_gate_up, w_down)
    per_route = not atomic_combine_is_exact(top_k, gates)
    inter = two_inter // 2
    routes = tokens * top_k
    expert_ids = top_experts.reshape(-1)
    route_gates = gates.reshape(-1)
    sorted_routes, counts, offsets = route_sort(expert_ids, routes, experts)
    # Rows per tile: decode-sized calls use 16; larger batches use taller tiles so each
    # expert's weights are streamed fewer times. M tiling does not change the K order.
    tall = routes > FUSED_TALL_MIN_ROUTES and experts <= FUSED_TALL_MAX_EXPERTS
    block_m = int(os.environ.get("MOE_FUSED_BLOCK_M", "0")) or (
        16 if routes <= 64 or experts > FUSED_TALL_MAX_EXPERTS else 32 if routes <= 128 else 64)
    if tall:
        block_m = int(_tall_setting("MOE_FUSED_TALL_BLOCK_M") or "0") or block_m
    tile_grid = tall and _tall_setting("MOE_FUSED_TALL_GRID") == "tiles"
    # tile grid: an upper bound on the number of row tiles; extra programs exit at once
    grid0 = triton.cdiv(routes, block_m) + experts if tile_grid else experts
    if per_route:
        out = torch.empty((routes, hidden), device=x.device, dtype=x.dtype)
    else:
        out = torch.zeros((tokens, hidden), device=x.device, dtype=torch.float32)
    h = torch.empty((routes, inter), device=x.device, dtype=x.dtype)
    bn, bk, warps, stages = _fused_config("gate_up", tall)
    stages = _fit_stages(stages, block_m * bk + 2 * bk * bn, x)
    fused_gate_up_swiglu_kernel[(grid0, triton.cdiv(inter, bn))](
        x, w_gate_up, h, sorted_routes, counts, offsets,
        inter, k, top_k, block_m, bn, bk, experts, tile_grid,
        **_launch_options(warps, stages),
    )
    bn, bk, warps, stages = _fused_config("down", tall)
    stages = _fit_stages(stages, block_m * bk + bk * bn, x)
    fused_down_combine_kernel[(grid0, triton.cdiv(hidden, bn))](
        h, w_down, out, route_gates, sorted_routes, counts, offsets,
        hidden, inter, top_k, block_m, bn, bk, experts, tile_grid, per_route,
        **_launch_options(warps, stages),
    )
    if per_route:
        out = (out * route_gates.unsqueeze(-1)).view(tokens, top_k, hidden).sum(dim=1)
    return out, counts


def fixed_grouped_moe(
    x, router, w_gate, w_up, w_down, top_k=2,
    forced_experts=None, forced_gates=None, w_gate_up=None, packing="padded",
    execution="grouped", combine_mode="fp32", activation_mode="current",
    stage_timings=None, block_m=16, block_n=64, block_k=64, num_warps=4,
    adaptive_threshold=12,
):
    """Route, execute one MoE path, and combine token outputs.

    If ``stage_timings`` is a list, append CUDA-event and host elapsed times
    for route sorting, expert packing, projections, activation, and combine.
    This instrumentation is intended for diagnostics, not timed benchmarks.
    """
    tokens, hidden = x.shape
    experts = router.shape[0]
    intermediate = w_gate.shape[1]

    if combine_mode not in ("fp32", "bf16-ordered"):
        raise ValueError(f"Unsupported combine mode: {combine_mode}")
    if activation_mode not in ("current", "bf16-silu"):
        raise ValueError(f"Unsupported activation mode: {activation_mode}")

    activation_kernel = (
        swiglu_kernel_bf16_silu_round
        if activation_mode == "bf16-silu"
        else swiglu_kernel
    )

    if stage_timings is not None:
        def begin_stage(name):
            record = {
                "stage": name,
                "start": torch.cuda.Event(enable_timing=True),
                "end": torch.cuda.Event(enable_timing=True),
                "host_start": time.perf_counter(),
            }
            record["start"].record()
            return record

        def end_stage(record):
            record["end"].record()
            record["host_ms"] = (time.perf_counter() - record["host_start"]) * 1000.0
            stage_timings.append(record)

    def combine_routes(route_y, route_token_ids, route_expert_ids, route_gates):
        if combine_mode == "fp32":
            out = torch.zeros((tokens, hidden), device=x.device, dtype=torch.float32)
            out.index_add_(
                0,
                route_token_ids,
                route_y.float() * route_gates.float().unsqueeze(-1),
            )
            return out

        # Emulate Transformers MixtralExperts' BF16 route-combine semantics:
        # cast each expert result to the activation dtype, apply the FP32 router
        # weight, cast each contribution to BF16, then update one expert at a
        # time in ascending expert order. A single index_add_ over all routes
        # would have duplicate token indices across experts and would not
        # guarantee the same sequential BF16 accumulation order.
        if x.dtype != torch.bfloat16:
            raise ValueError("bf16-ordered combine requires BF16 activations")
        order = route_expert_ids.argsort(stable=True)
        route_y = route_y[order].to(torch.bfloat16)
        route_gates = route_gates[order]
        route_token_ids = route_token_ids[order]
        contributions = (
            route_y.float() * route_gates.float().unsqueeze(-1)
        ).to(torch.bfloat16)
        out = torch.zeros((tokens, hidden), device=x.device, dtype=torch.bfloat16)
        for expert_idx in range(experts):
            expert_mask = route_expert_ids == expert_idx
            out.index_add_(
                0,
                route_token_ids[expert_mask],
                contributions[expert_mask],
            )
        return out

    # Provisional crossover from the synthetic sweep. Real-model callers can
    # override this threshold and measure it for their target GPU/workload.
    if execution == "adaptive":
        execution = "small-gemv" if tokens <= adaptive_threshold else "grouped"
    elif execution == "adaptive-tc":
        execution = "small-tc" if tokens <= adaptive_threshold else "grouped"
    elif execution == "adaptive-gs":
        execution = "grouped-small" if tokens <= adaptive_threshold else "grouped"
    elif execution == "adaptive-fused":
        execution = "grouped-small-fused" if tokens <= adaptive_threshold else "grouped"
    elif execution == "adaptive-mix-fused":
        if tokens <= SMALL_TC_MAX_ROWS:
            execution = "small-tc"
        elif tokens <= adaptive_threshold:
            execution = "grouped-small-fused"
        else:
            execution = "grouped"
    elif execution == "adaptive-all-fused":
        # adaptive-mix-fused with the per-route path fused as well (section 105)
        if tokens <= SMALL_TC_MAX_ROWS:
            execution = "small-tc-fused"
        elif tokens <= adaptive_threshold:
            execution = "grouped-small-fused"
        else:
            execution = "grouped"
    elif execution == "adaptive-mix":
        # Per-row small-TC wins for 1-2 tokens; the expert-grouped kernel wins
        # from 4 tokens (Sections 88-89 on H200).
        if tokens <= SMALL_TC_MAX_ROWS:
            execution = "small-tc"
        elif tokens <= adaptive_threshold:
            execution = "grouped-small"
        else:
            execution = "grouped"

    if forced_experts is None:
        logits = x @ router.T
        top_values, top_experts = logits.topk(top_k, dim=-1)
        gates = top_values.float().softmax(dim=-1)
    else:
        top_experts = forced_experts
        gates = forced_gates

    if execution == "grouped-small-fused":
        if combine_mode != "fp32" or activation_mode != "bf16-silu" or tokens * top_k > MAX_FUSED_ROUTES:
            raise ValueError("grouped-small-fused needs fp32 combine, bf16-silu, <=256 routes")
        if w_gate_up is None:
            w_gate_up = torch.cat((w_gate, w_up), dim=1).contiguous()
        out, counts = fused_small_moe(x, top_experts, gates, w_gate_up, w_down, top_k)
        return out, top_experts, gates, counts

    if execution == "small-tc-fused":
        if combine_mode != "fp32" or activation_mode != "bf16-silu" or top_k != 2:
            raise ValueError("small-tc-fused needs fp32 combine, bf16-silu and top-2")
        if w_gate_up is None:
            w_gate_up = torch.cat((w_gate, w_up), dim=1).contiguous()
        out, counts = small_tc_fused_moe(x, top_experts, gates, w_gate_up, w_down, top_k)
        return out, top_experts, gates, counts

    if execution in ("small-gemv", "small-tc", "grouped-small"):
        stage = begin_stage("route_sort") if stage_timings is not None else None
        route_token_ids = torch.arange(tokens, device=x.device).repeat_interleave(top_k)
        route_expert_ids = top_experts.reshape(-1).to(torch.int32)
        route_gates = gates.reshape(-1)
        if w_gate_up is None:
            w_gate_up = torch.cat((w_gate, w_up), dim=1).contiguous()
        if stage_timings is not None:
            end_stage(stage)

        if execution == "grouped-small":
            # Same dot tile and K order as small-tc (16x64x64); only the
            # number of times each expert's weights are read changes.
            route_order = expert_route_order(route_expert_ids, experts)

            def projection(inputs, weights, row_ids, _expert_ids):
                return grouped_small(inputs, weights, row_ids, route_order)
        else:
            projection = small_m_gemv if execution == "small-gemv" else small_m_tc
        stage = begin_stage("gate_up_gemm") if stage_timings is not None else None
        gate_up = projection(x, w_gate_up, route_token_ids, route_expert_ids)
        if stage_timings is not None:
            end_stage(stage)
        route_hidden = torch.empty(
            (route_token_ids.numel(), intermediate), device=x.device, dtype=x.dtype
        )
        stage = begin_stage("swiglu") if stage_timings is not None else None
        activation_kernel[(triton.cdiv(route_token_ids.numel() * intermediate, 256),)](
            gate_up, route_hidden, route_token_ids.numel(), intermediate, 256
        )
        if stage_timings is not None:
            end_stage(stage)
        route_row_ids = torch.arange(
            route_token_ids.numel(), device=x.device, dtype=torch.int32
        )
        stage = begin_stage("down_gemm") if stage_timings is not None else None
        route_output = projection(
            route_hidden, w_down, route_row_ids, route_expert_ids
        )
        if stage_timings is not None:
            end_stage(stage)
        stage = begin_stage("combine") if stage_timings is not None else None
        out = combine_routes(
            route_output, route_token_ids, route_expert_ids, route_gates
        )
        if stage_timings is not None:
            end_stage(stage)
        # Fixed-size GPU counts: torch.bincount sizes its output from the
        # data and synchronizes with the host, which breaks CUDA-graph capture.
        counts = torch.zeros(experts, device=x.device, dtype=torch.int32)
        counts.scatter_add_(
            0,
            route_expert_ids.to(torch.long),
            torch.ones_like(route_expert_ids, dtype=torch.int32),
        )
        return out, top_experts, gates, counts

    if execution != "grouped":
        raise ValueError(f"Unsupported execution mode: {execution}")

    stage = begin_stage("route_sort") if stage_timings is not None else None
    token_ids = torch.arange(tokens, device=x.device).repeat_interleave(top_k)
    slot_ids = torch.arange(top_k, device=x.device).repeat(tokens)
    expert_ids = top_experts.reshape(-1)
    order = expert_ids.argsort(stable=True)

    packed_token_ids = token_ids[order]
    packed_slots = slot_ids[order]
    packed_experts = expert_ids[order]
    sorted_gates = gates[packed_token_ids, packed_slots]
    if stage_timings is not None:
        end_stage(stage)
    stage = begin_stage("expert_pack") if stage_timings is not None else None
    (
        packed_x,
        counts,
        offsets,
        tile_experts,
        tile_rows,
        valid_positions,
        packed_gates,
    ) = _pack_expert_tiles(
        x, packed_token_ids, sorted_gates, packed_experts, experts, block_m,
        packing=packing,
    )
    if stage_timings is not None:
        end_stage(stage)

    # Combine gate and up projections in one grouped GEMM, then apply SwiGLU.
    # The concatenated weights are prepared once outside the timed loop.
    if w_gate_up is None:
        w_gate_up = torch.cat((w_gate, w_up), dim=1).contiguous()
    stage = begin_stage("gate_up_gemm") if stage_timings is not None else None
    gate_up = grouped_mm(
        packed_x, w_gate_up, counts, offsets, tile_experts, tile_rows,
        block_m=block_m, block_n=block_n, block_k=block_k, num_warps=num_warps,
    )
    if stage_timings is not None:
        end_stage(stage)
    packed_h = torch.empty(
        (packed_x.shape[0], intermediate), device=x.device, dtype=x.dtype
    )
    stage = begin_stage("swiglu") if stage_timings is not None else None
    activation_kernel[(triton.cdiv(packed_x.shape[0] * intermediate, 256),)](
        gate_up, packed_h, packed_x.shape[0], intermediate, 256
    )
    if stage_timings is not None:
        end_stage(stage)

    stage = begin_stage("down_gemm") if stage_timings is not None else None
    packed_y = grouped_mm(
        packed_h, w_down, counts, offsets, tile_experts, tile_rows,
        block_m=block_m, block_n=block_n, block_k=block_k, num_warps=num_warps,
    )
    if stage_timings is not None:
        end_stage(stage)
    stage = begin_stage("combine") if stage_timings is not None else None
    out = combine_routes(
        packed_y[valid_positions],
        packed_token_ids,
        packed_experts,
        packed_gates,
    )
    if stage_timings is not None:
        end_stage(stage)
    return out, top_experts, gates, counts


def reference_moe(
    x, router, w_gate, w_up, w_down, top_k,
    forced_experts=None, forced_gates=None,
):
    if forced_experts is None:
        logits = x @ router.T
        top_values, top_experts = logits.topk(top_k, dim=-1)
        gates = top_values.float().softmax(dim=-1)
    else:
        top_experts = forced_experts
        gates = forced_gates
    out = torch.zeros((x.shape[0], x.shape[1]), device=x.device, dtype=torch.float32)
    for token in range(x.shape[0]):
        for slot in range(top_k):
            expert = int(top_experts[token, slot])
            gate = F.silu(x[token] @ w_gate[expert].T)
            up = x[token] @ w_up[expert].T
            y = (gate * up) @ w_down[expert].T
            out[token] += gates[token, slot] * y.float()
    return out, top_experts, gates


def reference_moe_fp32(x, w_gate, w_up, w_down, top_experts, gates):
    """Compute the same routed layer in FP32 for a numerical reference."""
    tokens, hidden = x.shape
    out = torch.zeros((tokens, hidden), device=x.device, dtype=torch.float32)
    x_fp32 = x.float()
    gates_fp32 = gates.float()

    for expert in range(w_gate.shape[0]):
        token_slot = torch.nonzero(top_experts == expert, as_tuple=False)
        if token_slot.numel() == 0:
            continue
        token_ids = token_slot[:, 0]
        slots = token_slot[:, 1]
        x_e = x_fp32.index_select(0, token_ids)
        gate = F.silu(x_e @ w_gate[expert].float().T)
        up = x_e @ w_up[expert].float().T
        y = (gate * up) @ w_down[expert].float().T
        weighted_y = y * gates_fp32[token_ids, slots].unsqueeze(-1)
        out.index_add_(0, token_ids, weighted_y)
    return out


def error_metrics(actual, reference):
    """Return max absolute error, RMS error, and normalized L2 error."""
    delta = actual.float() - reference.float()
    max_abs = delta.abs().max().item()
    rms = delta.square().mean().sqrt().item()
    relative_l2 = (
        torch.linalg.vector_norm(delta)
        / torch.linalg.vector_norm(reference.float()).clamp_min(1e-12)
    ).item()
    return max_abs, rms, relative_l2


def make_forced_routes(tokens, experts, top_k, mode, device):
    """Make deterministic route profiles; gates are 0.6/0.4 for every token."""
    token_ids = torch.arange(tokens, device=device)
    if mode == "balanced":
        slots = torch.arange(top_k, device=device)
        routes = (token_ids[:, None] * top_k + slots[None, :]) % experts
    elif mode == "skewed":
        if top_k != 2:
            raise ValueError("The skewed profile currently requires top_k=2")
        routes = torch.empty((tokens, top_k), device=device, dtype=torch.long)
        routes[:, 0] = 0
        routes[:, 1] = 1 + (token_ids % (experts - 1))
    else:
        raise ValueError(f"Unsupported forced route mode: {mode}")

    gates = torch.tensor([0.6, 0.4], device=device, dtype=torch.float32)
    gates = gates.expand(tokens, top_k).contiguous()
    return routes.to(torch.long), gates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument(
        "--routing", choices=("random", "balanced", "skewed"), default="random",
        help="random router decisions or a controlled balanced/skewed route profile",
    )
    parser.add_argument(
        "--packing",
        choices=("padded", "padded-vectorized", "padded-fused", "compact"),
        default="padded",
        help=("padded reserves complete BLOCK_M row tiles per expert; compact "
              "stores only routed rows while using the same grouped GEMM"),
    )
    parser.add_argument(
        "--execution", choices=("grouped", "small-gemv", "adaptive"), default="grouped",
        help=("grouped uses the fixed Tensor-Core GEMM path; small-gemv uses "
              "one SIMT reduction program per routed token and output tile; "
              "adaptive selects small-gemv for <=12 tokens and grouped otherwise"),
    )
    args = parser.parse_args()

    selected_execution = args.execution
    if args.execution == "adaptive":
        selected_execution = "small-gemv" if args.tokens <= 12 else "grouped"

    if selected_execution == "small-gemv" and args.tokens > 16:
        raise ValueError(
            "The experimental small-M GEMV path is limited to <=16 tokens; "
            "use grouped execution for larger workloads."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("This Triton baseline requires a CUDA GPU allocation.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU/PyTorch build does not support BF16.")

    torch.manual_seed(19)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    tokens, hidden, intermediate, experts, top_k = args.tokens, 4096, 14336, 8, 2

    x = torch.randn((tokens, hidden), device=device, dtype=dtype)
    router = torch.randn((experts, hidden), device=device, dtype=dtype)
    router.mul_(1.0 / math.sqrt(hidden))
    w_gate = torch.randn((experts, intermediate, hidden), device=device, dtype=dtype)
    w_gate.mul_(1.0 / math.sqrt(hidden))
    w_up = torch.randn_like(w_gate)
    w_up.mul_(1.0 / math.sqrt(hidden))
    w_down = torch.randn((experts, hidden, intermediate), device=device, dtype=dtype)
    w_down.mul_(1.0 / math.sqrt(intermediate))
    # This large, static transformation is setup work, not per-inference work.
    w_gate_up = torch.cat((w_gate, w_up), dim=1).contiguous()

    if args.routing == "random":
        forced_experts, forced_gates = None, None
    else:
        forced_experts, forced_gates = make_forced_routes(
            tokens, experts, top_k, args.routing, device
        )

    expected, expected_experts, expected_gates = reference_moe(
        x, router, w_gate, w_up, w_down, top_k,
        forced_experts=forced_experts, forced_gates=forced_gates,
    )
    actual, actual_experts, actual_gates, counts = fixed_grouped_moe(
        x, router, w_gate, w_up, w_down, top_k,
        forced_experts=forced_experts, forced_gates=forced_gates,
        w_gate_up=w_gate_up, packing=args.packing, execution=args.execution,
    )
    torch.cuda.synchronize()
    assert torch.equal(actual_experts, expected_experts), "expert routes differ"
    torch.testing.assert_close(actual_gates, expected_gates, atol=0, rtol=0)
    # This is intentionally reported as a diagnostic while the BF16 threshold
    # is calibrated; the current assert tolerance below remains provisional.
    fp32_expected = reference_moe_fp32(
        x, w_gate, w_up, w_down, expected_experts, expected_gates
    )
    kernel_vs_bf16 = error_metrics(actual, expected)
    kernel_vs_fp32 = error_metrics(actual, fp32_expected)
    pytorch_vs_fp32 = error_metrics(expected, fp32_expected)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    # Warm up compilation and execution, then time the complete layer path.
    for _ in range(5):
        fixed_grouped_moe(
            x, router, w_gate, w_up, w_down, top_k,
            forced_experts=forced_experts, forced_gates=forced_gates,
            w_gate_up=w_gate_up, packing=args.packing, execution=args.execution,
        )
    torch.cuda.synchronize()
    samples_ms = []
    for _ in range(args.iterations):
        start = time.perf_counter()
        fixed_grouped_moe(
            x, router, w_gate, w_up, w_down, top_k,
            forced_experts=forced_experts, forced_gates=forced_gates,
            w_gate_up=w_gate_up, packing=args.packing, execution=args.execution,
        )
        torch.cuda.synchronize()
        samples_ms.append((time.perf_counter() - start) * 1000)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"BF16 Mixtral-shaped layer; tokens={tokens}; experts={experts}; top_k={top_k}")
    execution_label = args.execution
    if args.execution == "adaptive":
        execution_label += f" (selected {selected_execution})"
    print(
        f"Routing profile: {args.routing}; execution: {execution_label}; "
        f"packing: {args.packing if selected_execution == 'grouped' else 'not used'}"
    )
    print(f"Packed rows per expert: {counts.tolist()}")
    print(
        "BF16 Triton vs BF16 PyTorch (max abs / RMS / relative L2): "
        f"{kernel_vs_bf16[0]:.3e} / {kernel_vs_bf16[1]:.3e} / "
        f"{kernel_vs_bf16[2]:.3e}"
    )
    print(
        "BF16 Triton vs FP32 reference (max abs / RMS / relative L2): "
        f"{kernel_vs_fp32[0]:.3e} / {kernel_vs_fp32[1]:.3e} / "
        f"{kernel_vs_fp32[2]:.3e}"
    )
    print(
        "BF16 PyTorch vs FP32 reference (max abs / RMS / relative L2): "
        f"{pytorch_vs_fp32[0]:.3e} / {pytorch_vs_fp32[1]:.3e} / "
        f"{pytorch_vs_fp32[2]:.3e}"
    )
    print("Current assert tolerance: atol=2e-2, rtol=2e-2 (provisional)")
    timing_name = (
        "MoE-path latency median (routing decisions precomputed)"
        if forced_experts is not None
        else "Full MoE-path latency median"
    )
    print(f"{timing_name}: {statistics.median(samples_ms):.3f} ms")
    print(
        f"PASS: {selected_execution} output satisfies the provisional BF16 check."
    )
    print("Note: synthetic workload; this candidate is not yet optimized.")


if __name__ == "__main__":
    main()
