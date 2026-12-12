"""T13h: measure the cartesian-expansion inside the MUSA `load_paged_kv_cache` stand-in.

`tilelang_ops/musa/kv_ops.py:_load` builds a (num_segments, block_size) grid and then masks it,
instead of computing the destination offsets directly. This probe reproduces the grid with the
shape the gate actually produces (`model_runner.py:504` -> `num_blocks=33`, `max_num_batched_tokens
=4096`, `max_model_len=4096`, `max_num_seqs=1`, see `scripts/t13_ep8_entry.py:73-75`) and prints the
element counts so the cost is a number, not an assumption.

Usage (inside container deepinfer-musa, from the repo root):
  python3 scripts/probes/bench_kv_load.py                  # default shape from the gate
  python3 scripts/probes/bench_kv_load.py --segments 1000 --block-size 64 --total-k 67890
"""
from __future__ import annotations

import argparse
from typing import Any

import torch

# Defaults recovered from the gate configuration (T13h, see docs/musa/T13_FIRST_RUN.md §15).
DEFAULT_TOTAL_K = 4096  # min(max_num_batched_tokens, max_model_len) for max_num_seqs=1
DEFAULT_NUMS_BLOCKS = 33  # logged by model_runner.py:504
DEFAULT_BLOCK_SIZE = 32  # per-segment page granularity used by load_segments (see kv_ops._load)


def segment_count(num_blocks: int, block_size: int, total_k: int) -> int:
    """Upper bound on segment rows: each row covers at most `block_size` destination tokens."""
    return max(1, -(-total_k // block_size))


def cartesian_elements(num_segments: int, block_size: int) -> int:
    return num_segments * block_size


def _make_segments(num_segments: int, num_blocks: int, block_size: int, total_k: int, device: Any) -> torch.Tensor:
    """Full-page segments plus one partial tail, mimicking `block_load_plan.cpp:append_paged_range`."""
    rows = []
    dst = 0
    src = 0
    while dst < total_k and len(rows) < num_segments:
        length = min(block_size, total_k - dst)
        rows.append((src % num_blocks, 0, length, dst))
        dst += length
        src += 1
    return torch.tensor(rows, dtype=torch.int32, device=device)


def old_dst_valid(load_segments: torch.Tensor, block_size: int) -> torch.Tensor:
    """Verbatim copy of `kv_ops.py:109-111` (the cartesian mask + nonzero)."""
    offsets = torch.arange(block_size, dtype=torch.int64, device=load_segments.device)
    seg_lens = (load_segments[:, 2] - load_segments[:, 1]).to(torch.int64)
    dst_offsets = load_segments[:, 3].to(torch.int64)
    valid = offsets.unsqueeze(0) < seg_lens.unsqueeze(1)
    return (dst_offsets.unsqueeze(1) + offsets.unsqueeze(0))[valid]


def new_dst_valid(load_segments: torch.Tensor, block_size: int) -> torch.Tensor:
    """Row-major flatten + per-row mask: no (num_segments, block_size) int64 temporary."""
    seg_lens = (load_segments[:, 2] - load_segments[:, 1]).to(torch.int64)
    dst_offsets = load_segments[:, 3].to(torch.int64)
    total = int(seg_lens.sum().item())
    flat = torch.arange(total, dtype=torch.int64, device=load_segments.device)
    # Per-element segment id = cumulative segment lengths searched right; small num_segments only.
    ends = torch.cumsum(seg_lens, 0)  # positions where a segment ends
    seg_id = torch.searchsorted(ends.contiguous(), flat, right=True) if total else flat
    starts = ends - seg_lens
    return dst_offsets[seg_id] + (flat - starts[seg_id])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total-k", type=int, default=DEFAULT_TOTAL_K)
    ap.add_argument("--num-blocks", type=int, default=DEFAULT_NUMS_BLOCKS)
    ap.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    ap.add_argument("--segments", type=int, default=0, help="0 = upper bound from total_k")
    ap.add_argument("--device", default="musa:0")
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()

    num_segments = args.segments or segment_count(args.num_blocks, args.block_size, args.total_k)
    grid = cartesian_elements(num_segments, args.block_size)
    valid_elems = args.total_k
    print(
        f"shape total_k={args.total_k} num_blocks={args.num_blocks} block_size={args.block_size} "
        f"num_segments={num_segments}"
    )
    print(
        f"grid_elems={grid} valid_mask_elems={valid_elems} grid_bytes_int64={grid * 8} "
        f"over_1e8={int(grid > 1e8)} ratio_grid_to_output={grid / valid_elems:.1f}"
    )

    seg = _make_segments(num_segments, args.num_blocks, args.block_size, args.total_k, args.device)
    for name, fn in (("old", old_dst_valid), ("new", new_dst_valid)):
        out = fn(seg, args.block_size)
        torch.musa.synchronize()
        start = torch.musa.Event(enable_timing=True)
        end = torch.musa.Event(enable_timing=True)
        start.record()
        for _ in range(args.iters):
            out = fn(seg, args.block_size)
        end.record()
        torch.musa.synchronize()
        ms = start.elapsed_time(end) / args.iters
        assert out.numel() == args.total_k, (name, out.numel())
        print(f"{name}: first={int(out[0])} last={int(out[-1])} elems={out.numel()} ms={ms:.4f}")
    a = old_dst_valid(seg, args.block_size)
    b = new_dst_valid(seg, args.block_size)
    print(f"equal={bool(torch.equal(a, b))}")


if __name__ == "__main__":
    main()
