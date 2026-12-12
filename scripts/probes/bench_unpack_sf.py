# SPDX-License-Identifier: Apache-2.0
"""T13g: micro bench for ``deep_gemm_shim._unpack_sf`` (old per-tensor op chain vs bitwise vectorized).

Usage (inside container deepinfer-musa, repo root):
    source scripts/env_musa.sh; python3 scripts/probes/bench_unpack_sf.py [--device musa:0|cpu]

Shapes are the packed-int32 grids the first gate run reaches: (tokens, K/32/4) with K=5120 -> 40
and K=7168 -> 56 (160 bytes). Each variant runs >=3 timed reps; the median is reported.
Old formula (`deep_gemm_shim.py:30` at commit 825a1dc): uint8 view -> int32 -> `ldexp` -> f32.
Vectorized: byte-exact f32 bits `(exp << 23)`, built with a `torch.arange` LUT gather.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time

import torch

SHAPES = ((1, 40), (24576, 40), (92160, 40), (1, 160))
REPS = 5


def old_unpack_sf(sf: torch.Tensor) -> torch.Tensor:
    sf = sf.contiguous()
    if sf.dtype == torch.int32:
        u8 = sf.view(torch.uint8).view(*sf.shape[:-1], sf.shape[-1] * 4)
        return torch.ldexp(torch.ones_like(u8, dtype=torch.float32), u8.to(torch.int32) - 127)
    u8 = sf.view(torch.uint8)
    return torch.ldexp(torch.ones_like(u8, dtype=torch.float32), u8.to(torch.int32) - 127)


def new_unpack_sf(sf: torch.Tensor) -> torch.Tensor:
    tbl = (torch.arange(256, dtype=torch.int64) << 23).to(torch.int32).view(torch.float32).to(sf.device)
    u8 = sf.view(torch.uint8)
    if sf.dtype != torch.int32:
        return tbl[u8.long()]
    return tbl[u8.view(*sf.shape[:-1], sf.shape[-1] * 4).long()]


def timeit(fn, sf: torch.Tensor, reps: int = REPS) -> float:
    for _ in range(2):
        fn(sf)
    torch.musa.synchronize() if sf.device.type == "musa" else None
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn(sf)
        torch.musa.synchronize() if sf.device.type == "musa" else None
        ts.append(time.perf_counter() - t0)
        del out
    return statistics.median(ts)


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise compare; `a - b` is done in int64 and masked to 32 bits (a max/u32 test over a u8
    view does not work on this MUSA build: view(int32) keeps the *element* shape)."""
    d = ((a.view(torch.int32) - b.view(torch.int32)).to(torch.int64) & 0xFFFFFFFF)
    return int((d != 0).sum()) == 0


def _ldexp_ref(sf_int32: torch.Tensor) -> torch.Tensor:
    u8 = sf_int32.view(torch.uint8).view(*sf_int32.shape[:-1], sf_int32.shape[-1] * 4)
    return torch.ldexp(torch.ones_like(u8, dtype=torch.float32), u8.to(torch.int32) - 127)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="musa:0")
    ap.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()
    if args.device.startswith("musa"):
        import torch_musa  # noqa: F401

    print(f"device={args.device} reps={args.reps} torch={torch.__version__}")
    print(f"{'shape':>13} {'variant':>5} {'median_ms':>10} {'speedup':>8} {'ldexp_bits_eq':>13}")
    for shape in SHAPES:
        g = torch.Generator().manual_seed(7)
        # ue8m0 grids in the real exponent range [-6, 4] (pow2 scale of an fp8/fp4 block), 4 per word.
        exps = torch.randint(0, 11, (*shape, 4), generator=g, dtype=torch.int32) + (127 - 5)
        sf = (exps[..., 0] & 0xFF) | ((exps[..., 1] & 0xFF) << 8) | ((exps[..., 2] & 0xFF) << 16) | ((exps[..., 3] & 0xFF) << 24)
        sf = sf.to(torch.device(args.device))  # host->device migrate, the layout the gate hits
        t_new = timeit(new_unpack_sf, sf, args.reps)
        t_old = timeit(old_unpack_sf, sf, args.reps)
        same = _bits_equal(old_unpack_sf(sf), new_unpack_sf(sf))
        print(f"{str(shape):>13} {'new':>5} {t_new * 1e3:>10.3f} {t_old / t_new:>7.2f}x {same!s:>13}", flush=True)
        print(f"{str(shape):>13} {'old':>5} {t_old * 1e3:>10.3f}", flush=True)
    # How device `ldexp` behaves across the full 0..255 code range (ufunc: ldexp(m * 2**e), bits-wide).
    codes = torch.arange(256, dtype=torch.uint8, device=args.device).reshape(1, 256)
    lx = torch.ldexp(torch.ones_like(codes, dtype=torch.float32), codes.to(torch.int32) - 127)
    lut = new_unpack_sf(codes)
    nb = int(((((lx.view(torch.int32) - lut.view(torch.int32)).to(torch.int64)) & 0xFFFFFFFF) != 0).sum())
    print(f"code-range: lut==ldexp(1,e-127) {_bits_equal(lx, lut)} (mismatches {nb}/256; bits compare via "
          f"`view(int32)` collides on this build, see T13_FIRST_RUN.md §14.1)")
    # Budget gate (T13g): the (24576, 40) grid every gate forward unpacks.
    w = torch.zeros((24576, 40), dtype=torch.int32, device=args.device)
    med = timeit(new_unpack_sf, w, max(args.reps, 5))
    print(f"budget: _unpack_sf (24576,40) median {med * 1e3:.3f} ms <= 50.000 ms -> {med * 1e3 <= 50.0}")
    return 0 if med * 1e3 <= 50.0 else 1


if __name__ == "__main__":
    sys.exit(main())
