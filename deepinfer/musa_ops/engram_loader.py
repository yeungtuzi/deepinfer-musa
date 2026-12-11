"""Streaming safetensors loader for host-resident Engram tables (T9b)."""
from __future__ import annotations
import argparse, json, math, resource, struct, time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
import torch
from deepinfer.musa_ops.shims.engram_buffer import _alloc_pinned

DEFAULT_MODEL_DIR = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"

def parse_layers(spec: str) -> list[int]:
    """Parse layer spec like L1,L14 or 1,14 into integer layer IDs."""
    return [int(tok.strip().lstrip("Ll")) for tok in spec.split(",") if tok.strip()]

def shard_row_range(total_rows: int, world_size: int, rank: int) -> tuple[int, int, int]:
    """Compute (row_start, valid_rows, num_per_part) matching engram_parameters.py."""
    assert world_size > 0 and 0 <= rank < world_size
    align = math.lcm(256, world_size)
    per_part = (((total_rows + align - 1) // align) * align) // world_size
    row_start = rank * per_part
    return row_start, max(0, min(per_part, total_rows - row_start)), per_part

def _read_st_header(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        return json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))

def inspect_engram_shards(
    model_dir: str | Path, layers: Sequence[int] = (1, 14), world_size: int = 8, rank: int = 0,
) -> list[dict[str, Any]]:
    """Inspect safetensors index and headers without reading tensor data."""
    root = Path(model_dir)
    wm = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    specs, hdr_cache = [], {}
    for lid in layers:
        w_key = next((k for k in (f"layers.{lid}.engram.embed.weight", f"model.layers.{lid}.engram.embed.weight") if k in wm), None)
        s_key = next((k for k in (f"layers.{lid}.engram.embed.scale", f"model.layers.{lid}.engram.embed.scale") if k in wm), None)
        if w_key is None or s_key is None:
            raise KeyError(f"Engram table keys missing for layer {lid} in {root}")
        shard = wm[w_key]
        assert wm[s_key] == shard, f"Weight and scale in different shards for L{lid}"
        hdr = hdr_cache.setdefault(shard, _read_st_header(root / shard))
        wm_h, sm_h = hdr[w_key], hdr[s_key]
        w_shape, s_shape = wm_h["shape"], sm_h["shape"]
        r0, valid, per_part = shard_row_range(int(w_shape[0]), world_size, rank)
        w_b, s_b = wm_h["data_offsets"][1] - wm_h["data_offsets"][0], sm_h["data_offsets"][1] - sm_h["data_offsets"][0]
        specs.append({
            "layer_id": int(lid), "shard_path": str(root / shard), "w_key": w_key, "s_key": s_key,
            "w_shape": tuple(w_shape), "s_shape": tuple(s_shape), "w_bytes": w_b, "s_bytes": s_b,
            "row_start": r0, "valid_rows": valid, "num_per_part": per_part,
            "shard_w_bytes": per_part * (w_b // int(w_shape[0])), "shard_s_bytes": per_part * (s_b // int(s_shape[0])),
        })
    return specs

def load_engram_shards(
    model_dir: str | Path = DEFAULT_MODEL_DIR, layers: Sequence[int] = (1, 14),
    world_size: int = 8, rank: int = 0, chunk_mb: int = 256, pack_sf: bool = True, dry_run: bool = False,
) -> dict[str, Any]:
    """Stream rank shard(s) of Engram tables into pinned host memory."""
    specs = inspect_engram_shards(model_dir, layers, world_size, rank)
    full_b = sum(s["w_bytes"] + s["s_bytes"] for s in specs)
    shard_b = sum(s["shard_w_bytes"] + s["shard_s_bytes"] for s in specs)
    gib = float(1 << 30)
    if dry_run:
        return {
            "specs": specs, "layers": [s["layer_id"] for s in specs], "world_size": world_size, "rank": rank,
            "full_gib": full_b / gib, "shard_gib": shard_b / gib, "elapsed_s": 0.0, "gb_s": 0.0,
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, "weights": [], "sfs": [], "pinned": [],
        }
    from safetensors import safe_open
    t0 = time.perf_counter()
    weights, sfs, pinned_flags, plat_ptrs = [], [], [], []
    chunk_bytes, sf_e8m0 = max(1, int(chunk_mb)) << 20, getattr(torch, "float8_e8m0fnu", torch.uint8)
    for sp in specs:
        npart, valid, r0 = sp["num_per_part"], sp["valid_rows"], sp["row_start"]
        hidden, scols = int(sp["w_shape"][1]), int(sp["s_shape"][1])
        w_dst, ptr_w = _alloc_pinned((npart, hidden), torch.float8_e4m3fn)
        sf_dt, sf_sh = (torch.int32, (npart, scols // 4)) if (pack_sf and scols % 4 == 0) else (sf_e8m0, (npart, scols))
        sf_dst, ptr_s = _alloc_pinned(sf_sh, sf_dt)
        plat_ptrs.extend(p for p in (ptr_w, ptr_s) if p is not None)
        with safe_open(sp["shard_path"], framework="pt", device="cpu") as h:
            wv, sv = h.get_slice(sp["w_key"]), h.get_slice(sp["s_key"])
            step = max(1, chunk_bytes // hidden)
            for s in range(0, valid, step):
                e = min(s + step, valid)
                w_dst[s:e].view(torch.uint8).copy_(wv[r0 + s : r0 + e].view(torch.uint8))
                sc = sv[r0 + s : r0 + e].contiguous().view(torch.uint8)
                sf_dst[s:e].copy_(sc.view(torch.int32) if sf_dt == torch.int32 else sc.view(sf_dt))
        if valid < npart:
            w_dst[valid:].view(torch.uint8).zero_()
            sf_dst[valid:].view(torch.uint8).fill_(127)
        weights.append(w_dst); sfs.append(sf_dst); pinned_flags.append(bool(w_dst.is_pinned()))
    dt = max(1e-9, time.perf_counter() - t0)
    return {
        "specs": specs, "layers": [s["layer_id"] for s in specs], "world_size": world_size, "rank": rank,
        "full_gib": full_b / gib, "shard_gib": shard_b / gib, "elapsed_s": dt, "gb_s": (shard_b / 1e9) / dt,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "weights": weights, "sfs": sfs, "pinned": pinned_flags, "plat_ptrs": plat_ptrs,
    }

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stream DeepSeek Engram tables to host pinned memory.")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--layers", default="L1,L14")
    ap.add_argument("--world-size", type=int, default=8)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--chunk-mb", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    res = load_engram_shards(args.model_dir, parse_layers(args.layers), args.world_size, args.rank, args.chunk_mb, dry_run=args.dry_run)
    for sp in res["specs"]:
        lid, ws, ss = sp["layer_id"], sp["w_shape"], sp["s_shape"]
        fg = (sp["w_bytes"] + sp["s_bytes"]) / (1 << 30)
        sg = (sp["shard_w_bytes"] + sp["shard_s_bytes"]) / (1 << 30)
        r0, r1, np_ = sp["row_start"], sp["row_start"] + sp["valid_rows"], sp["num_per_part"]
        print(f"L{lid}: full={ws}+{ss} ({fg:.2f} GiB) shard[{args.rank}/{args.world_size}]=[{r0}:{r1}]/{np_} ({sg:.2f} GiB)")
    fg, sg, dt, bw, rss, pn = res["full_gib"], res["shard_gib"], res["elapsed_s"], res["gb_s"], res["peak_rss_mib"], res["pinned"]
    print(f"SUMMARY dry_run={args.dry_run} full={fg:.2f} GiB shard={sg:.2f} GiB elapsed={dt:.3f}s bw={bw:.2f} GB/s peak_rss={rss:.1f} MiB pinned={pn}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
