"""Prune routed experts of a DeepSeek-V4.1 HF checkpoint (for smaller-EP debugging, e.g. EP=4).

Keeps the first ``--keep-experts`` experts of every ``layers.*.ffn.experts.N.*`` group, truncates the
per-layer gates (``layers.*.gate.bias``/``gate.bias_vl`` to ``[N]``, ``gate.weight`` rows to ``[N]``) and
rewrites ``config.json`` ``text_config.n_routed_experts``. DFlash/MTP experts
(``dspark_n_routed_experts``, ``mtp.*``) are left untouched. All other tensors/files are copied unchanged.

Raw safetensors IO (header JSON + byte offsets) so bfloat16 tensors work without torch/ml_dtypes.

Usage:
    python scripts/prune_deepseek_experts.py --src /data/models/.../DeepSeek-V4.1-Flash-1017 \
        --dst /data/models/.../DeepSeek-V4.1-Flash-1017-e192 --keep-experts 192
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct

import numpy as np

EXP_RE = re.compile(r"^layers\.\d+\.ffn\.experts\.(\d+)\.")
GATE_SUFFIX = ("gate.weight", "gate.bias", "gate.bias_vl")


def _is_layer_gate(k: str) -> bool:
    """Only the per-layer MoE router (``layers.N.ffn.gate.*``); NOT attn.compressor.wgate / PackedWkv.Gate."""
    return k.startswith("layers.") and ".ffn.gate." in k and k.endswith(GATE_SUFFIX)


def _read_header(f) -> tuple[dict, int]:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    return hdr, 8 + n


def _prune_shard(src_path: str, dst_path: str, keep: int, keys: list[str]) -> tuple[dict, dict[str, list[int]]]:
    """Write a new safetensors shard keeping ``keys`` (truncating layer gates to keep rows)."""
    with open(src_path, "rb") as f:
        hdr, data_start = _read_header(f)
        data_fd = os.open(src_path, os.O_RDONLY)
        data = np.memmap(src_path, dtype=np.uint8, mode="r", offset=data_start)
        new_hdr, chunks, off = {}, [], 0
        new_shapes = {}
        for k in keys:
            meta = hdr[k]
            s, e = meta["data_offsets"]
            arr = data[s:e]
            if _is_layer_gate(k):
                shape = list(meta["shape"])
                if shape[0] > keep:
                    esize = int(np.prod(shape[1:], dtype=np.int64)) * {"F32": 4, "BF16": 2, "F16": 2,
                        "I64": 8, "I32": 4, "U8": 1, "FP8_E4M3": 1, "F8_E4M3": 1}.get(meta["dtype"], 0)
                    assert esize, f"unknown dtype {meta['dtype']} for {k}"
                    arr = arr[: keep * esize]
                    shape[0] = keep
                    meta = {"dtype": meta["dtype"], "shape": shape}
                    new_shapes[k] = shape
            chunks.append(arr)
            new_hdr[k] = {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [off, off + len(arr)]}
            off += len(arr)
        os.close(data_fd)
    header_bytes = json.dumps(new_hdr, separators=(",", ":")).encode()
    with open(dst_path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(memoryview(c))
    return new_shapes, {"tensor_bytes": off}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--keep-experts", type=int, default=192)
    ap.add_argument("--only-shards", default="", help="comma list for a resumable partial run")
    args = ap.parse_args()
    src, dst, keep = args.src, args.dst, args.keep_experts
    os.makedirs(dst, exist_ok=True)

    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    wmap = idx["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, fn in wmap.items():
        m = EXP_RE.match(k)
        if m and int(m.group(1)) >= keep:
            continue
        by_shard.setdefault(fn, []).append(k)

    only = {s for s in args.only_shards.split(",") if s}
    new_map: dict[str, str] = {}
    total = 0
    shapes_seen = {}
    for fn in sorted(by_shard):
        if only and fn not in only:
            for k in by_shard[fn]:
                new_map[k] = fn
            continue
        ns, stat = _prune_shard(os.path.join(src, fn), os.path.join(dst, fn), keep, by_shard[fn])
        shapes_seen.update(ns)
        total += stat["tensor_bytes"]
        for k in by_shard[fn]:
            new_map[k] = fn
        print(f"[prune] {fn}: {len(by_shard[fn])} tensors, total {total / 2**30:.1f} GiB", flush=True)

    json.dump({"metadata": {"total_size": total}, "weight_map": new_map},
              open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=1)

    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg["text_config"]["n_routed_experts"] = keep
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2, ensure_ascii=False)

    generated = {"config.json", "model.safetensors.index.json"}
    for name in os.listdir(src):
        if name.endswith(".safetensors") or name in generated:
            continue
        sp, dp = os.path.join(src, name), os.path.join(dst, name)
        if os.path.isfile(sp) and not os.path.exists(dp):
            shutil.copy2(sp, dp)
    print(f"[prune] done -> {dst} ({len(new_map)} tensors, {total / 2**30:.1f} GiB) shapes={shapes_seen}", flush=True)


if __name__ == "__main__":
    main()
