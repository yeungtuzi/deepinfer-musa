"""EP8 hybrid weight residency loader for MUSA (experts on GPU, engram in host)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib, json, os, re, resource, struct, time
from pathlib import Path
from typing import Any
import torch
from deepinfer.logger import init_logger
from deepinfer.musa_ops.engram_loader import DEFAULT_MODEL_DIR, load_engram_shards, shard_row_range
from deepinfer.musa_ops.shims.engram_buffer import HostEngramBuffer

logger = init_logger(__name__)
DEFAULT_GPU_BUDGET_GIB, CARD_TOTAL_GIB, RUNTIME_OVERHEAD_GIB, KV_BYTES_PER_TOKEN = 74.0, 79.91, 4.0, 8760
_GIB = float(1 << 30)
_EXPERT_RE = re.compile(r"^(layers|mtp)\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.(weight|scale)$")
_ENGRAM_TBL_RE = re.compile(r"^layers\.(\d+)\.engram\.embed\.(weight|scale)$")
_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_ST_DTYPES = {
    "F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": getattr(torch, "float8_e8m0fnu", torch.uint8),
    "I8": torch.int8, "U8": torch.uint8, "I16": torch.int16, "I32": torch.int32, "I64": torch.int64, "BOOL": torch.bool,
}

class GpuBudgetExceededError(MemoryError):
    """Raised when planned or runtime GPU weight bytes exceed per-card budget."""

def _classify(key: str) -> tuple[str, str, int | None, int | None]:
    k = key.removeprefix("model.")
    if (m := _EXPERT_RE.match(k)):
        kind, lid, eid = m.group(1), int(m.group(2)), int(m.group(3))
        return ("routed_experts", f"layers.{lid}", lid, eid) if kind == "layers" else ("mtp_experts", f"mtp.{lid}", None, eid)
    if (m := _ENGRAM_TBL_RE.match(k)):
        return ("engram_table", f"layers.{int(m.group(1))}", int(m.group(1)), None)
    if k.startswith(("vision.", "aligner.", "image_")): return ("vision_aligner", "global", None, None)
    if k.startswith("mtp."):
        p = k.split("."); return ("mtp_dense", f"{p[0]}.{p[1]}", None, None)
    if (m := _LAYER_RE.match(k)):
        lid, s = int(m.group(1)), m.group(2)
        if s.startswith("engram."): cat = "engram_proj"
        elif ".shared_experts." in f".{s}": cat = "shared_expert"
        elif s.startswith(("attn.indexer.", "attn.compressor.")): cat = "indexer_compressor"
        elif s.startswith("attn."): cat = "attention"
        elif s.startswith("ffn.gate."): cat = "router_gate"
        elif s.startswith("hc_") or ".hc_" in s: cat = "hyper_connections"
        else: cat = "norms_other"
        return (cat, f"layers.{lid}", lid, None)
    if k in ("embed.weight", "head.weight"):
        return ("embedding" if k == "embed.weight" else "lm_head", "global", None, None)
    return ("hyper_connections" if k.startswith("hc_") else "norms_other", "global", None, None)

def _read_st_header(path: Path) -> tuple[dict[str, Any], int]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(hdr_len)), 8 + hdr_len

@dataclass(frozen=True)
class TensorSpec:
    name: str; shard: str; category: str; residency: str; dtype_str: str
    shape: tuple[int, ...]; nbytes: int; data_start: int; layer_id: int | None; expert_id: int | None

@dataclass
class LoadPlan:
    model_dir: str; world_size: int; rank: int; debug_layers: int | None; gpu_budget_gib: float
    specs: list[TensorSpec] = field(default_factory=list)
    full_by_cat: dict[str, int] = field(default_factory=dict)
    gpu_by_cat: dict[str, int] = field(default_factory=dict)
    host_by_cat: dict[str, int] = field(default_factory=dict)
    count_by_cat: dict[str, int] = field(default_factory=dict)
    engram_layers: list[int] = field(default_factory=list)
    gpu_bytes: int = 0; host_bytes: int = 0; full_bytes: int = 0
    dense_meta: dict[str, tuple[tuple[int, ...], str, int, str]] = field(default_factory=dict)

    def format_ledger(self) -> str:
        lines = [f"EP Hybrid Residency Ledger (world={self.world_size}, rank={self.rank}, debug_layers={self.debug_layers})",
                 f"{'Category':20s} | {'Full GiB':>9s} | {'GPU GiB':>9s} | {'Host GiB':>9s} | {'Tensors':>8s} | Residency", "-" * 78]
        for cat in sorted(self.full_by_cat, key=lambda c: -self.full_by_cat[c]):
            fb, gb, hb = self.full_by_cat[cat] / _GIB, self.gpu_by_cat.get(cat, 0) / _GIB, self.host_by_cat.get(cat, 0) / _GIB
            res = "host_pinned" if hb > 0 and gb == 0 else ("gpu_ep" if cat.endswith("_experts") else "gpu_replicated")
            lines.append(f"{cat:20s} | {fb:9.3f} | {gb:9.3f} | {hb:9.3f} | {self.count_by_cat[cat]:8d} | {res}")
        gpu_g, host_g, full_g = self.gpu_bytes / _GIB, self.host_bytes / _GIB, self.full_bytes / _GIB
        exp_g = (self.gpu_by_cat.get("routed_experts", 0) + self.gpu_by_cat.get("mtp_experts", 0)) / _GIB
        eproj_g = self.gpu_by_cat.get("engram_proj", 0) / _GIB
        rem_g = max(0.0, CARD_TOTAL_GIB - gpu_g - RUNTIME_OVERHEAD_GIB)
        kv_m = (rem_g * _GIB / KV_BYTES_PER_TOKEN) / 1e6
        est_s = (self.gpu_bytes / 1e9) / 8.0 + (self.host_bytes / 1e9) / 4.65
        lines.extend(["-" * 78, f"Total Full: {full_g:.3f} GiB ({sum(self.count_by_cat.values())} tensors)",
                      f"Rank GPU  : {gpu_g:.3f} GiB (experts={exp_g:.3f}, dense={gpu_g-exp_g:.3f} [engram_proj={eproj_g:.3f}, ex-eproj={gpu_g-eproj_g:.3f}])",
                      f"Rank Host : {host_g:.3f} GiB (engram_table pinned, layers={self.engram_layers})",
                      f"Remaining : {rem_g:.2f} GiB ({CARD_TOTAL_GIB} - {gpu_g:.2f} - {RUNTIME_OVERHEAD_GIB:.1f}) -> Est KV ~{kv_m:.2f}M tokens",
                      f"Budget    : {gpu_g:.3f} <= {self.gpu_budget_gib:.2f} GiB ({'OK' if gpu_g <= self.gpu_budget_gib else 'EXCEEDED'})",
                      f"Est Load  : {est_s:.1f}s (GPU @ 8.0 GB/s + Host Engram @ 4.65 GB/s [T9b])"])
        if self.dense_meta: lines.append(f"Debug Meta: {len(self.dense_meta)} skipped tensors recorded as metadata only")
        return "\n".join(lines)

class MusaHybridWeightLoader:
    """EP8 hybrid loader: routed experts + dense on MUSA GPU, Engram tables in host pinned RAM."""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, world_size: int = 8, rank: int = 0,
                 device: str | torch.device | None = None, gpu_budget_gib: float | None = None,
                 debug_layers: int | None = None, load_engram: bool = True) -> None:
        if world_size <= 0 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid world_size={world_size}, rank={rank}")
        self.model_dir, self.world_size, self.rank = Path(model_dir), int(world_size), int(rank)
        self.device = torch.device(device) if device is not None else None
        eb, ed = os.environ.get("DEEPINFER_MUSA_GPU_BUDGET_GIB", "").strip(), os.environ.get("DEEPINFER_MUSA_DEBUG_LAYERS", "").strip()
        self.gpu_budget_gib = float(gpu_budget_gib) if gpu_budget_gib is not None else (float(eb) if eb else DEFAULT_GPU_BUDGET_GIB)
        self.debug_layers = int(debug_layers) if debug_layers is not None else (int(ed) if ed else None)
        # NB: must not be named `load_engram` -- that is the streaming method below (line ~245),
        # and a same-named bool attribute shadows it with "TypeError: 'bool' object is not callable".
        self.load_engram_enabled = bool(load_engram)
        self.gpu_tensors: dict[str, Any] | None = None
        self.engram_result: Any = None; self.engram_buffer: Any = None
        self.gpu_bytes = 0; self.gpu_elapsed_s = 0.0; self.engram_elapsed_s = 0.0; self.mem_before = (0, 0)
        self._specs: dict[str, Any] | None = None; self._shard_handles: dict[str, Any] = {}

    def plan(self) -> LoadPlan:
        wm = json.loads((self.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        hdrs = {s: _read_st_header(self.model_dir / s) for s in sorted(set(wm.values()))}
        parsed, exp_max = [], defaultdict(int)
        for name, shard in wm.items():
            hdr, base_off = hdrs[shard]; e = hdr[name]
            cat, scope, lid, eid = _classify(name)
            if eid is not None: exp_max[scope] = max(exp_max[scope], eid + 1)
            nbytes = int(e["data_offsets"][1]) - int(e["data_offsets"][0])
            parsed.append((name, shard, cat, scope, lid, eid, e["dtype"], tuple(e["shape"]), nbytes, base_off + int(e["data_offsets"][0])))

        plan = LoadPlan(str(self.model_dir), self.world_size, self.rank, self.debug_layers, self.gpu_budget_gib)
        full_c, gpu_c, host_c, cnt_c, eng_set = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int), set()
        for name, shard, cat, scope, lid, eid, dt_str, shape, nbytes, dstart in parsed:
            full_c[cat] += nbytes; cnt_c[cat] += 1; plan.full_bytes += nbytes
            if cat in ("routed_experts", "mtp_experts"):
                n_exp = exp_max[scope]
                assert n_exp % self.world_size == 0, f"{scope}: {n_exp} experts not divisible by {self.world_size}"
                n_loc = n_exp // self.world_size
                skip_dbg = self.debug_layers is not None and (lid is None or lid >= self.debug_layers)
                res = "gpu_expert" if (not skip_dbg and self.rank * n_loc <= int(eid) < (self.rank + 1) * n_loc) else "skip_rank"
                if res == "gpu_expert": gpu_c[cat] += nbytes; plan.gpu_bytes += nbytes
            elif cat == "engram_table":
                if self.debug_layers is not None and lid is not None and lid >= self.debug_layers:
                    res = "meta_only"; plan.dense_meta[name] = (shape, dt_str, nbytes, shard)
                else:
                    res = "host_engram"
                    if lid is not None: eng_set.add(lid)
                    _, _, per_part = shard_row_range(int(shape[0]), self.world_size, self.rank)
                    rb = per_part * (nbytes // int(shape[0]))
                    host_c[cat] += rb; plan.host_bytes += rb
            elif self.debug_layers is not None and ((lid is not None and lid >= self.debug_layers) or cat == "mtp_dense"):
                res = "meta_only"; plan.dense_meta[name] = (shape, dt_str, nbytes, shard)
            else:
                res = "gpu_dense"; gpu_c[cat] += nbytes; plan.gpu_bytes += nbytes
            plan.specs.append(TensorSpec(name, shard, cat, res, dt_str, shape, nbytes, dstart, lid, eid))
        plan.full_by_cat, plan.gpu_by_cat, plan.host_by_cat = dict(full_c), dict(gpu_c), dict(host_c)
        plan.count_by_cat, plan.engram_layers = dict(cnt_c), sorted(eng_set)
        return plan

    def check_budget(self, plan: LoadPlan, runtime_bytes: int | None = None, by_cat: dict[str, int] | None = None) -> None:
        used = plan.gpu_bytes if runtime_bytes is None else int(runtime_bytes)
        if used > int(self.gpu_budget_gib * _GIB):
            detail = ", ".join(f"{k}={v / _GIB:.3f}G" for k, v in sorted((by_cat or plan.gpu_by_cat).items(), key=lambda x: -x[1]))
            raise GpuBudgetExceededError(f"Rank {self.rank}/{self.world_size} GPU {used / _GIB:.3f} GiB > budget {self.gpu_budget_gib:.2f} GiB [{detail}]")

    def _resolve_device(self) -> torch.device:
        if self.device is not None: return self.device
        return torch.device("musa", torch.musa.current_device()) if hasattr(torch, "musa") and torch.musa.is_available() else torch.device("cpu")

    def read_one(self, name: str) -> torch.Tensor:
        """Read one tensor for a caller that copies it away immediately (no residency).

        Expert weights are *moved* by `_load_expert_params` into the runtime 3D parameter, so the
        packed copy must not also stay resident: keeping both is what pushed a 74.0 GiB plan to the
        79.91 GiB card limit (docs/musa/T13_FIRST_RUN.md).

        Handles are cached: `_load_expert_params` asks for ~13k tensors, and reopening the shard
        file per tensor dominated the phase (12+ min without this cache)."""
        from safetensors import safe_open
        spec = self._spec_index().get(name)
        if spec is None:
            raise KeyError(f"{name}: not in the residency plan")
        handle = self._shard_handles.get(spec.shard)
        if handle is None:
            handle = self._shard_handles[spec.shard] = safe_open(str(self.model_dir / spec.shard), framework="pt", device="cpu")
        return handle.get_tensor(name).to(device=self._resolve_device())

    def _spec_index(self) -> dict[str, Any]:
        if self._specs is None:
            self._specs = {sp.name: sp for sp in self.plan().specs}
        return self._specs

    def close_handles(self) -> None:
        for h in self._shard_handles.values():
            try: h.__exit__(None, None, None)
            except Exception: pass
        self._shard_handles.clear()

    def load_gpu(self, plan: LoadPlan | None = None, only: set[str] | None = None) -> dict[str, Any]:
        """Stream this rank's GPU-resident tensors (idempotent; first call does the work).

        `only` restricts the pass to the named tensors, so the reader seam pays for exactly the
        tensors upstream asks for instead of materialising the whole plan up front (the 74.84 GiB
        OOM in docs/musa/T13_FIRST_RUN.md)."""
        plan = plan or self.plan()
        if self.gpu_tensors is not None and (only is None or only <= self.gpu_tensors.keys()): return self.gpu_tensors
        from safetensors import safe_open
        self.check_budget(plan)
        dev = self._resolve_device(); is_musa = dev.type == "musa"
        self.mem_before = torch.musa.mem_get_info(dev) if is_musa else (0, 0); self.mem_after = self.mem_before
        by_shard: dict[str, list[TensorSpec]] = defaultdict(list)
        for sp in plan.specs:
            if sp.residency in ("gpu_expert", "gpu_dense") and (only is None or sp.name in only): by_shard[sp.shard].append(sp)
        t0, loaded_b, loaded_c = time.perf_counter(), 0, defaultdict(int)
        gpu_tensors = {} if self.gpu_tensors is None else self.gpu_tensors
        if self.gpu_tensors is not None: loaded_b = self.gpu_bytes
        for shard, specs in sorted(by_shard.items()):
            with safe_open(str(self.model_dir / shard), framework="pt", device="cpu") as f:
                for sp in specs:
                    t_cpu = f.get_tensor(sp.name)
                    gpu_tensors[sp.name] = t_cpu.to(device=dev); del t_cpu
                    loaded_b += sp.nbytes; loaded_c[sp.category] += sp.nbytes
            live = int(torch.musa.memory_allocated(dev)) if is_musa else loaded_b
            self.check_budget(plan, max(loaded_b, live), dict(loaded_c))
        if is_musa: torch.musa.synchronize(dev)
        self.gpu_tensors, self.gpu_bytes, self.gpu_elapsed_s = gpu_tensors, loaded_b, time.perf_counter() - t0
        self.mem_after = torch.musa.mem_get_info(dev) if is_musa else (0, 0)
        return gpu_tensors

    def load_engram(self, plan: LoadPlan | None = None) -> tuple[Any, Any]:
        """Stream the local row range of the Engram table into host pinned memory (idempotent)."""
        plan = plan or self.plan()
        if self.engram_result is not None: return self.engram_result, self.engram_buffer
        if not (self.load_engram_enabled and plan.engram_layers): return None, None
        t1 = time.perf_counter()
        res = load_engram_shards(self.model_dir, layers=plan.engram_layers, world_size=self.world_size, rank=self.rank, pack_sf=True, dry_run=False)
        self.engram_buffer = HostEngramBuffer(device=self._resolve_device()); self.engram_buffer.write(res["weights"], sfs=res["sfs"])
        self.engram_result, self.engram_elapsed_s = res, time.perf_counter() - t1
        return self.engram_result, self.engram_buffer

    def engram_block(self, name: str) -> torch.Tensor:
        """Host-pinned FP8 rows of one Engram table in local row order (see `engram_loader.world_of`)."""
        res, buf = self.load_engram()
        if res is None: raise RuntimeError(f"{name}: Engram residency was not planned")
        lid = int(name.removeprefix("model.").split(".")[1])
        idx = [i for i, s in enumerate(res["specs"]) if s["layer_id"] == lid]
        if not idx: raise KeyError(f"{name}: no Engram table for layer {lid} in this residency plan")
        return buf._weights[idx[0]]

    def stats(self) -> dict[str, Any]:
        """Residency counters for this rank (valid after `load()` / the reader's first `read`)."""
        dev = self._resolve_device(); is_musa = dev.type == "musa"
        mem_after, mem_before = self.mem_after, self.mem_before
        gpu_dt, eng_dt = self.gpu_elapsed_s, self.engram_elapsed_s
        return {
            "device": str(dev), "gpu_tensors": len(self.gpu_tensors or {}), "gpu_bytes": self.gpu_bytes,
            "gpu_alloc_bytes": int(torch.musa.memory_allocated(dev)) if is_musa else self.gpu_bytes,
            "mem_free_before_gib": mem_before[0] / _GIB, "mem_free_after_gib": mem_after[0] / _GIB,
            "mem_used_delta_gib": (mem_before[0] - mem_after[0]) / _GIB, "gpu_elapsed_s": gpu_dt,
            "engram_elapsed_s": eng_dt, "total_elapsed_s": gpu_dt + eng_dt,
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        }

    def load(self, plan: LoadPlan | None = None) -> dict[str, Any]:
        plan = plan or self.plan()
        gpu_tensors = self.load_gpu(plan)
        self.load_engram(plan)
        return {"plan": plan, "gpu_tensors": gpu_tensors, "dense_meta": plan.dense_meta, "engram_buffer": self.engram_buffer, "engram_result": self.engram_result, "stats": self.stats()}

    def verify_samples(self, gpu_tensors: dict[str, torch.Tensor], plan: LoadPlan, n_samples: int = 8) -> list[dict[str, Any]]:
        spec_map = {sp.name: sp for sp in plan.specs if sp.residency in ("gpu_expert", "gpu_dense")}
        picked, seen = [], set()
        for n in gpu_tensors:
            sp = spec_map[n]
            if sp.category not in seen: picked.append(sp); seen.add(sp.category)
        for n in gpu_tensors:
            if len(picked) >= n_samples: break
            if spec_map[n] not in picked: picked.append(spec_map[n])
        out = []
        for sp in picked[:n_samples]:
            t, k = gpu_tensors[sp.name], min(8, sp.nbytes)
            with open(self.model_dir / sp.shard, "rb") as f:
                f.seek(sp.data_start); file_raw = f.read(k)
            gpu_raw = bytes(t.reshape(-1).contiguous().view(torch.uint8)[:k].cpu().tolist())
            fm, gm = hashlib.md5(file_raw).hexdigest(), hashlib.md5(gpu_raw).hexdigest()
            out.append({"name": sp.name, "category": sp.category, "dtype": str(t.dtype), "shape": tuple(t.shape),
                        "file_md5_8b": fm, "gpu_md5_8b": gm, "ok": tuple(t.shape) == sp.shape and t.dtype == _ST_DTYPES[sp.dtype_str] and fm == gm})
        return out

def load_hf_checkpoint_musa(gpt: Any, *, hf_dir: Path, hf_coverage: Any) -> None:
    """MUSA checkpoint loading hook called from model_loader.load_hf_checkpoint.

    Budget/ledger stay here; the tensor writes stay upstream (`load_covered_params`), whose
    reader seam is redirected to `MusaHybridWeightLoader` by `hf_reader_musa.musa_tensor_reader`.
    """
    from deepinfer.hugging_face import load_covered_params, model_params, validate_hf_shapes
    from deepinfer.model_executor.model_loader import checkpoint_load_watchdog
    from deepinfer.model_executor.parallel_utils.parallel_state import PG
    from deepinfer.musa_ops.hf_reader_musa import musa_tensor_reader
    ep_g = PG.expert_parallel_group()
    loader = MusaHybridWeightLoader(hf_dir, ep_g.size() if ep_g else 1, ep_g.rank() if ep_g else 0)
    plan = loader.plan(); loader.check_budget(plan)
    logger.info("MUSA EP hybrid plan:\n%s", plan.format_ledger())
    params = model_params(gpt); missing = sorted(set(params) - hf_coverage.model_names())
    if missing: raise RuntimeError(f"HF checkpoint {hf_dir} missing {len(missing)} params: {missing}")
    validate_hf_shapes(params, hf_coverage, hf_dir=hf_dir)
    t0 = time.perf_counter()
    with musa_tensor_reader(hf_dir, hf_coverage.weight_map, hybrid=loader) as reader_cls, checkpoint_load_watchdog():
        stats = load_covered_params(gpt, hf_coverage, hf_dir=hf_dir)
        reader = reader_cls.last
    st = loader.stats(); hits = reader.hits if reader is not None else {}
    logger.info("MUSA HF load done in %.2fs: %s, gpu_tensors=%d gpu=%.3f GiB gpu_t=%.2fs engram_t=%.2fs hits=%s",
                time.perf_counter() - t0, stats, st["gpu_tensors"], st["gpu_bytes"] / _GIB, st["gpu_elapsed_s"],
                st["engram_elapsed_s"], hits)

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="EP8 hybrid weight residency loader for MUSA.")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR); ap.add_argument("--world-size", type=int, default=8)
    ap.add_argument("--rank", type=int, default=0); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--debug-layers", type=int, default=None); ap.add_argument("--gpu-budget-gib", type=float, default=None)
    ap.add_argument("--device", default=None); ap.add_argument("--skip-engram", action="store_true")
    ap.add_argument("--verify-samples", type=int, default=0)
    a = ap.parse_args(argv)
    loader = MusaHybridWeightLoader(a.model_dir, a.world_size, a.rank, a.device, a.gpu_budget_gib, a.debug_layers, not a.skip_engram)
    plan = loader.plan(); print(plan.format_ledger()); loader.check_budget(plan)
    if a.dry_run: return 0
    res = loader.load(plan); st = res["stats"]
    print(f"LOADED gpu_tensors={st['gpu_tensors']} gpu_data={st['gpu_bytes']/_GIB:.3f} GiB gpu_alloc={st['gpu_alloc_bytes']/_GIB:.3f} GiB free={st['mem_free_before_gib']:.2f}->{st['mem_free_after_gib']:.2f} GiB delta={st['mem_used_delta_gib']:.3f} GiB gpu_t={st['gpu_elapsed_s']:.2f}s eng_t={st['engram_elapsed_s']:.2f}s total={st['total_elapsed_s']:.2f}s peak_rss={st['peak_rss_mib']:.1f} MiB")
    if res["engram_result"] is not None:
        er = res["engram_result"]
        print(f"ENGRAM layers={er['layers']} shard={er['shard_gib']:.3f} GiB elapsed={er['elapsed_s']:.3f}s bw={er['gb_s']:.2f} GB/s pinned={er['pinned']}")
    if a.verify_samples > 0:
        rows = loader.verify_samples(res["gpu_tensors"], plan, a.verify_samples)
        for r in rows: print(f"VERIFY [{'OK' if r['ok'] else 'FAIL'}] {r['name']} ({r['category']}) {r['dtype']} {r['shape']} md5={r['file_md5_8b']}=={r['gpu_md5_8b']}")
        if not all(r["ok"] for r in rows): return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
