"""Host-resident EngramBuffer shim with pinned H2D gather for MUSA (T9b)."""
from __future__ import annotations
from collections.abc import Callable, Sequence
import gc
import logging
import mmap
import os
import socket
import time
import warnings
from typing import Any
import torch
from deepinfer.platform import get_platform
from deepinfer.musa_ops.shims.deep_gemm_shim import ue8m0_lut

logger = logging.getLogger(__name__)

def pack_ue8m0_sf(sf: torch.Tensor) -> torch.Tensor:
    """Pack ue8m0 scales (fp32/uint8/e8m0/int32) into packed int32."""
    if sf.dtype == torch.int32:
        return sf.contiguous()
    assert sf.size(-1) % 4 == 0, f"sf last dim % 4 != 0: {tuple(sf.shape)}"
    if sf.dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8)):
        return sf.contiguous().view(torch.uint8).view(torch.int32)
    if sf.dtype == torch.float32:
        return torch.floor_divide(sf.contiguous().view(torch.int32), 1 << 23).to(torch.uint8).view(torch.int32)
    raise TypeError(f"Unsupported sf dtype: {sf.dtype}")

def unpack_ue8m0_sf(sf: torch.Tensor) -> torch.Tensor:
    """Unpack int32/e8m0/uint8 ue8m0 scales into float32 powers of two."""
    if sf.dtype == torch.float32:
        return sf
    if sf.dtype == torch.int32:
        u8 = sf.contiguous().view(torch.uint8).view(*sf.shape[:-1], sf.shape[-1] * 4)
    else:
        u8 = sf.view(torch.uint8)
    return ue8m0_lut(sf.device)[u8.long()]

def _host_pinned_uint8(nbytes: int) -> torch.Tensor:
    """Host-pinned `uint8` staging buffer (T13T2).

    `pin_memory=True` is avoided entirely: on this build it can return a `musa:N` tensor (AGENTS
    §2.11), and a staging buffer that lives on the device defeats the purpose of the H2D copy.
    """
    buf = torch.empty(nbytes, dtype=torch.uint8, device="cpu")
    assert buf.device.type == "cpu", f"host staging landed on {buf.device}"
    get_platform().pin_host_memory(buf)
    return buf

def _alloc_pinned(shape: Sequence[int], dtype: torch.dtype) -> tuple[torch.Tensor, int | None]:
    """Allocate host-pinned storage, and *prove* it is host storage.

    `torch.empty(..., pin_memory=True)` is not reliable on this MUSA build: once the device
    context is active it can hand back a `musa:N` tensor (T13f gate runs: `raw=musa:0` for a
    11.45 GiB request, and `OutOfMemoryError` once the card filled up). A device-resident "pinned"
    table is exactly what later makes `fetch()` fail with `Index should be on GPU device`, so the
    placement is asserted here rather than trusted.

    The request is allocated on the host from the start (T13T2). Probing `pin_memory=True` first
    and `del`-ing the device tensor when it lands on `musa:N` returned the block to the caching
    allocator, which `torch.cuda.empty_cache()` never released on this build (bridge note,
    `torch_cuda_bridge._patch_cache_ops`) — two 11.45 GiB tables stayed resident and pushed
    `kv_cache_size` negative. `device="cpu"` cannot land on the device, and
    `PlatformMusa.pin_host_memory` (ctypes `musaHostRegister`) supplies the pin.
    """
    nbytes = dtype.itemsize
    for d in shape:
        nbytes *= int(d)
    t = torch.empty(tuple(shape), dtype=dtype, device="cpu")
    pinned = bool(get_platform().pin_host_memory(t))
    assert t.device.type == "cpu", f"host staging landed on {t.device}"
    # `pin_host_memory` falls back to pageable memory only on a nonzero musaHostRegister rc; a
    # pageable table would make every `fetch()` staging copy synchronous, so it is reported.
    if not pinned:
        logger.warning("engram: host table %s (%.2f GiB) not pinned; H2D staging stays pageable", tuple(shape), nbytes / 2**30)
    return t, (t.data_ptr() if pinned else None)

_CPU_GROUP: dict[str, Any] = {}


def cpu_group(group: Any) -> Any:
    """Return a gloo process group over the same ranks as `group` (cached per group).

    The rows live in host memory and upstream builds the worker groups on
    `PLATFORM.distributed_backend` (`platforms/musa.py:48` -> `mccl`), which has no CPU backend:
    any collective on a CPU or pinned tensor fails with "No backend type associated with device
    type cpu". So the exchange runs on a gloo twin over the same ranks. Returns None when `group`
    is None (nothing to talk to).
    """
    if group is None:
        return None
    key = str(group)
    cached = _CPU_GROUP.get(key)
    if cached is not None:
        return cached
    import torch.distributed as dist
    ranks = dist.get_process_group_ranks(group)
    # Every rank must call new_group for every group in the same order; this is the only caller.
    twin = dist.new_group(ranks=list(ranks), backend="gloo")
    _CPU_GROUP[key] = twin
    return twin


def pack_sf_host(sf: torch.Tensor) -> torch.Tensor:
    """Pack an Engram scale table into pinned host `int32` on the *host* side (T13f).

    Upstream `NgramEmbedding.gather_sf` (`engram.py:96-99`) packs with
    `_pack_ue8m0_to_int` and then `all_gather_into_tensor`s over `engram_group`, which is an
    MCCL group: the all-gather needs device tensors, so the upshot is a `sf` table living on
    `musa:0` while the weight rows stay in host memory. `fetch()` then mixes a host
    `index_select(out=pinned)` with a device `sf`, which MUSA rejects with
    `Index should be on GPU device` (docs/musa/T13_FIRST_RUN.md, T13f).
    This is `_pack_ue8m0_to_int`'s arithmetic (`engram.py:27-32`) with the same lossless
    fp32->ue8m0 restriction, run on the pinned host buffer instead.
    """
    # `.to("cpu")` first, then pack: packing a device tensor would leave the result on the device
    # (T13f: that is exactly the placement the fetch path cannot consume).
    x = sf.detach().to(device="cpu", dtype=torch.float32)
    assert x.dtype == torch.float32 and x.size(-1) % 4 == 0, f"unexpected engram sf {x.dtype} {tuple(x.shape)}"
    xi = torch.floor_divide(x.contiguous().view(torch.int32), 1 << 23).to(torch.uint8)
    assert bool((x.contiguous().view(torch.int32) >= 0).all()) and bool((x.contiguous().view(torch.int32) & 0x7FFFFF == 0).all()), "engram sf is not a power of two"
    return xi.view(torch.int32)


def _gather_sf_host(self: Any) -> torch.Tensor:
    """Host-resident replacement for `NgramEmbedding.gather_sf` (monkey-patched, upstream untouched).

    Returns this rank's packed sf shard in host memory instead of an all-gathered device table.
    `HostEngramBuffer.write` stores it with the same per-rank row layout as the weights, and
    `fetch` pulls remote sf rows through the same cross-rank exchange as the weight rows.
    """
    assert self.sf is not None, "gather_sf called after release_storage()"
    return pack_sf_host(self.sf)


def patch_engram_sf_host() -> None:
    """Install `_gather_sf_host` over `NgramEmbedding.gather_sf`; idempotent. Returns None.

    The upstream method is kept on the class as `_upstream_gather_sf` so the original contract
    (and its device placement) is still reachable for comparison and for rollback.
    """
    from deepinfer.model_executor.models.v4_modules import engram as _engram

    cls = _engram.NgramEmbedding
    if getattr(cls, "_t13f_sf_host", False):
        return
    cls._upstream_gather_sf = cls.gather_sf
    cls.gather_sf = _gather_sf_host
    cls._t13f_sf_host = True
    logger.info("T13f: NgramEmbedding.gather_sf -> host-resident per-rank sf shard")


class HostEngramBuffer:
    """Host-pinned Engram store using CPU index_select + single pinned H2D gather."""
    _active_instance: "HostEngramBuffer | None" = None

    @staticmethod
    def get_storage_size_hint(group: Any, num_entries_per_layer: Sequence[int], hidden_size: int,
                              max_num_tokens: int, num_entries_per_token: int, dtype: torch.dtype, num_sf_packs: int = 0) -> tuple[int, int]:
        rb = int(hidden_size) * dtype.itemsize + int(num_sf_packs) * 4
        return int(max_num_tokens) * int(num_entries_per_token) * rb, sum(int(n) for n in num_entries_per_layer) * rb

    @staticmethod
    def get_theoretical_config(group: Any, num_layers: int, max_num_tokens: int, num_entries_per_token: int) -> tuple[int, int, bool]:
        return 1, 1, False

    def __init__(self, group: Any = None, num_gpu_bytes: int = 0, num_rdma_storage_size: int = 0,
                 use_cpu_rdma_storage: bool = True, device: torch.device | str | None = None, **kwargs: Any) -> None:
        self.group, self.num_gpu_bytes, self.num_rdma_storage_size = group, int(num_gpu_bytes), int(num_rdma_storage_size)
        self.rank, self.world_size = (group.rank(), group.size()) if hasattr(group, "rank") else (0, 1)
        self.use_cpu_rdma_storage, self._device = bool(use_cpu_rdma_storage), (torch.device(device) if device is not None else None)
        self.num_entries_per_layer: list[int] = []
        # Global row space of each table and the padded per-rank shard. Upstream hands `fetch()`
        # hashes in the *global* row space (exclusive-prefix-sum offsets, see `make_offsets` in
        # tile_kernels/torch/engram.py:99), while `write()` receives only this rank's shard
        # (`num_local_embeddings`, engram.py:122-130). `num_per_part` is the padded per-rank
        # extent (`engram_parameters.py:27-31`), so the last shard can run past the real rows.
        self.global_rows: list[int] = []
        self.padded_rows_per_layer: list[int] = []
        self.engram_world_size = 0
        self.hidden_size = self.max_num_tokens = self.num_entries_per_token = self.num_sf_packs = self._stage_idx = 0
        self.dtype = self.sf_dtype = None
        self.sf_shapes: list[tuple[int, ...]] = []
        self._weights, self._weights_u8, self._plat_pinned_ptrs, self._stages = [], [], [], []
        self._sfs = self._sfs_u8 = None
        self._warned_tma = self._warned_multirank = False
        self._graph_static: dict[tuple[int, int], list[tuple[torch.Tensor, torch.Tensor | None]]] = {}
        self._capturing_warmup: bool = False
        self._shm_enabled: bool = False
        self._shm_mmaps: list[mmap.mmap] = []
        self._shm_peer_w: list[list[torch.Tensor]] = []
        self._shm_peer_sf: list[list[torch.Tensor] | None] = []

    def set_config(self, num_entries_per_layer: Sequence[int], hidden_size: int, max_num_tokens: int,
                   num_entries_per_token: int, dtype: torch.dtype, num_sf_packs: int = 0) -> None:
        self.num_entries_per_layer = [int(n) for n in num_entries_per_layer]
        self.hidden_size, self.max_num_tokens = int(hidden_size), int(max_num_tokens)
        self.num_entries_per_token, self.dtype, self.num_sf_packs = int(num_entries_per_token), dtype, int(num_sf_packs)

    def _padded_rows(self, num_per_part: int) -> int:
        """Row extent of the whole padded table: upstream pads to lcm(256, enp) (engram_parameters.py:27)."""
        n = self.engram_world_size or self.world_size
        return int(num_per_part) * int(n)

    def _pin_and_append(self, src: torch.Tensor, dst_list: list[torch.Tensor], u8_list: list[torch.Tensor]) -> torch.Tensor:
        cpu = src.detach().to("cpu") if src.device.type != "cpu" else src.detach()
        if cpu.is_contiguous() and cpu.is_pinned():
            pin = cpu
        else:
            pin, ptr = _alloc_pinned(cpu.shape, cpu.dtype)
            pin.view(torch.uint8).view(-1).copy_(cpu.contiguous().view(torch.uint8).view(-1))
            if ptr is not None:
                self._plat_pinned_ptrs.append(ptr)
        assert pin.device.type == "cpu", f"engram staging row buffer landed on {pin.device}"
        dst_list.append(pin); u8_list.append(pin.view(torch.uint8).view(pin.shape[0], -1))
        return pin

    def _try_write_shm(
        self,
        weights: Sequence[torch.Tensor],
        sfs: Sequence[torch.Tensor] | None,
    ) -> bool:
        """Attempt same-host `/dev/shm` zero-Gloo shard sharing across peer ranks."""
        with torch.device("cpu"):
            return self._try_write_shm_impl(weights, sfs)

    def _try_write_shm_impl(
        self,
        weights: Sequence[torch.Tensor],
        sfs: Sequence[torch.Tensor] | None,
    ) -> bool:
        enp = int(self.engram_world_size or 1)
        if enp <= 1 or self.group is None or os.environ.get("DEEPINFER_MUSA_ENGRAM_SHM", "1") == "0":
            return False
        pg = cpu_group(self.group)
        if pg is None:
            return False
        import torch.distributed as dist

        pg_me = dist.get_rank(pg)
        pg_world = dist.get_world_size(pg)
        if pg_world != enp:
            return False

        # Normalize local CPU shards before collective check so _shard_sf geometry matches.
        cpu_w_u8: list[torch.Tensor] = []
        w_dtypes_shapes: list[tuple[tuple[int, ...], torch.dtype]] = []
        for w in weights:
            wc = (w.detach().to("cpu") if w.device.type != "cpu" else w.detach()).contiguous()
            w_dtypes_shapes.append((tuple(int(d) for d in wc.shape), wc.dtype))
            cpu_w_u8.append(wc.view(torch.uint8).view(wc.shape[0], -1))

        # Populate temporary weight shape holders so _shard_sf can validate n_local.
        self._weights = [torch.empty(s, dtype=dt, device="meta") for s, dt in w_dtypes_shapes]
        cpu_sf_u8: list[torch.Tensor] | None = None
        sf_dtypes_shapes: list[tuple[tuple[int, ...], torch.dtype]] = []
        if sfs is not None:
            cpu_sf_u8 = []
            for lid, sf in enumerate(sfs):
                sf_s = self._shard_sf(sf, lid)
                if sf_s.device.type != "cpu":
                    sf_s = sf_s.to("cpu", non_blocking=False)
                if sf_s.dtype != torch.int32 and sf_s.shape[-1] * sf_s.element_size() % 4 == 0:
                    sf_s = pack_ue8m0_sf(sf_s)
                sfc = sf_s.detach().contiguous()
                sf_dtypes_shapes.append((tuple(int(d) for d in sfc.shape), sfc.dtype))
                cpu_sf_u8.append(sfc.view(torch.uint8).view(sfc.shape[0], -1))
        self._weights.clear()

        my_host = socket.gethostname()
        shm_rw = os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK | os.X_OK)
        my_bytes = sum(int(t.numel()) for t in cpu_w_u8) + (sum(int(t.numel()) for t in cpu_sf_u8) if cpu_sf_u8 else 0)
        w_shapes_l = [(int(t.size(0)), int(t.size(1))) for t in cpu_w_u8]
        sf_shapes_l = [(int(t.size(0)), int(t.size(1))) for t in cpu_sf_u8] if cpu_sf_u8 is not None else []
        meta = (my_host, shm_rw, os.getpid(), time.time_ns(), my_bytes, w_shapes_l, sf_shapes_l)
        all_meta: list[Any] = [None] * enp
        dist.all_gather_object(all_meta, meta, group=pg)

        hosts_ok = all(m[0] == all_meta[0][0] and m[1] for m in all_meta)
        total_bytes = sum(int(m[4]) for m in all_meta)
        avail_bytes = 0
        if hosts_ok:
            try:
                st_vfs = os.statvfs("/dev/shm")
                avail_bytes = int(st_vfs.f_bavail) * int(st_vfs.f_frsize)
            except OSError:
                avail_bytes = 0
        can_shm = 1 if (hosts_ok and avail_bytes >= int(total_bytes * 1.15) + (64 << 20)) else 0
        agree = torch.tensor([can_shm], dtype=torch.int32, device="cpu")
        dist.all_reduce(agree, op=dist.ReduceOp.MIN, group=pg)
        if int(agree.item()) != 1:
            return False

        tag = f"deepinfer_eg_{all_meta[0][2]}_{all_meta[0][3]}"
        created_paths: list[str] = []
        opened_fds: list[int] = []
        created_mmaps: list[mmap.mmap] = []
        local_w_views: list[torch.Tensor] = []
        local_w_u8: list[torch.Tensor] = []
        local_sf_views: list[torch.Tensor] | None = [] if cpu_sf_u8 is not None else None
        local_sf_u8: list[torch.Tensor] | None = [] if cpu_sf_u8 is not None else None
        peer_w_all: list[list[torch.Tensor]] = []
        peer_sf_all: list[list[torch.Tensor] | None] = []

        def _cleanup_partial() -> None:
            local_w_views.clear()
            local_w_u8.clear()
            if local_sf_views is not None:
                local_sf_views.clear()
            if local_sf_u8 is not None:
                local_sf_u8.clear()
            peer_w_all.clear()
            peer_sf_all.clear()
            gc.collect()
            for mm in created_mmaps:
                try:
                    mm.close()
                except Exception:
                    pass
            created_mmaps.clear()
            for fd in opened_fds:
                try:
                    os.close(fd)
                except Exception:
                    pass
            opened_fds.clear()
            for p in created_paths:
                try:
                    os.unlink(p)
                except OSError:
                    pass
            created_paths.clear()

        try:
            for lid, (wt_u8, (orig_shape, orig_dt)) in enumerate(zip(cpu_w_u8, w_dtypes_shapes)):
                nb = max(1, int(wt_u8.numel()))
                p_w = f"/dev/shm/{tag}_r{pg_me}_l{lid}_w.bin"
                fd = os.open(p_w, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
                created_paths.append(p_w)
                opened_fds.append(fd)
                os.ftruncate(fd, nb)
                mm = mmap.mmap(fd, nb, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
                created_mmaps.append(mm)
                dst_u8 = torch.frombuffer(mm, dtype=torch.uint8)[: int(wt_u8.numel())].view(int(wt_u8.size(0)), int(wt_u8.size(1)))
                dst_u8.copy_(wt_u8)
                local_w_u8.append(dst_u8)
                local_w_views.append(dst_u8.view(orig_dt).view(*orig_shape))

                if cpu_sf_u8 is not None and local_sf_views is not None and local_sf_u8 is not None:
                    sft_u8 = cpu_sf_u8[lid]
                    s_shape, s_dt = sf_dtypes_shapes[lid]
                    nb_sf = max(1, int(sft_u8.numel()))
                    p_sf = f"/dev/shm/{tag}_r{pg_me}_l{lid}_sf.bin"
                    fd_sf = os.open(p_sf, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
                    created_paths.append(p_sf)
                    opened_fds.append(fd_sf)
                    os.ftruncate(fd_sf, nb_sf)
                    mm_sf = mmap.mmap(fd_sf, nb_sf, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
                    created_mmaps.append(mm_sf)
                    dst_sf_u8 = torch.frombuffer(mm_sf, dtype=torch.uint8)[: int(sft_u8.numel())].view(int(sft_u8.size(0)), int(sft_u8.size(1)))
                    dst_sf_u8.copy_(sft_u8)
                    local_sf_u8.append(dst_sf_u8)
                    local_sf_views.append(dst_sf_u8.view(s_dt).view(*s_shape))

            dist.all_reduce(torch.zeros(1, dtype=torch.int32, device="cpu"), op=dist.ReduceOp.SUM, group=pg)

            for lid in range(len(cpu_w_u8)):
                pw_l: list[torch.Tensor] = []
                psf_l: list[torch.Tensor] | None = [] if cpu_sf_u8 is not None else None
                for r in range(enp):
                    if r == pg_me:
                        pw_l.append(local_w_u8[lid])
                        if psf_l is not None and local_sf_u8 is not None:
                            psf_l.append(local_sf_u8[lid])
                    else:
                        wr, wc = all_meta[r][5][lid]
                        nb_r = max(1, wr * wc)
                        p_rw = f"/dev/shm/{tag}_r{r}_l{lid}_w.bin"
                        fd_r = os.open(p_rw, os.O_RDONLY)
                        opened_fds.append(fd_r)
                        mm_r = mmap.mmap(fd_r, nb_r, mmap.MAP_SHARED, mmap.PROT_READ)
                        created_mmaps.append(mm_r)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", UserWarning)
                            pw_l.append(torch.frombuffer(mm_r, dtype=torch.uint8)[: wr * wc].view(wr, wc))
                        if psf_l is not None:
                            sr, sc = all_meta[r][6][lid]
                            nb_rsf = max(1, sr * sc)
                            p_rsf = f"/dev/shm/{tag}_r{r}_l{lid}_sf.bin"
                            fd_rsf = os.open(p_rsf, os.O_RDONLY)
                            opened_fds.append(fd_rsf)
                            mm_rsf = mmap.mmap(fd_rsf, nb_rsf, mmap.MAP_SHARED, mmap.PROT_READ)
                            created_mmaps.append(mm_rsf)
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", UserWarning)
                                psf_l.append(torch.frombuffer(mm_rsf, dtype=torch.uint8)[: sr * sc].view(sr, sc))
                peer_w_all.append(pw_l)
                peer_sf_all.append(psf_l)

            dist.all_reduce(torch.zeros(1, dtype=torch.int32, device="cpu"), op=dist.ReduceOp.SUM, group=pg)
        except Exception as exc:
            logger.warning("HostEngramBuffer /dev/shm init failed (%s); falling back to Gloo", exc)
            _cleanup_partial()
            return False

        # Unlink files & close FDs immediately; open mmaps remain valid until destroy()/process exit.
        for fd in opened_fds:
            try:
                os.close(fd)
            except OSError:
                pass
        for p in created_paths:
            try:
                os.unlink(p)
            except OSError:
                pass

        self._weights = local_w_views
        self._weights_u8 = local_w_u8
        if local_sf_views is not None and local_sf_u8 is not None:
            self._sfs = local_sf_views
            self._sfs_u8 = local_sf_u8
            self.sf_shapes = [s for s, _ in sf_dtypes_shapes]
            self.sf_dtype = sf_dtypes_shapes[0][1] if sf_dtypes_shapes else None
            if self.num_sf_packs == 0 and self.sf_shapes:
                self.num_sf_packs = self.sf_shapes[0][-1] * self.sf_dtype.itemsize // 4
        self._shm_mmaps = created_mmaps
        self._shm_peer_w = peer_w_all
        self._shm_peer_sf = peer_sf_all
        self._shm_enabled = True
        if pg_me == 0:
            logger.info("HostEngramBuffer: /dev/shm zero-Gloo mode active (%d ranks, %.2f GiB)", enp, total_bytes / 2**30)
        return True

    def write(self, weights: Sequence[torch.Tensor], sfs: Sequence[torch.Tensor] | None = None) -> None:
        assert weights, "weights must be non-empty"
        self.destroy()
        if not self.num_entries_per_layer:
            self.num_entries_per_layer, self.hidden_size, self.dtype = [int(w.shape[0]) for w in weights], int(weights[0].shape[1]), weights[0].dtype
        assert len(weights) == len(self.num_entries_per_layer)
        self._record_shard_geometry(weights)
        if not self._try_write_shm(weights, sfs):
            for w in weights:
                assert w.ndim == 2 and int(w.shape[1]) == self.hidden_size
                self._pin_and_append(w, self._weights, self._weights_u8)
            if sfs is not None:
                assert len(sfs) == len(weights)
                self._sfs, self._sfs_u8, self.sf_shapes = [], [], []
                for lid, sf in enumerate(sfs):
                    sf = self._shard_sf(sf, lid)
                    if sf.device.type != "cpu":
                        sf = sf.to("cpu", non_blocking=False)
                    if sf.dtype != torch.int32 and sf.shape[-1] * sf.element_size() % 4 == 0:
                        sf = pack_ue8m0_sf(sf)
                    psf = self._pin_and_append(sf, self._sfs, self._sfs_u8)
                    self.sf_shapes.append(tuple(int(d) for d in psf.shape)); self.sf_dtype = psf.dtype
                if self.num_sf_packs == 0 and self.sf_shapes:
                    self.num_sf_packs = self.sf_shapes[0][-1] * self.sf_dtype.itemsize // 4
        HostEngramBuffer._active_instance = self

    def _record_shard_geometry(self, weights: Sequence[torch.Tensor]) -> None:
        """Infer global table width from the local shard, and refuse a loader/group size mismatch."""
        enp = int(self.engram_world_size or self.world_size or 1)
        if self.engram_world_size and self.world_size > 1 and enp != self.world_size:
            raise ValueError(
                f"Engram shard world size mismatch: buffer group size {self.world_size} but loader used {enp}; "
                "global-row -> (rank, local) mapping would be wrong")
        self.engram_world_size = enp
        self.padded_rows_per_layer = [self._padded_rows(int(w.shape[0])) for w in weights]
        if not self.global_rows:
            self.global_rows = list(self.padded_rows_per_layer)

    def _shard_sf(self, sf: torch.Tensor, lid: int) -> torch.Tensor:
        """Return this rank's contiguous row slice of a (possibly all-gathered) sf table."""
        n_local, enp, rank = int(self._weights[lid].shape[0]), self.engram_world_size, int(self.rank)
        rows = int(sf.shape[0])
        if rows == n_local:
            return sf
        if rows != n_local * enp:
            raise ValueError(f"layer {lid}: sf has {rows} rows, expected {n_local} (local) or {n_local * enp} (all-gathered)")
        if enp == 1:
            return sf
        start = rank * n_local
        return sf[start:start + n_local].contiguous()

    def _get_stage(self, nbytes: int) -> torch.Tensor:
        n_ring = max(4, len(self._weights) * 2)
        if not self._stages or len(self._stages) < n_ring:
            # `device="cpu"` + explicit pin: `pin_memory=True` can land on `musa:N` (T13f), and the
            # H2D staging buffer must stay host-resident (T13T2).
            self._stages = [_host_pinned_uint8(max(nbytes, 65536)) for _ in range(n_ring)]
        idx = self._stage_idx
        self._stage_idx = (idx + 1) % len(self._stages)
        if self._stages[idx].numel() < nbytes:
            self._stages[idx] = _host_pinned_uint8(max(nbytes, self._stages[idx].numel() * 2))
        return self._stages[idx]

    def ensure_graph_static(self, T: int, k_mult: int, dev: torch.device) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
        key = (int(T), int(k_mult))
        cached = self._graph_static.get(key)
        if cached is not None and (not cached or cached[0][0].device == dev):
            return cached
        bufs: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        cols = int(k_mult) * int(self.hidden_size)
        for lid in range(len(self._weights)):
            emb = torch.zeros((int(T), cols), dtype=self.dtype, device=dev)
            if self._sfs_u8 is not None:
                sfc = int(self.sf_shapes[lid][-1])
                sf_fill = 0x7F7F7F7F if self.sf_dtype == torch.int32 else 127
                sf = torch.full((int(T), int(k_mult) * sfc), sf_fill, dtype=self.sf_dtype, device=dev)
            else:
                sf = None
            bufs.append((emb, sf))
        self._graph_static[key] = bufs
        return bufs

    def _map_global_rows(self, flat: torch.Tensor, lid: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Map global hash rows to this rank's local row indices.

        Upstream `EngramBuffer.fetch` takes hashes in the global row space of each table
        (`tile_kernels/torch/engram.py:99-117` exclusive prefix-sum offsets) and returns the
        embedding rows from whichever rank owns them. Shard ownership is one contiguous block of
        the padded global row space per rank (`engram_parameters.py:27-31`):
        `owner = hash // num_per_part`, `local = hash % num_per_part`.
        Rows in the padding tail of the last shard are zero rows.

        Returns `(local_index, valid, owner)`; `valid` is None when every row is usable, else a mask
        selecting the rows to keep (negative `-1` hashes from an image-token mask, and padding).
        `owner` must be passed through to `_exchange_table`: zero padding rows decode to owner 0, so
        re-deriving the owner from the local index would misroute them.
        """
        n_local = int(self._weights[lid].shape[0])
        enp = int(self.engram_world_size or max(1, self.world_size))
        padded = int(self.padded_rows_per_layer[lid]) if self.padded_rows_per_layer else n_local * enp
        limit = min(int(self.global_rows[lid]) if self.global_rows else padded, padded)
        bad = (flat < 0) | (flat >= limit)
        if flat.numel() and bool((flat >= padded).any()):
            raise IndexError(
                f"engram hash out of range: max={int(flat.max())} but layer {lid} padded rows={padded} "
                f"(valid rows={limit}, enp={enp}, local shard={n_local}); hashes must be global row ids")
        if bool(bad.any()):
            logger.debug("engram layer %d: %d/%d rows are padding or -1", lid, int(bad.sum()), int(flat.numel()))
        safe = torch.where(bad, torch.zeros_like(flat), flat)
        per_part = max(1, padded // enp)
        owner = torch.div(safe, per_part, rounding_mode="floor")
        local = safe - owner * per_part
        return local, (None if not bool(bad.any()) else ~bad), owner

    def _exchange_table(self, rows_u8: torch.Tensor, local: torch.Tensor, valid: torch.Tensor | None,
                        owner: torch.Tensor, lid: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Fetch, from their owner ranks, every row that `local` names but this rank does not own.

        `rows_u8` is this rank's byte view of one table (weights or packed sf); ownership follows the
        global row space, `owner = global // num_per_part` (`engram_parameters.py:27-31`).
        Carried as one dense `all_gather` per table rather than `all_to_all`: the upstream worker
        group uses `gloo` (`worker/base.py:334`) and gloo implements `all_gather` but not
        `all_to_all` on CPU. Request indices are int32 so the index channel costs 4 B/row/rank;
        row bytes only move for rows that are actually remote.

        Collective: every rank calls `fetch` with the same hash count, so flag ranks without remote
        rows still take part. Returns `(row_bytes[num_remote, width], positions[num_remote])`.
        """
        enp, me = int(self.engram_world_size or 1), int(self.rank)
        if enp <= 1 or self.group is None:
            return None
        pg = cpu_group(self.group)
        if pg is None:
            return None
        import torch.distributed as dist
        n_local = int(rows_u8.size(0))
        pad = int(self.padded_rows_per_layer[lid]) if self.padded_rows_per_layer else n_local * enp
        per_part = max(1, pad // enp)
        use = valid if valid is not None else torch.ones_like(local, dtype=torch.bool)
        remote = use & (owner != me)
        pos = torch.nonzero(remote, as_tuple=False).flatten()
        # Chunk 1: per rank, how many rows it needs from each owner.
        counts = torch.zeros(enp, dtype=torch.int32)
        for r in range(enp):
            counts[r] = int((remote & (owner == r)).sum())
        all_counts = [torch.empty(enp, dtype=torch.int32) for _ in range(enp)]
        dist.all_gather(all_counts, counts, group=pg)
        # Chunk 2: request indices, padded to a common width so all_gather stays dense.
        width_idx = max(1, max(int(c.max()) for c in all_counts))
        req = torch.zeros(enp, width_idx, dtype=torch.int32)
        sel_by_owner: list[torch.Tensor] = []
        for r in range(enp):
            sel = torch.nonzero(remote & (owner == r), as_tuple=False).flatten()
            sel_by_owner.append(sel)
            if sel.numel():
                req[r, :sel.numel()] = (local[sel] % per_part).to(torch.int32)
        reqs = [torch.empty(enp, width_idx, dtype=torch.int32) for _ in range(enp)]
        dist.all_gather(reqs, req, group=pg)
        # Serve: each rank answers only the slots addressed to it, chunked by requester.
        width = int(rows_u8.size(1))
        served = []
        for r in range(enp):
            n = int(all_counts[r][me])
            idx = reqs[r][me, :n].to(torch.int64).clamp_(0, n_local - 1)
            # `idx` is a CPU index, so take only the needed rows through a CPU view of the
            # source (no full-table copy; on mismatch UVA failure surfaces immediately).
            served.append(rows_u8.detach().cpu().index_select(0, idx).reshape(-1) if n
                          else torch.zeros(0, dtype=torch.uint8))
        # Chunk 3: the row bytes, gathered back to every rank. `all_gather` needs equal lengths, and
        # answering ranks serve different row counts, so pad each answer to the global maximum.
        my_bytes = torch.cat(served)
        # `all_gather` requires the same element count on every rank. `my_bytes.numel()` is how many
        # rows *other* ranks asked this rank to serve, so it differs per rank and is not a valid local
        # pad target: the previous `max(local room, my_bytes)` let ranks disagree by a few rows and
        # gloo aborted at pair.cc:456 (op.preamble.length <= op.nbytes). Agree on one length.
        n_col = torch.stack(all_counts).sum(dim=1)  # rows each rank requested in total
        room_t = torch.tensor([max(width, int(n_col.max()) * width, int(my_bytes.numel()))],
                              dtype=torch.int64)
        dist.all_reduce(room_t, op=dist.ReduceOp.MAX, group=pg)
        padded_bytes = torch.zeros(int(room_t.item()), dtype=torch.uint8)
        padded_bytes[:my_bytes.numel()] = my_bytes
        gathered_buf = [torch.empty(padded_bytes.numel(), dtype=torch.uint8) for _ in range(enp)]
        dist.all_gather(gathered_buf, padded_bytes, group=pg)
        # Pick this rank's remote rows at each owner's requester offset, paired with matching hash positions.
        row_parts: list[torch.Tensor] = []
        pos_parts: list[torch.Tensor] = []
        for r in range(enp):
            n = int(all_counts[me][r])
            if n:
                start = sum(int(all_counts[q][r]) for q in range(me))
                row_parts.append(gathered_buf[r].view(-1, width)[start : start + n])
                pos_parts.append(sel_by_owner[r])
        if row_parts:
            return torch.cat(row_parts, dim=0), torch.cat(pos_parts, dim=0)
        return torch.empty((0, width), dtype=torch.uint8), torch.empty((0,), dtype=torch.int64)

    def _exchange_all_layers(
        self,
        plans: Sequence[tuple[int, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None]],
    ) -> list[tuple[tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor] | None]]:
        """Single batched Gloo exchange across all Engram layers and both weight & scale tables."""
        L = len(plans)
        enp, me = int(self.engram_world_size or 1), int(self.rank)
        if enp <= 1 or self.group is None:
            return [(None, None)] * L
        pg = cpu_group(self.group)
        if pg is None:
            return [(None, None)] * L
        import torch.distributed as dist

        counts = torch.zeros((L, enp), dtype=torch.int32)
        sel_by_layer: list[list[torch.Tensor]] = []
        local_idx_req: list[list[torch.Tensor]] = []
        for row_i, (lid, local, valid, owner, wu8, _sfu8) in enumerate(plans):
            n_local = int(wu8.size(0))
            pad = int(self.padded_rows_per_layer[lid]) if self.padded_rows_per_layer else n_local * enp
            per_part = max(1, pad // enp)
            use = valid if valid is not None else torch.ones_like(local, dtype=torch.bool)
            remote = use & (owner != me)
            sels: list[torch.Tensor] = []
            reqs_l: list[torch.Tensor] = []
            for r in range(enp):
                sel = torch.nonzero(remote & (owner == r), as_tuple=False).flatten()
                sels.append(sel)
                cnt = int(sel.numel())
                counts[row_i, r] = cnt
                reqs_l.append((local[sel] % per_part).to(torch.int32) if cnt else torch.empty(0, dtype=torch.int32))
            sel_by_layer.append(sels)
            local_idx_req.append(reqs_l)

        all_counts = [torch.empty((L, enp), dtype=torch.int32) for _ in range(enp)]
        dist.all_gather(all_counts, counts, group=pg)
        width_idx = max(1, max(int(c.max()) for c in all_counts))

        req = torch.zeros((L, enp, width_idx), dtype=torch.int32)
        for row_i in range(L):
            for r in range(enp):
                cnt = int(counts[row_i, r])
                if cnt:
                    req[row_i, r, :cnt] = local_idx_req[row_i][r]
        reqs = [torch.empty((L, enp, width_idx), dtype=torch.int32) for _ in range(enp)]
        dist.all_gather(reqs, req, group=pg)

        served: list[torch.Tensor] = []
        for row_i, (_lid, _local, _valid, _owner, wu8, sfu8) in enumerate(plans):
            n_local = int(wu8.size(0))
            w_cpu = wu8.detach().cpu() if wu8.device.type != "cpu" else wu8.detach()
            sf_cpu = None if sfu8 is None else (sfu8.detach().cpu() if sfu8.device.type != "cpu" else sfu8.detach())
            for r in range(enp):
                n = int(all_counts[r][row_i, me])
                if n:
                    idx = reqs[r][row_i, me, :n].to(torch.int64).clamp_(0, max(n_local - 1, 0))
                    served.append(w_cpu.index_select(0, idx).reshape(-1))
                    if sf_cpu is not None:
                        served.append(sf_cpu.index_select(0, idx).reshape(-1))

        my_bytes = torch.cat(served) if served else torch.zeros(0, dtype=torch.uint8)
        room_t = torch.tensor([max(16, int(my_bytes.numel()))], dtype=torch.int64)
        dist.all_reduce(room_t, op=dist.ReduceOp.MAX, group=pg)
        padded_bytes = torch.zeros(int(room_t.item()), dtype=torch.uint8)
        if my_bytes.numel():
            padded_bytes[: my_bytes.numel()] = my_bytes
        gathered_buf = [torch.empty(padded_bytes.numel(), dtype=torch.uint8) for _ in range(enp)]
        dist.all_gather(gathered_buf, padded_bytes, group=pg)

        cursors = [0] * enp
        out_pairs: list[tuple[tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor] | None]] = []
        for row_i, (_lid, _local, _valid, _owner, wu8, sfu8) in enumerate(plans):
            w_width = int(wu8.size(1))
            sf_width = int(sfu8.size(1)) if sfu8 is not None else 0
            row_stride = w_width + sf_width
            w_parts, sf_parts, pos_parts = [], [], []
            for r in range(enp):
                base = cursors[r]
                before_me = sum(int(all_counts[q][row_i, r]) for q in range(me))
                tot_r = before_me + sum(int(all_counts[q][row_i, r]) for q in range(me, enp))
                n = int(all_counts[me][row_i, r])
                if n:
                    cur = base + before_me * row_stride
                    wb = n * w_width
                    w_parts.append(gathered_buf[r][cur : cur + wb].view(n, w_width))
                    cur += wb
                    if sf_width > 0:
                        sb = n * sf_width
                        sf_parts.append(gathered_buf[r][cur : cur + sb].view(n, sf_width))
                    pos_parts.append(sel_by_layer[row_i][r])
                cursors[r] = base + tot_r * row_stride
            if pos_parts:
                pos = torch.cat(pos_parts, dim=0)
                w_rm = (torch.cat(w_parts, dim=0), pos)
                sf_rm = (torch.cat(sf_parts, dim=0), pos) if sf_width > 0 else None
                out_pairs.append((w_rm, sf_rm))
            else:
                out_pairs.append((None, None))
        return out_pairs

    def _fill_layer_stage(
        self,
        local: torch.Tensor,
        valid: torch.Tensor | None,
        w_rm: tuple[torch.Tensor, torch.Tensor] | None,
        sf_rm: tuple[torch.Tensor, torch.Tensor] | None,
        wu8: torch.Tensor,
        sfu8: torch.Tensor | None,
    ) -> tuple[torch.Tensor, int, int, int]:
        nsel, wb = int(local.numel()), int(local.numel()) * int(wu8.size(1))
        sf_off = (wb + 15) & ~15
        tot = wb if sfu8 is None else sf_off + nsel * int(sfu8.size(1))
        st = self._get_stage(tot)
        wst = st[:wb].view(nsel, wu8.size(1))
        torch.index_select(wu8, 0, local, out=wst)
        if sfu8 is not None:
            sfst = st[sf_off:tot].view(nsel, sfu8.size(1))
            torch.index_select(sfu8, 0, local, out=sfst)
        if w_rm is not None:
            wst[w_rm[1]] = w_rm[0]
        if sf_rm is not None:
            sfst[sf_rm[1]] = sf_rm[0]
        if valid is not None:
            wst[~valid] = 0
            if sfu8 is not None:
                sfst[~valid] = 127
        return st, wb, sf_off, tot

    def _fill_layer_stage_shm(
        self,
        lid: int,
        local: torch.Tensor,
        valid: torch.Tensor | None,
        owner: torch.Tensor,
    ) -> tuple[torch.Tensor, int, int, int]:
        wu8 = self._weights_u8[lid]
        sfu8 = self._sfs_u8[lid] if self._sfs_u8 is not None else None
        nsel, wb = int(local.numel()), int(local.numel()) * int(wu8.size(1))
        sf_off = (wb + 15) & ~15
        tot = wb if sfu8 is None else sf_off + nsel * int(sfu8.size(1))
        st = self._get_stage(tot)
        wst = st[:wb].view(nsel, wu8.size(1))
        sfst = st[sf_off:tot].view(nsel, sfu8.size(1)) if sfu8 is not None else None
        peer_w = self._shm_peer_w[lid]
        peer_sf = self._shm_peer_sf[lid] if sfu8 is not None else None
        enp = len(peer_w)

        if nsel <= 64:
            loc_l = local.tolist()
            own_l = owner.tolist()
            val_l = valid.tolist() if valid is not None else None
            for p in range(nsel):
                if val_l is not None and not val_l[p]:
                    wst[p].zero_()
                    if sfst is not None:
                        sfst[p].fill_(127)
                else:
                    r, li = own_l[p], loc_l[p]
                    pw_r = peer_w[r]
                    if li < 0 or li >= int(pw_r.size(0)):
                        li = max(0, min(li, int(pw_r.size(0)) - 1))
                    wst[p].copy_(pw_r[li])
                    if sfst is not None and peer_sf is not None:
                        sfst[p].copy_(peer_sf[r][li])
            return st, wb, sf_off, tot

        use = valid if valid is not None else torch.ones_like(local, dtype=torch.bool)
        for r in range(enp):
            mask_r = use & (owner == r)
            if bool(mask_r.any()):
                pos = torch.nonzero(mask_r, as_tuple=False).flatten()
                pw_r = peer_w[r]
                idx_r = local[pos].clamp(0, max(int(pw_r.size(0)) - 1, 0))
                wst[pos] = pw_r.index_select(0, idx_r)
                if sfst is not None and peer_sf is not None:
                    sfst[pos] = peer_sf[r].index_select(0, idx_r)
        if valid is not None:
            wst[~valid] = 0
            if sfst is not None:
                sfst[~valid] = 127
        return st, wb, sf_off, tot

    def prefetch_graph_static(self, hashes_cpu: torch.Tensor, dev: torch.device) -> None:
        assert self._weights, "HostEngramBuffer.write() must be called before prefetch_graph_static()"
        hc = hashes_cpu.detach().to(device="cpu", dtype=torch.int64)
        hc = hc.unsqueeze(0) if hc.ndim == 1 else hc
        assert hc.ndim in (2, 3) and int(hc.shape[0]) == len(self._weights), f"Bad hashes shape {tuple(hashes_cpu.shape)}"
        T = int(hc.shape[1])
        k_mult = 1 if hc.ndim == 2 else int(hc.shape[2])
        bufs = self.ensure_graph_static(T, k_mult, dev)
        if self._shm_enabled:
            for lid in range(len(self._weights)):
                flat = hc[lid].reshape(-1)
                local, valid, owner = self._map_global_rows(flat, lid)
                st, wb, sf_off, tot = self._fill_layer_stage_shm(lid, local, valid, owner)
                emb_gpu, sf_gpu = bufs[lid]
                emb_gpu.view(torch.uint8).reshape(-1).copy_(st[:wb], non_blocking=True)
                if sf_gpu is not None:
                    sf_gpu.view(torch.uint8).reshape(-1).copy_(st[sf_off:tot], non_blocking=True)
            return
        plans = []
        for lid in range(len(self._weights)):
            flat = hc[lid].reshape(-1)
            local, valid, owner = self._map_global_rows(flat, lid)
            wu8, sfu8 = self._weights_u8[lid], (self._sfs_u8[lid] if self._sfs_u8 is not None else None)
            plans.append((lid, local, valid, owner, wu8, sfu8))
        exch = (
            self._exchange_all_layers(plans)
            if os.environ.get("DEEPINFER_MUSA_ENGRAM_BATCH_EXCHANGE", "1") != "0"
            else [
                (
                    self._exchange_table(wu8, local, valid, owner, lid),
                    self._exchange_table(sfu8, local, valid, owner, lid) if sfu8 is not None else None,
                )
                for (lid, local, valid, owner, wu8, sfu8) in plans
            ]
        )
        for (lid, local, valid, _owner, wu8, sfu8), (w_rm, sf_rm) in zip(plans, exch):
            st, wb, sf_off, tot = self._fill_layer_stage(local, valid, w_rm, sf_rm, wu8, sfu8)
            emb_gpu, sf_gpu = bufs[lid]
            emb_gpu.view(torch.uint8).reshape(-1).copy_(st[:wb], non_blocking=True)
            if sf_gpu is not None:
                sf_gpu.view(torch.uint8).reshape(-1).copy_(st[sf_off:tot], non_blocking=True)

    def fetch(self, hashes: torch.Tensor, use_tma_aligned_col_major_sf: bool = True,
              device: torch.device | str | None = None) -> list[Callable[[], Any]]:
        assert self._weights, "HostEngramBuffer.write() must be called before fetch()"
        if use_tma_aligned_col_major_sf and not self._warned_tma:
            logger.warning("TMA col-major sf unsupported on MUSA; falling back to row-major contiguous sf"); self._warned_tma = True
        dev = torch.device(device) if device is not None else (hashes.device if hashes.device.type != "cpu" else (
            self._device or (torch.device("musa", torch.musa.current_device()) if getattr(torch, "musa", None) and torch.musa.is_available() else torch.device("cpu"))))
        capturing = (dev.type == "musa" and hasattr(torch, "musa") and torch.musa.is_current_stream_capturing())
        if capturing:
            assert hashes.ndim in (2, 3) and int(hashes.shape[0]) == len(self._weights), f"Bad hashes shape {tuple(hashes.shape)}"
            T = int(hashes.shape[1])
            k_mult = 1 if hashes.ndim == 2 else int(hashes.shape[2])
            bufs = self.ensure_graph_static(T, k_mult, dev)
            return [lambda _b=b: (_b[0] if _b[1] is None else _b) for b in bufs]

        hc = hashes.detach().to(device="cpu", dtype=torch.int64)
        hc = hc.unsqueeze(0) if hc.ndim == 1 else hc
        assert hc.ndim in (2, 3) and int(hc.shape[0]) == len(self._weights), f"Bad hashes shape {tuple(hashes.shape)}"
        prefix, k_mult = ((int(hc.shape[1]),), 1) if hc.ndim == 2 else ((int(hc.shape[1]),), int(hc.shape[2]))
        if self._capturing_warmup and dev.type == "musa":
            self.ensure_graph_static(prefix[0], k_mult, dev)
        if self._shm_enabled:
            hooks: list[Callable[[], Any]] = []
            for lid in range(len(self._weights)):
                flat = hc[lid].reshape(-1)
                local, valid, owner = self._map_global_rows(flat, lid)
                sfc = self.sf_shapes[lid][-1] if self._sfs_u8 is not None else 0
                has_sf = self._sfs_u8 is not None

                def _hook_shm(_lid=lid, _s=local, _v=valid, _o=owner, _sfc=sfc, _hsf=has_sf) -> Any:
                    st, wb, sf_off, tot = self._fill_layer_stage_shm(_lid, _s, _v, _o)
                    db = st[:tot].to(dev, non_blocking=True)
                    emb = db[:wb].view(self.dtype).view(*prefix, k_mult * self.hidden_size)
                    return emb if not _hsf else (emb, db[sf_off:tot].view(self.sf_dtype).view(*prefix, k_mult * _sfc))
                hooks.append(_hook_shm)
            return hooks
        plans = []
        for lid in range(len(self._weights)):
            flat = hc[lid].reshape(-1)
            local, valid, owner = self._map_global_rows(flat, lid)
            wu8, sfu8 = self._weights_u8[lid], (self._sfs_u8[lid] if self._sfs_u8 is not None else None)
            # T13f: the hook copies into pinned host staging and then does one H2D; a device-side
            # source or index cannot be mixed with that (`Index should be on GPU device`). Say so
            # here instead of letting MUSA report it mid-collective.
            for _name, _t in (("weight rows", wu8), ("sf rows", sfu8), ("index", local)):
                if _t is not None and _t.device.type != "cpu":
                    raise RuntimeError(
                        f"engram layer {lid}: {_name} is on {_t.device}, but the host staging path "
                        "requires host-resident rows and a CPU index (see engram_buffer.patch_engram_sf_host)")
            plans.append((lid, local, valid, owner, wu8, sfu8))
        exch = (
            self._exchange_all_layers(plans)
            if os.environ.get("DEEPINFER_MUSA_ENGRAM_BATCH_EXCHANGE", "1") != "0"
            else [
                (
                    self._exchange_table(wu8, local, valid, owner, lid),
                    self._exchange_table(sfu8, local, valid, owner, lid) if sfu8 is not None else None,
                )
                for (lid, local, valid, owner, wu8, sfu8) in plans
            ]
        )
        hooks: list[Callable[[], Any]] = []
        for (lid, local, valid, _owner, wu8, sfu8), (w_rm, sf_rm) in zip(plans, exch):
            sfc = self.sf_shapes[lid][-1] if self._sfs_u8 is not None else 0

            def _hook(_s=local, _v=valid, _wrm=w_rm, _srm=sf_rm, _wu8=wu8, _sfu8=sfu8, _sfc=sfc) -> Any:
                st, wb, sf_off, tot = self._fill_layer_stage(_s, _v, _wrm, _srm, _wu8, _sfu8)
                db = st[:tot].to(dev, non_blocking=True)
                emb = db[:wb].view(self.dtype).view(*prefix, k_mult * self.hidden_size)
                return emb if _sfu8 is None else (emb, db[sf_off:tot].view(self.sf_dtype).view(*prefix, k_mult * _sfc))
            hooks.append(_hook)
        return hooks

    def destroy(self) -> None:
        self._graph_static.clear()
        if self._plat_pinned_ptrs:
            plat = get_platform()
            for ptr in self._plat_pinned_ptrs:
                plat.unpin_host_memory(ptr)
            self._plat_pinned_ptrs.clear()
        self._weights.clear(); self._weights_u8.clear(); self._sfs = self._sfs_u8 = None; self.sf_shapes.clear()
        self._shm_peer_w.clear(); self._shm_peer_sf.clear()
        self._shm_enabled = False
        if self._shm_mmaps:
            gc.collect()
            for mm in self._shm_mmaps:
                try:
                    mm.close()
                except BufferError:
                    gc.collect()
                    mm.close()
            self._shm_mmaps.clear()

EngramBuffer = HostEngramBuffer

def register(registry: Any) -> Any:
    """Register HostEngramBuffer under deep_ep.EngramBuffer."""
    if hasattr(registry, "register") and callable(registry.register):
        registry.register("deep_ep.EngramBuffer", HostEngramBuffer)
    elif callable(registry):
        registry("deep_ep.EngramBuffer", HostEngramBuffer)
    else:
        registry["deep_ep.EngramBuffer"] = HostEngramBuffer
    return HostEngramBuffer

__all__ = ["HostEngramBuffer", "EngramBuffer", "cpu_group", "pack_ue8m0_sf", "unpack_ue8m0_sf", "register"]
