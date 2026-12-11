"""Host-resident EngramBuffer shim with pinned H2D gather for MUSA (T9b)."""
from __future__ import annotations
from collections.abc import Callable, Sequence
import logging
from typing import Any
import torch
from deepinfer.platform import get_platform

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
    u8 = sf.contiguous().view(torch.uint8)
    if sf.dtype == torch.int32:
        u8 = u8.view(*sf.shape[:-1], sf.shape[-1] * 4)
    return torch.ldexp(torch.ones_like(u8, dtype=torch.float32), u8.to(torch.int32) - 127)

def _alloc_pinned(shape: Sequence[int], dtype: torch.dtype) -> tuple[torch.Tensor, int | None]:
    nbytes = dtype.itemsize
    for d in shape:
        nbytes *= int(d)
    try:
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True).view(dtype).view(*shape), None
    except Exception:
        t = torch.empty(tuple(shape), dtype=dtype, device="cpu")
        return t, (t.data_ptr() if get_platform().pin_host_memory(t) else None)

class HostEngramBuffer:
    """Host-pinned Engram store using CPU index_select + single pinned H2D gather."""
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
        self.hidden_size = self.max_num_tokens = self.num_entries_per_token = self.num_sf_packs = self._stage_idx = 0
        self.dtype = self.sf_dtype = None
        self.sf_shapes: list[tuple[int, ...]] = []
        self._weights, self._weights_u8, self._plat_pinned_ptrs, self._stages = [], [], [], []
        self._sfs = self._sfs_u8 = None
        self._warned_tma = self._warned_multirank = False

    def set_config(self, num_entries_per_layer: Sequence[int], hidden_size: int, max_num_tokens: int,
                   num_entries_per_token: int, dtype: torch.dtype, num_sf_packs: int = 0) -> None:
        self.num_entries_per_layer = [int(n) for n in num_entries_per_layer]
        self.hidden_size, self.max_num_tokens = int(hidden_size), int(max_num_tokens)
        self.num_entries_per_token, self.dtype, self.num_sf_packs = int(num_entries_per_token), dtype, int(num_sf_packs)

    def _pin_and_append(self, src: torch.Tensor, dst_list: list[torch.Tensor], u8_list: list[torch.Tensor]) -> torch.Tensor:
        cpu = src.detach().to("cpu") if src.device.type != "cpu" else src.detach()
        if cpu.is_contiguous() and cpu.is_pinned():
            pin = cpu
        else:
            pin, ptr = _alloc_pinned(cpu.shape, cpu.dtype)
            pin.view(torch.uint8).view(-1).copy_(cpu.contiguous().view(torch.uint8).view(-1))
            if ptr is not None:
                self._plat_pinned_ptrs.append(ptr)
        dst_list.append(pin); u8_list.append(pin.view(torch.uint8).view(pin.shape[0], -1))
        return pin

    def write(self, weights: Sequence[torch.Tensor], sfs: Sequence[torch.Tensor] | None = None) -> None:
        assert weights, "weights must be non-empty"
        self.destroy()
        if not self.num_entries_per_layer:
            self.num_entries_per_layer, self.hidden_size, self.dtype = [int(w.shape[0]) for w in weights], int(weights[0].shape[1]), weights[0].dtype
        assert len(weights) == len(self.num_entries_per_layer)
        for w in weights:
            assert w.ndim == 2 and int(w.shape[1]) == self.hidden_size
            self._pin_and_append(w, self._weights, self._weights_u8)
        if sfs is not None:
            assert len(sfs) == len(weights)
            self._sfs, self._sfs_u8, self.sf_shapes = [], [], []
            for sf in sfs:
                if sf.dtype != torch.int32 and sf.shape[-1] * sf.element_size() % 4 == 0:
                    sf = pack_ue8m0_sf(sf)
                psf = self._pin_and_append(sf, self._sfs, self._sfs_u8)
                self.sf_shapes.append(tuple(int(d) for d in psf.shape)); self.sf_dtype = psf.dtype
            if self.num_sf_packs == 0 and self.sf_shapes:
                self.num_sf_packs = self.sf_shapes[0][-1] * self.sf_dtype.itemsize // 4

    def _get_stage(self, nbytes: int) -> torch.Tensor:
        if not self._stages:
            self._stages = [torch.empty(max(nbytes, 65536), dtype=torch.uint8, pin_memory=True) for _ in range(4)]
        idx = self._stage_idx; self._stage_idx = (idx + 1) & 3
        if self._stages[idx].numel() < nbytes:
            self._stages[idx] = torch.empty(max(nbytes, self._stages[idx].numel() * 2), dtype=torch.uint8, pin_memory=True)
        return self._stages[idx]

    def fetch(self, hashes: torch.Tensor, use_tma_aligned_col_major_sf: bool = True,
              device: torch.device | str | None = None) -> list[Callable[[], Any]]:
        assert self._weights, "HostEngramBuffer.write() must be called before fetch()"
        if use_tma_aligned_col_major_sf and not self._warned_tma:
            logger.warning("TMA col-major sf unsupported on MUSA; falling back to row-major contiguous sf"); self._warned_tma = True
        if self.world_size > 1 and not self._warned_multirank:
            logger.warning("Multi-rank EngramBuffer fetch/reduce not implemented (world=%d); local shard only", self.world_size); self._warned_multirank = True
        dev = torch.device(device) if device is not None else (hashes.device if hashes.device.type != "cpu" else (
            self._device or (torch.device("musa", torch.musa.current_device()) if getattr(torch, "musa", None) and torch.musa.is_available() else torch.device("cpu"))))
        hc = hashes.detach().to(device="cpu", dtype=torch.int64)
        hc = hc.unsqueeze(0) if hc.ndim == 1 else hc
        assert hc.ndim in (2, 3) and int(hc.shape[0]) == len(self._weights), f"Bad hashes shape {tuple(hashes.shape)}"
        prefix, k_mult = ((int(hc.shape[1]),), 1) if hc.ndim == 2 else ((int(hc.shape[1]),), int(hc.shape[2]))
        hooks: list[Callable[[], Any]] = []
        for lid in range(len(self._weights)):
            flat = hc[lid].reshape(-1); neg = bool((flat < 0).any())
            valid, safe = ((flat >= 0), flat.clamp(min=0)) if neg else (None, flat)
            wu8, sfu8 = self._weights_u8[lid], (self._sfs_u8[lid] if self._sfs_u8 is not None else None)
            sfc = self.sf_shapes[lid][-1] if self._sfs_u8 is not None else 0

            def _hook(_s=safe, _v=valid, _neg=neg, _wu8=wu8, _sfu8=sfu8, _sfc=sfc) -> Any:
                nsel, wb = int(_s.numel()), int(_s.numel()) * int(_wu8.size(1))
                sf_off = (wb + 15) & ~15
                tot = wb if _sfu8 is None else sf_off + nsel * int(_sfu8.size(1))
                st = self._get_stage(tot); wst = st[:wb].view(nsel, _wu8.size(1))
                torch.index_select(_wu8, 0, _s, out=wst)
                if _sfu8 is not None:
                    sfst = st[sf_off:tot].view(nsel, _sfu8.size(1))
                    torch.index_select(_sfu8, 0, _s, out=sfst)
                if _neg and _v is not None:
                    wst[~_v] = 0
                    if _sfu8 is not None:
                        sfst[~_v] = 127
                db = st[:tot].to(dev, non_blocking=True)
                emb = db[:wb].view(self.dtype).view(*prefix, k_mult * self.hidden_size)
                return emb if _sfu8 is None else (emb, db[sf_off:tot].view(self.sf_dtype).view(*prefix, k_mult * _sfc))
            hooks.append(_hook)
        return hooks

    def destroy(self) -> None:
        if self._plat_pinned_ptrs:
            plat = get_platform()
            for ptr in self._plat_pinned_ptrs:
                plat.unpin_host_memory(ptr)
            self._plat_pinned_ptrs.clear()
        self._weights.clear(); self._weights_u8.clear(); self._sfs = self._sfs_u8 = None; self.sf_shapes.clear()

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

__all__ = ["HostEngramBuffer", "EngramBuffer", "pack_ue8m0_sf", "unpack_ue8m0_sf", "register"]
