"""Native MP31 MXFP4 MegaMoE wrapper (SWAR112-in-SMEM + 8-GPU MTLink P2P IPC).

Copyright / Attribution:
- Native .mu/.hpp kernels derive from Apache-2.0 MooreThreads/mate (v0.2.8.post3)
  and BSD-3-Clause MUTLASS, extended for direct MXFP4 SWAR112 unpacking inside SMEM.
"""

from __future__ import annotations

import ctypes
import os
from typing import Any

import torch
import torch.distributed as dist

_LIB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "csrc", "_mp31_mega_moe.so")
_LIB = None
_LIB_TRIED = False

_SYM_LAYOUT_MAX_TOKENS = 256
_DECODE_MAX_TOKENS = 128
_DECODE_SWAR112_INV_SCALE = 1.0 / 64.0  # 2^-6 cancels EXP_SHIFT=+6
_BSF_SWAR_CACHE: dict[tuple[int, int, int, int], bool] = {}


class _RawBufStub:
    """Lightweight buffer metadata stub for raw musaMalloc IPC allocations."""

    def __init__(self, nbytes: int) -> None:
        self.nbytes = int(nbytes)


def _load_lib() -> ctypes.CDLL | None:
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    if not os.path.exists(_LIB_PATH):
        return None
    lib = ctypes.CDLL(_LIB_PATH)
    lib.mp31_mega_moe_alloc_buffer.argtypes = [ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
    lib.mp31_mega_moe_alloc_buffer.restype = ctypes.c_int
    lib.mp31_mega_moe_free_buffer.argtypes = [ctypes.c_int64, ctypes.c_int]
    lib.mp31_mega_moe_free_buffer.restype = ctypes.c_int
    lib.mp31_mega_moe_get_layout.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
    ]
    lib.mp31_mega_moe_get_layout.restype = ctypes.c_int
    lib.mp31_mega_moe_get_ipc_handle_size.argtypes = []
    lib.mp31_mega_moe_get_ipc_handle_size.restype = ctypes.c_int
    lib.mp31_mega_moe_get_ipc_handle.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mp31_mega_moe_get_ipc_handle.restype = ctypes.c_int
    lib.mp31_mega_moe_open_ipc_handles.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.mp31_mega_moe_open_ipc_handles.restype = ctypes.c_int
    lib.mp31_mega_moe_close_ipc_handles.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.mp31_mega_moe_close_ipc_handles.restype = ctypes.c_int
    lib.mp31_mega_moe_prepare_inputs.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_void_p,
    ]
    lib.mp31_mega_moe_prepare_inputs.restype = ctypes.c_int
    lib.mp31_mxfp4_mega_moe_run_decode.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.mp31_mxfp4_mega_moe_run_decode.restype = ctypes.c_int
    _LIB = lib
    return _LIB


def is_available() -> bool:
    return _load_lib() is not None


def _stream_ptr(device: torch.device) -> int:
    stream = torch.musa.current_stream(device.index if device.index is not None else 0)
    return int(getattr(stream, "musa_stream", 0) or getattr(stream, "cuda_stream", 0) or 0)


def _tensor_version_safe(t: torch.Tensor) -> int:
    is_inf = getattr(t, "is_inference", None)
    if is_inf is not None and is_inf():
        return -1
    try:
        return int(getattr(t, "_version", 0))
    except RuntimeError:
        return -1


def is_mxfp4_swar112_weight_safe(b_sf: torch.Tensor) -> bool:
    """Validate weight scale_inv codes strictly lie in [0..127] (cached, graph-safe)."""
    key = (int(b_sf.data_ptr()), int(b_sf.numel()), int(b_sf.device.index or 0), _tensor_version_safe(b_sf))
    cached = _BSF_SWAR_CACHE.get(key)
    if cached is not None:
        return cached
    if torch.musa.is_current_stream_capturing():
        return False

    if len(_BSF_SWAR_CACHE) > 4096:
        _BSF_SWAR_CACHE.clear()

    with torch.no_grad():
        if b_sf.dtype == torch.int32:
            if b_sf.dim() == 3 and b_sf.stride(-1) != 1 and b_sf.stride(-2) == 1:
                u8 = b_sf.transpose(-1, -2).contiguous().view(torch.uint8)
            else:
                u8 = b_sf.contiguous().view(torch.uint8)
        else:
            u8 = b_sf.view(torch.uint8)
        mx = int(u8.max().item())
    ok = mx <= 127
    _BSF_SWAR_CACHE[key] = ok
    return ok


class MusaMegaMoESymmBuffer:
    """Symmetric P2P IPC buffer + DeepInfer SymmBuffer contract wrapper for MTT S5000."""

    def __init__(
        self,
        group: dist.ProcessGroup | None,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        *,
        num_shared_experts: int = 0,
        mma_type: str = "fp8xfp4",
        activation: str = "swiglu",
        use_fp8_dispatch: bool = True,
        base: MusaMegaMoESymmBuffer | None = None,
        device: torch.device | str = "musa",
    ) -> None:
        del num_shared_experts, mma_type, use_fp8_dispatch
        lib = _load_lib()
        if lib is None:
            raise RuntimeError(f"_mp31_mega_moe.so not found at {_LIB_PATH}; run scripts/build_musa_kernels.sh")

        self.group = group
        self.world = int(group.size()) if group is not None else 1
        self.rank = int(group.rank()) if group is not None else 0
        self.num_experts = int(num_experts)
        self.num_max_tokens_per_rank = int(num_max_tokens_per_rank)
        self.num_topk = int(num_topk)
        self.hidden = int(hidden)
        self.intermediate_hidden = int(intermediate_hidden)
        self.activation = activation
        self._destroyed = False
        self._owns_ipc = False
        self._fallback_ep = None
        self._global_weight_ok_cache: dict[tuple[int, int, int, int], bool] = {}
        self._ipc_raw_ptr = 0
        self._ipc_device_id = -1

        dev = torch.device(device)
        dev_idx = dev.index if dev.index is not None else torch.musa.current_device()
        same_ipc_spec = (
            base is not None
            and getattr(base, "_ipc_raw_ptr", 0) != 0
            and base.world == self.world
            and base.num_experts == self.num_experts
            and base.num_topk == self.num_topk
            and base.hidden == self.hidden
            and base.intermediate_hidden == self.intermediate_hidden
        )
        if same_ipc_spec:
            self._ipc_owner = base._ipc_owner
            self._ipc_raw_ptr = base._ipc_raw_ptr
            self._ipc_device_id = base._ipc_device_id
            self.ptrs_cpu = base.ptrs_cpu
            self.ipc_offsets = base.ipc_offsets
            self.ipc_num_bytes = base.ipc_num_bytes
        else:
            out_bytes = ctypes.c_int64(0)
            offsets = (ctypes.c_int64 * 10)()
            rc = lib.mp31_mega_moe_get_layout(
                self.world,
                self.num_experts,
                _SYM_LAYOUT_MAX_TOKENS,
                self.num_topk,
                self.hidden,
                self.intermediate_hidden,
                ctypes.byref(out_bytes),
                offsets,
            )
            if rc != 0:
                raise RuntimeError(f"mp31_mega_moe_get_layout failed with rc={rc}")
            self.ipc_num_bytes = int(out_bytes.value)
            self.ipc_offsets = [int(offsets[i]) for i in range(10)]
            raw_ptr = ctypes.c_int64(0)
            rc_alloc = lib.mp31_mega_moe_alloc_buffer(self.ipc_num_bytes, int(dev_idx), ctypes.byref(raw_ptr))
            if rc_alloc != 0 or int(raw_ptr.value) == 0:
                raise RuntimeError(
                    f"mp31_mega_moe_alloc_buffer failed rc={rc_alloc}, bytes={self.ipc_num_bytes}, dev={dev_idx}"
                )
            self._ipc_raw_ptr = int(raw_ptr.value)
            self._ipc_device_id = int(dev_idx)
            local_ptr = self._ipc_raw_ptr

            if self.world == 1:
                self.ptrs_cpu = torch.tensor([local_ptr], dtype=torch.int64, device="cpu")
            else:
                assert group is not None
                hsize = int(lib.mp31_mega_moe_get_ipc_handle_size())
                if hsize <= 0:
                    lib.mp31_mega_moe_free_buffer(self._ipc_raw_ptr, self._ipc_device_id)
                    self._ipc_raw_ptr = 0
                    raise RuntimeError(f"mp31_mega_moe_get_ipc_handle_size failed hsize={hsize}")
                local_handle = torch.empty(hsize, dtype=torch.uint8, device="cpu")
                rc_h = lib.mp31_mega_moe_get_ipc_handle(local_ptr, local_handle.data_ptr())
                if rc_h != 0:
                    lib.mp31_mega_moe_free_buffer(self._ipc_raw_ptr, self._ipc_device_id)
                    self._ipc_raw_ptr = 0
                    raise RuntimeError(f"mp31_mega_moe_get_ipc_handle failed rc={rc_h}")
                gathered: list[bytes | None] = [None] * self.world
                dist.all_gather_object(gathered, bytes(local_handle.tolist()), group=group)
                handles = torch.empty((self.world, hsize), dtype=torch.uint8, device="cpu")
                for i, hbytes in enumerate(gathered):
                    assert hbytes is not None and len(hbytes) == hsize
                    handles[i].copy_(torch.tensor(list(hbytes), dtype=torch.uint8, device="cpu"))
                self.ptrs_cpu = torch.empty(self.world, dtype=torch.int64, device="cpu")
                rc_open = lib.mp31_mega_moe_open_ipc_handles(
                    handles.data_ptr(), hsize, local_ptr, self.rank, self.world, self.ptrs_cpu.data_ptr()
                )
                if rc_open != 0:
                    lib.mp31_mega_moe_free_buffer(self._ipc_raw_ptr, self._ipc_device_id)
                    self._ipc_raw_ptr = 0
                    raise RuntimeError(f"mp31_mega_moe_open_ipc_handles failed rc={rc_open}")
                dist.barrier(group=group)
            torch.musa.synchronize(dev)
            self._ipc_owner = self
            self._owns_ipc = True
            if base is not None and self.rank == 0:
                import logging

                logging.getLogger(__name__).info(
                    "Created standalone MusaMegaMoESymmBuffer for spec=(world=%d, E=%d, topk=%d, H=%d, inter=%d), ipc_bytes=%.2f MiB",
                    self.world,
                    self.num_experts,
                    self.num_topk,
                    self.hidden,
                    self.intermediate_hidden,
                    self.ipc_num_bytes / (1024.0 * 1024.0),
                )

        # IPC input region base pointers (for T <= _DECODE_MAX_TOKENS)
        base_addr = self._ipc_raw_ptr
        self.ipc_x_ptr = base_addr + self.ipc_offsets[0]
        self.ipc_x_sf_ptr = base_addr + self.ipc_offsets[1]
        self.ipc_topk_idx_ptr = base_addr + self.ipc_offsets[2]
        self.ipc_topk_w_ptr = base_addr + self.ipc_offsets[3]

        # Engine-facing buffers sized for `num_max_tokens_per_rank` (used by mega_mhc / mlp.py).
        # `x_sf` matches DeepInfer's gk=32 packed UE8M0 contract (dtype=int32, shape=[M, H//128]).
        if (
            base is not None
            and getattr(base, "num_max_tokens_per_rank", 0) >= self.num_max_tokens_per_rank
            and getattr(base, "hidden", -1) == self.hidden
            and getattr(base, "num_topk", -1) == self.num_topk
        ):
            self.buffer = base.buffer
            self.x = base.x[: self.num_max_tokens_per_rank]
            self.x_sf = base.x_sf[: self.num_max_tokens_per_rank]
            self.shared_l1_acts_sf = base.shared_l1_acts_sf[: self.num_max_tokens_per_rank]
            self.topk_idx = base.topk_idx[: self.num_max_tokens_per_rank]
            self.topk_weights = base.topk_weights[: self.num_max_tokens_per_rank]
        else:
            self.buffer = _RawBufStub(self.ipc_num_bytes)  # keeps userbuffer log (`buffer.nbytes`) representative
            self.x = torch.empty((self.num_max_tokens_per_rank, self.hidden), dtype=torch.float8_e4m3fn, device=dev)
            self.x_sf = torch.empty((self.num_max_tokens_per_rank, self.hidden // 128), dtype=torch.int32, device=dev)
            # Allocate shared_l1_acts_sf in M-major layout aligned to 128 rows so norm.py's extra_sf_out contract
            # holds whenever Layer 0 / eager prefill falls back to TileLang RMSNorm.
            shared_rows = ((self.num_max_tokens_per_rank + 127) // 128) * 128
            self.shared_l1_acts_sf = torch.empty(
                (self.hidden // 128, shared_rows), dtype=torch.int32, device=dev
            ).mT[: self.num_max_tokens_per_rank]
            self.topk_idx = torch.empty((self.num_max_tokens_per_rank, self.num_topk), dtype=torch.int64, device=dev)
            self.topk_weights = torch.empty((self.num_max_tokens_per_rank, self.num_topk), dtype=torch.float32, device=dev)

    def _can_run_decode_structure(
        self,
        num_tokens: int,
        l1_weight: torch.Tensor,
        l2_weight: torch.Tensor,
        x_fp8: torch.Tensor,
        x_sf: torch.Tensor,
    ) -> bool:
        if num_tokens < 0 or num_tokens > _DECODE_MAX_TOKENS:
            return False
        if _load_lib() is None or self._ipc_raw_ptr == 0 or x_fp8.device.type != "musa":
            return False
        if (self.world, self.num_experts, self.num_topk, self.hidden, self.intermediate_hidden) not in (
            (8, 384, 6, 5120, 2304),
            (8, 416, 6, 5120, 2304),
            (8, 128, 3, 5120, 2304),
            (8, 160, 3, 5120, 2304),
            (1, 48, 6, 5120, 2304),
        ):
            return False
        if not (l1_weight.is_contiguous() and l2_weight.is_contiguous()):
            return False
        if not (x_fp8.is_contiguous() and x_sf.dim() == 2):
            return False
        return True

    def can_run_decode(
        self,
        num_tokens: int,
        l1_weight: torch.Tensor,
        l1_sf: torch.Tensor,
        l2_weight: torch.Tensor,
        l2_sf: torch.Tensor,
        x_fp8: torch.Tensor,
        x_sf: torch.Tensor,
    ) -> bool:
        if not self._can_run_decode_structure(num_tokens, l1_weight, l2_weight, x_fp8, x_sf):
            return False
        return is_mxfp4_swar112_weight_safe(l1_sf) and is_mxfp4_swar112_weight_safe(l2_sf)

    def resolve_use_decode(
        self,
        num_tokens: int,
        l1_weight: torch.Tensor,
        l1_sf: torch.Tensor,
        l2_weight: torch.Tensor,
        l2_sf: torch.Tensor,
        x_fp8: torch.Tensor,
        x_sf: torch.Tensor,
        capturing: bool,
    ) -> bool:
        """Unanimously decide Decode MegaMoE vs EPBuffer, caching cross-rank weight safety for graph capture."""
        cheap_ok = self._can_run_decode_structure(num_tokens, l1_weight, l2_weight, x_fp8, x_sf)
        wkey = (int(l1_sf.data_ptr()), int(l2_sf.data_ptr()), _tensor_version_safe(l1_sf), _tensor_version_safe(l2_sf))
        global_w_ok = self._global_weight_ok_cache.get(wkey)
        if global_w_ok is None:
            if capturing:
                return False
            local_w_ok = is_mxfp4_swar112_weight_safe(l1_sf) and is_mxfp4_swar112_weight_safe(l2_sf)
            if self.group is not None and self.world > 1:
                flag = torch.tensor([0 if local_w_ok else 1], dtype=torch.int32, device=x_fp8.device)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.group)
                global_w_ok = int(flag.item()) == 0
            else:
                global_w_ok = local_w_ok
            if len(self._global_weight_ok_cache) > 1024:
                self._global_weight_ok_cache.clear()
            self._global_weight_ok_cache[wkey] = global_w_ok

        local_step_ok = cheap_ok and global_w_ok
        if not capturing and self.group is not None and self.world > 1:
            flag = torch.tensor([0 if local_step_ok else 1], dtype=torch.int32, device=x_fp8.device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.group)
            return int(flag.item()) == 0
        return local_step_ok

    def get_fallback_ep_buffer(self) -> Any:
        if self._fallback_ep is None:
            from deepinfer.musa_ops.shims.deep_ep_shim import EPBuffer

            self._fallback_ep = EPBuffer(
                group=self.group,
                num_max_tokens_per_rank=self.num_max_tokens_per_rank,
                hidden=self.hidden,
                num_topk=self.num_topk,
                use_fp8_dispatch=True,
                allow_hybrid_mode=True,
                explicitly_destroy=True,
            )
        return self._fallback_ep

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        lib = _load_lib()
        if self._owns_ipc and lib is not None and self.ptrs_cpu is not None and self.world > 1:
            try:
                torch.musa.synchronize()
            except Exception:
                pass
            lib.mp31_mega_moe_close_ipc_handles(self.ptrs_cpu.data_ptr(), self.rank, self.world)
        if self._owns_ipc and lib is not None and self._ipc_raw_ptr != 0:
            try:
                lib.mp31_mega_moe_free_buffer(self._ipc_raw_ptr, self._ipc_device_id)
            except Exception:
                pass
        self._ipc_raw_ptr = 0
        if self._fallback_ep is not None:
            try:
                self._fallback_ep.destroy()
            except Exception:
                pass
            self._fallback_ep = None
        if getattr(self, "_global_weight_ok_cache", None) is not None:
            self._global_weight_ok_cache.clear()
        self.buffer = None
        self.ptrs_cpu = None
        self.x = None
        self.x_sf = None
        self.shared_l1_acts_sf = None
        self.topk_idx = None
        self.topk_weights = None
        self.group = None

    def __del__(self) -> None:
        try:
            self.destroy()
        except Exception:
            pass


def mxfp4_mega_moe_decode(
    out: torch.Tensor,
    l1_w: torch.Tensor,
    l1_sf: torch.Tensor,
    l2_w: torch.Tensor,
    l2_sf: torch.Tensor,
    sym_buffer: MusaMegaMoESymmBuffer,
    *,
    x_fp8: torch.Tensor | None = None,
    x_sf: torch.Tensor | None = None,
    topk_idx: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    activation_clamp: float | None = None,
) -> bool:
    lib = _load_lib()
    if lib is None or sym_buffer._ipc_raw_ptr == 0:
        return False
    T = int(out.shape[0])
    if T > _DECODE_MAX_TOKENS:
        return False

    x_in = sym_buffer.x[:T] if x_fp8 is None else x_fp8
    sf_in = sym_buffer.x_sf[:T] if x_sf is None else x_sf
    idx_in = sym_buffer.topk_idx[:T] if topk_idx is None else topk_idx
    w_in = sym_buffer.topk_weights[:T] if topk_weights is None else topk_weights

    if not sym_buffer.can_run_decode(T, l1_w, l1_sf, l2_w, l2_sf, x_in, sf_in):
        return False
    if idx_in.dtype != torch.int64:
        idx_in = idx_in.to(torch.int64)
    if w_in.dtype != torch.float32:
        w_in = w_in.to(torch.float32)

    stream_ptr = _stream_ptr(out.device)
    if T > 0:
        rc_prep = lib.mp31_mega_moe_prepare_inputs(
            x_in.data_ptr(),
            sf_in.data_ptr(),
            int(sf_in.stride(0)),
            int(sf_in.stride(1)),
            1 if sf_in.dtype == torch.int32 else 0,
            idx_in.data_ptr(),
            w_in.data_ptr(),
            sym_buffer.ipc_x_ptr,
            sym_buffer.ipc_x_sf_ptr,
            sym_buffer.ipc_topk_idx_ptr,
            sym_buffer.ipc_topk_w_ptr,
            T,
            sym_buffer.hidden,
            sym_buffer.num_topk,
            float(_DECODE_SWAR112_INV_SCALE),
            stream_ptr,
        )
        if rc_prep != 0:
            raise RuntimeError(f"mp31_mega_moe_prepare_inputs failed rc={rc_prep}")

    clamp_val = -1.0 if activation_clamp is None else float(activation_clamp)
    rc = lib.mp31_mxfp4_mega_moe_run_decode(
        sym_buffer.world,
        sym_buffer.num_experts,
        sym_buffer.num_topk,
        sym_buffer.hidden,
        sym_buffer.intermediate_hidden,
        sym_buffer.ptrs_cpu.data_ptr(),
        sym_buffer.rank,
        T,
        l1_w.data_ptr(),
        l1_sf.data_ptr(),
        int(l1_w.stride(0)),
        int(l1_w.stride(1)),
        int(l1_sf.stride(0)),
        int(l1_sf.stride(1)),
        int(l1_sf.stride(2)),
        l2_w.data_ptr(),
        l2_sf.data_ptr(),
        int(l2_w.stride(0)),
        int(l2_w.stride(1)),
        int(l2_sf.stride(0)),
        int(l2_sf.stride(1)),
        int(l2_sf.stride(2)),
        out.data_ptr(),
        clamp_val,
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"mp31_mxfp4_mega_moe_run_decode failed rc={rc}")
    return True
