"""MUSA (Moore Threads S5000) platform layer.

Lives in its own module so neither ``PlatformGPU`` (NV) nor ``PlatformNPU``
(Ascend) changes. Differences from CUDA that this class encodes:

- collective backend is ``mccl`` and ``dist.ProcessGroupNCCL`` does not exist,
  so no per-collective ``max_ctas``/``min_ctas`` tuning is available.
- ``torch.cuda.cudart()`` is ``None`` and torch_musa has no
  ``musaHostRegister`` binding: pin/unpin lazy-load ``libmusart.so`` via
  ctypes in place (PRB-15 §3.1); rc != 0 warns and keeps pageable.
- ``torch.cuda`` gaps (CUDAGraph/graph/cudart/sync-debug/Stream.cuda_stream)
  are bridged in :mod:`deepinfer.musa_ops.torch_cuda_bridge` on construction.
- CUDA graph capture is off by default until P4 (``DEEPINFER_ENFORCE_EAGER=1``).
"""

import ctypes
import logging
import os

import torch as _torch

from deepinfer.platform import Platform, PlatformEnum

# Defaults applied only when the variable is absent; an external value wins.
_DEFAULT_ENVS = {"DEEPINFER_ENFORCE_EAGER": "1"}

def _apply_default_envs() -> None:
    for key, value in _DEFAULT_ENVS.items():
        os.environ.setdefault(key, value)

_MUSA_RT = None
def _musart():
    global _MUSA_RT
    if _MUSA_RT is None:
        rt = ctypes.CDLL(os.environ.get("MUSA_HOME", "/usr/local/musa") + "/lib/libmusart.so")
        rt.musaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        rt.musaHostRegister.restype = ctypes.c_int
        rt.musaHostUnregister.argtypes = [ctypes.c_void_p]
        rt.musaHostUnregister.restype = ctypes.c_int
        rt.musaGetLastError.argtypes = []
        rt.musaGetLastError.restype = ctypes.c_int
        _MUSA_RT = rt
    return _MUSA_RT

class PlatformMusa(Platform):
    name = "musa"
    enum = PlatformEnum.MUSA
    is_gpu = True
    tilelang_ops_backend = "musa"
    fused_mega_mhc = os.environ.get("DEEPINFER_MUSA_MEGA_MHC", "1") != "0"
    fused_mega_moe = False  # deep_gemm.*_mega_moe has no MUSA kernel; use the grouped-GEMM path
    distributed_backend = "mccl"

    def __init__(self) -> None:
        import torch

        _apply_default_envs()
        self.fp8_sf_type = torch.int32
        self._pinned = set()
        import deepinfer

        # Published before on_activate(): patch_imports captures builtins.__import__ on first use, and
        # `parallel_state` binds `from deepinfer import PLATFORM` at module import time.
        import deepinfer.platform

        deepinfer.__dict__.setdefault("PLATFORM", self)
        deepinfer.platform.PLATFORM = self
        self.on_activate()
        # `parallel_state` binds PLATFORM at import time; if it was already imported it holds a
        # second instance built before this one, which has no MUSA distributed options.
        import sys

        parallel_state = sys.modules.get("deepinfer.model_executor.parallel_utils.parallel_state")
        if parallel_state is not None:
            parallel_state.PLATFORM = self

    def on_activate(self) -> None:
        """Close the ``torch.cuda.*`` gaps (T8) and install the MUSA import shims (T9); both idempotent."""
        from deepinfer.musa_ops import patch_imports, torch_cuda_bridge

        # `parallel_state` binds PLATFORM as `from deepinfer import PLATFORM` at module import time,
        # so it must already be in deepinfer.__dict__ (set in __init__) before any shim install.
        torch_cuda_bridge.install()
        patch_imports.install_shims(force=True)

    @property
    def is_npu(self) -> bool:
        return False

    def get_device(self, index: int = 0):
        import torch

        return torch.device("musa", index)

    def current_stream(self, device_index: int = 0):
        import torch.musa  # noqa: F401  (registers torch.musa.*)

        return torch.musa.current_stream(device_index)

    def device_name(self, index: int = 0) -> str:
        import torch.musa  # noqa: F401

        return torch.musa.get_device_name(index)

    def pin_host_memory(self, tensor: "torch.Tensor") -> bool:
        if tensor.data_ptr() in self._pinned:
            return True
        rc = _musart().musaHostRegister(ctypes.c_void_p(tensor.data_ptr()), tensor.nbytes, 0)
        if rc != 0:
            _musart().musaGetLastError()
            logging.getLogger(__name__).warning("musaHostRegister rc=%d nbytes=%d; keep pageable", rc, tensor.nbytes)
            return False
        self._pinned.add(tensor.data_ptr())
        return True
    def unpin_host_memory(self, ptr: int) -> bool:
        if ptr not in self._pinned:
            return False
        rc = _musart().musaHostUnregister(ctypes.c_void_p(ptr))
        if rc != 0:
            _musart().musaGetLastError()
            logging.getLogger(__name__).warning("musaHostUnregister rc=%d ptr=0x%x", rc, ptr)
            return False
        self._pinned.discard(ptr)
        return True

    def is_sm_major_10(self) -> bool:
        return False

    def get_distributed_options(self) -> object:
        """MCCL counterpart of the NCCL options used by parallel_state.create_process_groups (T12a).

        SM-count hints are NCCL-only; MUSA has no equivalent tunable, so plain options are returned.
        """
        import torch.distributed as dist

        return dist.ProcessGroupMCCL.Options()


def _base_process_group() -> type:
    """`ParallelProcessGroup` base, imported lazily to keep the pre-platform import chain torch-free.

    Not a plain `import`: patch_imports' `builtins.__import__` hook re-enters
    `deepinfer.PLATFORM`'s lazy `__getattr__` while the platform is still being constructed.
    """
    import importlib

    return importlib.import_module("deepinfer.model_executor.parallel_utils.parallel_state").ParallelProcessGroup


def _rebind_process_group(group_cls: type) -> None:
    """Replace the module-level `ParallelProcessGroup` binding used by `create_process_groups`."""
    import importlib

    importlib.import_module("deepinfer.model_executor.parallel_utils.parallel_state").ParallelProcessGroup = group_cls


def _musa_init_device_groups(self: object) -> None:
    """MUSA warm-up for every mccl group.

    `parallel_state.init_device_groups` allocates `torch.zeros(1).cuda()`; now that
    `torch.cuda.is_available()` is bridged to True, C10 builds a CUDA (not PrivateUse1) tensor and
    the reducer rejects it, so the allocation is made on the current MUSA device instead (T12a).
    """
    import torch.distributed as dist

    seen: set[int] = set()
    for value in self.__dict__.values():
        if not isinstance(value, dist.ProcessGroup) or id(value) in seen:
            continue
        if dist.get_backend(value) in ("nccl", "hccl", "mccl"):
            seen.add(id(value))
            dist.all_reduce(torch.zeros(1, device=torch.device("musa", torch.musa.current_device())), group=value)


def _finish_musa_process_group() -> None:
    base = _base_process_group()
    _rebind_process_group(type("MusaProcessGroup", (base,), {"init_device_groups": _musa_init_device_groups}))


if __name__ == "deepinfer.platforms.musa":
    # Deferred: parallel_state imports PLATFORM, which cannot resolve until this module is complete.
    try:
        _finish_musa_process_group()
    except ImportError:
        pass


__all__ = ["PlatformMusa"]
