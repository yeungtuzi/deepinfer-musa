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
        rt.musaHostUnregister.argtypes = [ctypes.c_void_p]
        _MUSA_RT = rt
    return _MUSA_RT

class PlatformMusa(Platform):
    name = "musa"
    enum = PlatformEnum.MUSA
    is_gpu = True
    tilelang_ops_backend = "musa"
    distributed_backend = "mccl"

    def __init__(self) -> None:
        import torch

        _apply_default_envs()
        self.fp8_sf_type = torch.int32
        self._pinned = set()
        self.on_activate()

    def on_activate(self) -> None:
        """Close the ``torch.cuda.*`` gaps (T8) and install the MUSA import shims (T9); both idempotent."""
        from deepinfer.musa_ops import patch_imports, torch_cuda_bridge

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
            logging.getLogger(__name__).warning("musaHostRegister rc=%d nbytes=%d; keep pageable", rc, tensor.nbytes)
            return False
        self._pinned.add(tensor.data_ptr())
        return True
    def unpin_host_memory(self, ptr: int) -> bool:
        if ptr not in self._pinned:
            return False
        rc = _musart().musaHostUnregister(ctypes.c_void_p(ptr))
        if rc != 0:
            logging.getLogger(__name__).warning("musaHostUnregister rc=%d ptr=0x%x", rc, ptr)
            return False
        self._pinned.discard(ptr)
        return True

    def is_sm_major_10(self) -> bool:
        return False


__all__ = ["PlatformMusa"]
