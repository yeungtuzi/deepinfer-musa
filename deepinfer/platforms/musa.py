"""MUSA (Moore Threads S5000) platform layer.

Lives in its own module so neither ``PlatformGPU`` (NV) nor ``PlatformNPU``
(Ascend) changes. Differences from CUDA that this class encodes:

- collective backend is ``mccl`` and ``dist.ProcessGroupNCCL`` does not exist,
  so no per-collective ``max_ctas``/``min_ctas`` tuning is available.
- ``torch.cuda.cudart()`` is ``None`` here and torch_musa exposes no
  ``musaHostRegister`` Python binding, so the whole shared-memory table is
  never registered (PRB-14): pin/unpin stay the pageable no-ops inherited
  from ``Platform``. Explicitly pinned tensors are the supported path.
- CUDA graph capture is off by default until P4 (``DEEPINFER_ENFORCE_EAGER=1``).
"""

import os

from deepinfer.platform import Platform, PlatformEnum

# Defaults applied only when the variable is absent; an external value wins.
_DEFAULT_ENVS = {"DEEPINFER_ENFORCE_EAGER": "1"}

def _apply_default_envs() -> None:
    for key, value in _DEFAULT_ENVS.items():
        os.environ.setdefault(key, value)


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

    def is_sm_major_10(self) -> bool:
        return False


__all__ = ["PlatformMusa"]
