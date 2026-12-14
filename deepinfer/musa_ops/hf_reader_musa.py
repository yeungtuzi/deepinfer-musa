"""Name-addressed HF reader for MUSA: upstream `load_covered_params` gets its bytes from here.

Upstream `deepinfer.hugging_face.weights.load_covered_params` owns every weight semantic
(1:2 ``w1``/``w3`` merge, layer-aggregated routed experts, packed ue8m0 expert scales, Engram
row ranges, ``set_ue8m0_sf``).  Its only I/O seam is ``weights._TensorReader``: an object with
``read``/``read_concat``.  On MUSA the physical residency is decided by
``MusaHybridWeightLoader`` (routed experts + dense -> GPU of the local EP rank, Engram table ->
host pinned memory).  This module installs a subclass of that reader which serves every planned
tensor from its residency and leaves the upstream loader algorithm untouched (``models/`` and
``hugging_face/`` are not edited).
"""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from deepinfer.hugging_face import weights as hf_weights
from deepinfer.logger import init_logger
from deepinfer.musa_ops.hybrid_weight_loader import _ST_DTYPES

logger = init_logger(__name__)
_E8M0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
_UE8M0_LUT_CACHE: dict[str, torch.Tensor] = {}


def _ue8m0_to_fp32_exact(scale: torch.Tensor) -> torch.Tensor:
    """Exact CPU-built LUT replacement for `weights._ue8m0_to_fp32` avoiding MUSA `torch.ldexp`."""
    assert scale.dtype == _E8M0, f"expected F8_E8M0, got {scale.dtype}"
    key = str(scale.device)
    lut = _UE8M0_LUT_CACHE.get(key)
    if lut is None:
        cpu_lut = torch.ldexp(
            torch.ones(256, dtype=torch.float32, device="cpu"),
            torch.arange(256, dtype=torch.int32, device="cpu") - 127,
        )
        lut = cpu_lut.to(scale.device)
        _UE8M0_LUT_CACHE[key] = lut
    return lut[scale.view(torch.uint8).long()]


def _wants_accel(device: Any) -> bool:
    """True unless the caller explicitly asked for a host tensor; `cuda` and `musa` are one accelerator here."""
    if device is None:
        return True
    return str(device) != "cpu"


class MusaTensorReader(hf_weights._TensorReader):
    """`weights._TensorReader` replacement backed by `MusaHybridWeightLoader`.

    * names the plan put on this rank (``gpu_expert`` / ``gpu_dense`` / ``host_engram``) are
      served from the residency the hybrid loader already filled;
    * every other name falls back to the upstream byte-range reader, so names the plan skipped
      (``meta_only``, other ranks' experts) behave exactly as upstream.

    fp4 packed weights (``int8``) and ue8m0 scales (``float8_e8m0fnu``) pass through as raw
    bytes: no dtype conversion, no packing, no layout change.
    """

    def __init__(self, hf_dir: Path, index: dict[str, str], *, hybrid: Any) -> None:
        super().__init__(hf_dir, index)
        self.hybrid = hybrid
        self.plan = hybrid.plan()
        self.hits = {"gpu": 0, "host": 0, "fallback": 0}
        self.owned: dict[str, Any] = {
            sp.name: sp for sp in self.plan.specs if sp.residency in ("gpu_expert", "gpu_dense", "host_engram")
        }

    # -- upstream seam ---------------------------------------------------------
    def read(self, name: str, device: Any) -> torch.Tensor:
        key = name if name in self.index else hf_weights.resolve_hf_name(name, self.index)
        spec = self.owned.get(key)
        if spec is None:
            self.hits["fallback"] += 1
            return super().read(name, device)
        if spec.residency == "host_engram":
            self.hits["host"] += 1
            self.hybrid.load_engram(self.plan)
            return self.hybrid.engram_block(key)  # host-pinned FP8 rows, caller slices by row
        self.hits["gpu"] += 1
        dtype = _ST_DTYPES[spec.dtype_str]
        if spec.nbytes == 0:
            return torch.empty(spec.shape, dtype=dtype, device=device)
        # Lazy, name-scoped pass: upstream asks for one parameter (or one expert's group) at a time,
        # so only those tensors are ever materialised on the card (a whole-plan pass was 74.84 GiB
        # and OOM'd; see docs/musa/T13_FIRST_RUN.md).
        if spec.residency == "gpu_expert":
            # `_load_expert_params` copies each expert into the runtime 3D parameter and never reads
            # it again, so serve a transient tensor instead of a second resident copy.
            return self.hybrid.read_one(key) if _wants_accel(device) else super().read(name, device)
        tensor = self.hybrid.gpu_tensors.get(key) if self.hybrid.gpu_tensors is not None else None
        if tensor is None:
            tensor = self.hybrid.load_gpu(self.plan, only={key})[key]
        if not _wants_accel(device):
            return tensor.to("cpu").clone()
        index = torch.device(device).index if isinstance(device, torch.device) else None
        if tensor.device.type == "musa" and index in (None, tensor.device.index):
            return tensor
        return tensor.to(device)

    def read_concat(self, names: Sequence[str], device: Any) -> torch.Tensor:
        parts = [self.read(name, device) for name in names]
        if len(parts) == 1:
            return parts[0]
        if parts[0].dtype == _E8M0 and parts[0].device.type != "cpu":
            # torch.cat has no kernel for Float8_e8m0fnu on MUSA ("SetMUTensorDType Unsupported
            # tensor dtype"); the bytes are the payload, so concatenate the uint8 views.
            u8 = torch.cat([p.view(torch.uint8) for p in parts], dim=0)
            return u8.view(_E8M0)
        return torch.cat(parts, dim=0)


@contextmanager
def musa_tensor_reader(hf_dir: Path, index: dict[str, str], *, hybrid: Any):
    """Install `MusaTensorReader` as `weights._TensorReader` for the duration of the block.

    `load_covered_params` and `_load_expert_params` both spell the reader as a module global,
    so one patch covers the ordinary / expert / Engram coverage channels.
    """
    original = hf_weights._TensorReader
    orig_ue8m0_to_fp32 = hf_weights._ue8m0_to_fp32

    class _Bound(MusaTensorReader):
        last: MusaTensorReader | None = None

        def __init__(self, hf_dir: Path, index: dict[str, str]) -> None:
            super().__init__(hf_dir, index, hybrid=hybrid)
            _Bound.last = self

    hf_weights._TensorReader = _Bound
    hf_weights._ue8m0_to_fp32 = _ue8m0_to_fp32_exact
    logger.info("MUSA HF reader installed: %d planned tensors owned by the hybrid loader", len(hybrid.plan().specs))
    try:
        yield _Bound
    finally:
        hf_weights._TensorReader = original
        hf_weights._ue8m0_to_fp32 = orig_ue8m0_to_fp32
