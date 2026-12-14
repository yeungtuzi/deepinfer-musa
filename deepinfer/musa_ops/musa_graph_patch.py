# SPDX-License-Identifier: Apache-2.0
"""MUSA Graph capture & HostEngramBuffer static-prefetch patch (zero upstream edits)."""
from __future__ import annotations

import functools
import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)
_INSTALLED = False


def install() -> None:
    """Wrap ``CudaGraphRunner.{capture,replay}`` to pre-allocate and prefetch host Engram tables."""
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        from deepinfer.worker.cuda_graph_runner import CudaGraphRunner
    except Exception as exc:  # pragma: no cover - partial environments
        logger.debug("musa_graph_patch skipped: %s", exc)
        return

    if getattr(CudaGraphRunner.capture, "_musa_graph_patched", False):
        _INSTALLED = True
        return

    try:
        from deepinfer.timer import CUDAGraphTimer

        # MUSA `_C.graph_timer` rejects capture_external=True (PRB-07); match C++ `supported() -> false`.
        CUDAGraphTimer.supported = staticmethod(lambda: False)  # type: ignore[method-assign]
    except Exception as exc:  # pragma: no cover - partial environments
        logger.debug("musa_graph_patch CUDAGraphTimer patch skipped: %s", exc)

    orig_capture = CudaGraphRunner.capture
    orig_replay = CudaGraphRunner.replay

    @functools.wraps(orig_capture)
    def _capture_wrap(
        self: Any,
        model: Any,
        kv_caches: Any,
        prepare_input_fn: Any,
        padding_seq_metadata: Any,
    ) -> Any:
        inner = getattr(model, "model", model)
        engram_rt = getattr(inner, "engram_runtime", None)
        engram_buf = getattr(engram_rt, "_buffer", None) if engram_rt is not None else None
        if engram_buf is not None:
            self._musa_engram_buf = engram_buf
            self._musa_engram_mult = inner.ngram_multipliers.detach().cpu()
            self._musa_engram_vocab = inner.ngram_vocab_sizes.detach().cpu()
            self._musa_engram_off = inner.ngram_offsets.detach().cpu()
            engram_buf._capturing_warmup = True
        else:
            self._musa_engram_buf = None
        try:
            return orig_capture(self, model, kv_caches, prepare_input_fn, padding_seq_metadata)
        finally:
            if engram_buf is not None:
                engram_buf._capturing_warmup = False

    @functools.wraps(orig_replay)
    def _replay_wrap(self: Any, cuda_graph_data: Any) -> Any:
        buf = getattr(self, "_musa_engram_buf", None)
        src_meta = getattr(cuda_graph_data, "input_metadata_source", None)
        if buf is not None and src_meta is not None:
            ng = getattr(src_meta, "ngram_token_ids", None)
            if ng is not None:
                from deepinfer.musa_ops import step_profiler
                from deepinfer.musa_ops.shims import tile_kernels_mhc_shim

                def _prefetch() -> None:
                    ng_cpu = ng if ng.device.type == "cpu" else ng.detach().cpu()
                    img_m = getattr(src_meta, "images_seq_mask", None)
                    img_cpu = None if img_m is None else (img_m if img_m.device.type == "cpu" else img_m.detach().cpu())
                    hashes_cpu = tile_kernels_mhc_shim.engram_hash(
                        ng_cpu,
                        self._musa_engram_mult,
                        self._musa_engram_vocab,
                        self._musa_engram_off,
                        img_cpu,
                    )
                    dev = cuda_graph_data.input_metadata_device.input_ids.device
                    buf.prefetch_graph_static(hashes_cpu, dev)

                prof = step_profiler.PROFILER
                if prof.enabled and not (hasattr(torch, "musa") and torch.musa.is_current_stream_capturing()):
                    with prof.scope("engram.fetch_stage"):
                        _prefetch()
                else:
                    _prefetch()
        return orig_replay(self, cuda_graph_data)

    _capture_wrap._musa_graph_patched = True  # type: ignore[attr-defined]
    _replay_wrap._musa_graph_patched = True  # type: ignore[attr-defined]
    CudaGraphRunner.capture = _capture_wrap  # type: ignore[method-assign]
    CudaGraphRunner.replay = _replay_wrap  # type: ignore[method-assign]
    _INSTALLED = True
