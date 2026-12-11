# SPDX-License-Identifier: Apache-2.0
"""Patch the ``torch.cuda.*`` gaps onto ``torch.musa.*`` equivalents.

Source: docs/musa/T3_PRB04_TORCH_CUDA_GAPS.md (torch 2.9.1 / torch_musa 2.9.1):
``cudart`` returns None, ``CUDAGraph``/``graph`` absent, ``is_current_stream_capturing``
raises the dummy-base-class error, ``get/set_sync_debug_mode`` missing. Measured in
the same probe but outside the 4: ``torch.cuda.Event()``/``Stream()`` also hit the
dummy base, and ``torch.musa.Stream`` has ``stream_id`` not ``cuda_stream`` (PRB-06;
precedent ``platform.py:136``). No patch at import; call :func:`install` (idempotent).
"""

from __future__ import annotations

import logging
import threading
import types

__all__ = ["install", "installed"]

_LOG = logging.getLogger(__name__)
_INSTALLED: list[str] = []
_lock, _sync_debug_mode, _stream_warned = threading.Lock(), "warn", False

class _PinnedPtr:
    """Tensor stand-in for ``pin_host_memory`` (ptr + nbytes only)."""
    def __init__(self, ptr, nbytes) -> None:
        self._ptr, self.nbytes = int(ptr), int(nbytes)
    def data_ptr(self) -> int:
        return self._ptr

def _cuda_graph_cls():
    """``torch.cuda.CUDAGraph`` wrapper (not a subclass: ``__new__`` is C-level)."""
    import torch
    base = torch.musa.MUSAGraph

    class CUDAGraph:
        """``keep_graph`` is accepted and dropped (PRB-06: MUSAGraph lacks it;
        the exec is instantiated at ``capture_end``)."""
        def __init__(self, *args, keep_graph: bool = False, **kwargs) -> None:
            self._graph = base(*args, **kwargs)
        def __getattr__(self, name):
            return getattr(self._graph, name)
        def instantiate(self) -> None:
            """No-op: MUSAGraph instantiates at ``capture_end``."""
    return CUDAGraph

class _CudartProxy:
    """cudaHost* -> PlatformMusa pin/unpin (PRB-15 ctypes); all else AttributeError."""
    def __getattr__(self, name):
        if name == "cudaHostRegister":
            from deepinfer.platform import get_platform
            return lambda ptr, nbytes, flags=0: 0 if get_platform().pin_host_memory(_PinnedPtr(ptr, nbytes)) else 1
        if name == "cudaHostUnregister":
            from deepinfer.platform import get_platform
            return lambda ptr: 0 if get_platform().unpin_host_memory(int(ptr)) else 1
        raise AttributeError(f"not supported on MUSA: {name}")

def _cudart_proxy():
    return _CudartProxy()

def _sync_mode(record: bool):  # process-level bool/str stub (utils.py:87,108,119-123)
    def _fn(mode="warn"):
        global _sync_debug_mode
        old = _sync_debug_mode
        if record:
            _sync_debug_mode = mode
        return old
    return _fn

def _patch_new():
    """``torch.cuda.Event``/``Stream`` get ``torch.musa``'s ``__new__``: CUDA's
    calls the dummy base whenever ``torch.cuda`` is not the accelerator."""
    import torch

    def _make(cuda_cls, target):
        def __new__(kls, *args, **kwargs):
            return target.__new__(target, *args, **kwargs)
        cuda_cls.__new__ = staticmethod(__new__)
        cuda_cls.__deepinfer_bridge__ = cuda_cls.__name__

    if getattr(torch.cuda.Event, "__deepinfer_bridge__", None) == "Event":
        return
    _make(torch.cuda.Event, torch.musa.Event)  # class swap, no attribute writes
    _make(torch.cuda.Stream, torch.musa.Stream)
    # *_stream* resolve through torch._C._cuda_* (absent on a non-CUDA build)
    for name in ("current_stream", "default_stream", "set_stream"):
        setattr(torch.cuda, name, getattr(torch.musa, name))
    # timer.py:123 calls torch.cuda.graphs.is_current_stream_capturing()
    torch.cuda.graphs = types.SimpleNamespace(
        is_current_stream_capturing=torch.musa.is_current_stream_capturing)

def _patch_stream():
    import torch
    if getattr(torch.musa.Stream, "__deepinfer_cuda_stream__", False):
        return
    def _get(self):
        global _stream_warned
        for attr in ("musa_stream", "stream", "stream_id"):
            value = getattr(self, attr, None)
            if isinstance(value, int):
                return value
        if not _stream_warned:  # warn once, then keep the fallback handle
            _stream_warned = True
            _LOG.warning("torch.musa.Stream has no handle attribute; .cuda_stream falls back to id()")
        return int(id(self))
    torch.musa.Stream.cuda_stream = property(_get)
    torch.musa.Stream.__deepinfer_cuda_stream__ = True

def _apply(**attrs) -> list[str]:
    import torch
    done = []
    for name, obj in attrs.items():
        if getattr(getattr(torch.cuda, name, None), "__deepinfer_bridge__", None) == name:
            done.append(name)
            continue
        if callable(obj) and not isinstance(obj, type):
            obj.__deepinfer_bridge__ = name
        setattr(torch.cuda, name, obj)
        done.append(name)
    return done

def install() -> list[str]:
    """Patch the gaps once; returns the names installed (cached on repeat)."""
    global _INSTALLED
    with _lock:
        if _INSTALLED:
            return list(_INSTALLED)
        import torch
        if not hasattr(torch, "musa"):
            raise RuntimeError("torch_cuda_bridge.install(): torch.musa unavailable")
        patched = _apply(
            CUDAGraph=_cuda_graph_cls(),
            graph=torch.musa.graph,
            is_current_stream_capturing=torch.musa.is_current_stream_capturing,
            cudart=_cudart_proxy,
            get_sync_debug_mode=_sync_mode(record=False),
            set_sync_debug_mode=_sync_mode(record=True),
        )
        _patch_new()
        _patch_stream()
        patched.extend(["Event", "Stream", "Stream.cuda_stream", "current_stream"])
        _INSTALLED = patched
        _LOG.debug("torch.cuda bridge installed: %s", patched)
        return list(_INSTALLED)

def installed() -> list[str]:
    return list(_INSTALLED)
