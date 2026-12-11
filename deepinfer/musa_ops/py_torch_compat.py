# SPDX-License-Identifier: Apache-2.0
"""Shims for what upstream expects from Python 3.12 / torch 2.13.

Source: docs/musa/PROBE_PY_TORCH.md tables 1-2 (torch 2.9.1 on CPython 3.10.12).
No patch at import time; call :func:`install` explicitly.
"""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any, NoReturn

__all__ = ["install", "pytree", "scaled_mm", "npu_stub", "typing_compat", "xgrammar_stub",
           "XGRAMMAR_INSTALLED"]

try:  # typing.Self (3.11+) / override (3.12+) fallback
    from typing_extensions import Self as Self
    from typing_extensions import override as override
except ImportError:  # pragma: no cover -- typing_extensions is a hard dep here
    Self = Any  # type: ignore[assignment,misc]
    override = lambda method: method  # type: ignore[assignment]

typing_compat = types.SimpleNamespace(Self=Self, override=override)


def pytree() -> types.SimpleNamespace:
    """``torch.pytree`` / ``torch.utils.pytree`` -> ``torch.utils._pytree``."""
    import torch
    import torch.utils._pytree as _pytree
    if not hasattr(torch.utils, "pytree"):
        torch.utils.pytree = _pytree
    return types.SimpleNamespace(pytree=_pytree, utils_pytree=_pytree)


def scaled_mm(*args: Any, **kwargs: Any) -> Any:
    """``torch.scaled_mm`` -> ``torch._scaled_mm`` (torch 2.9.1 name)."""
    import torch

    return (getattr(torch, "scaled_mm", None) or torch._scaled_mm)(*args, **kwargs)


class _NpuStream:  # torch.npu.Stream placeholder
    stream: Any = None

    cuda_stream = property(lambda self: getattr(self.stream, "stream_id", self.stream))


def _unsupported(feature: str) -> Any:
    def _f(*_a: Any, **_kw: Any) -> NoReturn:
        import torch

        raise RuntimeError(f"torch.npu.{feature} reached on torch {torch.__version__} / "
                           "platform musa; the NPU branch must not run here.")

    _f.__name__ = feature
    return _f


def npu_stub() -> types.SimpleNamespace:
    """``torch.npu`` that raises on use (stray NPU-branch imports only)."""
    return types.SimpleNamespace(**{
        "Stream": _NpuStream, "set_device": _unsupported("set_device"),
        "current_device": _unsupported("current_device"),
        "is_available": lambda: False, "device_count": lambda: 0})


try:  # xgrammar is a conditional dependency (DEP_ACQUISITION.md §4.6)
    import xgrammar  # noqa: F401

    XGRAMMAR_INSTALLED = True
except Exception:  # noqa: BLE001 - any import failure degrades to the stub
    XGRAMMAR_INSTALLED = False


def _noattr(attr: str) -> NoReturn:
    raise AttributeError(attr)


def xgrammar_stub() -> types.ModuleType:
    """Importable ``xgrammar``; first attribute use raises ImportError."""

    def _fail(attr: str) -> Any:
        def _f(*_a: Any, **_kw: Any) -> NoReturn:
            raise ImportError(f"xgrammar.{attr} unavailable: pinned xgrammar==0.2.2 not "
                              "installed (requirements-musa.txt); structured output off.")
        return _f

    class _StubModule(types.ModuleType):
        def __getattr__(self, attr: str) -> Any:
            return _fail(attr) if not attr.startswith("__") else _noattr(attr)

    mod = _StubModule("xgrammar")
    mod.matcher = _StubModule("xgrammar.matcher")  # type: ignore[attr-defined]
    mod.__deepinfer_stub__ = True  # type: ignore[attr-defined]
    return mod


def install(*, patch_npu: bool = False, patch_xgrammar: bool = False) -> dict[str, Any]:
    """Activate the shims; called by the platform layer (T5/T8), never on import.

    pytree/scaled_mm are returned, not monkey-patched (upstream imports them by
    name); patch_* register placeholders in sys.modules only when asked.
    """
    import torch

    state: dict[str, Any] = {"torch": torch.__version__, "pytree": pytree()}
    if patch_npu:
        sys.modules["torch.npu"] = npu_stub()
        state["npu"] = "stub"  # consumer sees it only via ``import torch.npu``
    if XGRAMMAR_INSTALLED:
        state["xgrammar"] = importlib.import_module("xgrammar").__name__
    elif patch_xgrammar:
        sys.modules["xgrammar"] = xgrammar_stub()
        sys.modules["xgrammar.matcher"] = sys.modules["xgrammar"].matcher
        state["xgrammar"] = "stub"
    return state
