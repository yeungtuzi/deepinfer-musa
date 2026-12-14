"""Kernel dispatcher: interface modules do
``from deepinfer.model_executor.layers.tilelang_ops import ops`` and call
``ops.xxx_tl``; backend selection happens only in this file.

Re-exports all ``xxx_tl`` factories of the selected backend.
"""

import importlib
import os
import pkgutil
from types import ModuleType
from typing import Any

from deepinfer import PLATFORM


# Backend patch hooks (T13Z). Created *before* the backend import: a backend that must rewrite an *interface
# entry* registers a callable while its own package is executing. They run in ``apply_patches()`` below, after
# every symbol is registered and every interface module is imported.
_PATCH_HOOKS: list[Any] = []

_pkg = importlib.import_module(f"{__package__}.{PLATFORM.tilelang_ops_backend}")


def register_patch(hook: Any) -> None:
    """Register a no-argument callable run once by ``apply_patches()`` (idempotent per backend)."""
    if hook not in _PATCH_HOOKS:
        _PATCH_HOOKS.append(hook)


for _info in pkgutil.iter_modules(_pkg.__path__):
    _mod = importlib.import_module(f"{_pkg.__name__}.{_info.name}")
    for _name, _obj in vars(_mod).items():
        if _name.startswith("_") or isinstance(_obj, ModuleType) or not _name.endswith("_tl"):
            continue
        assert globals().get(_name, _obj) is _obj, f"backend symbol collision: {_name}"
        globals()[_name] = _obj


def apply_patches() -> None:
    """Run every registered backend patch hook after (re-)importing the interface modules, then re-sync them.

    Order matters twice: an interface module binds ``ops.<name>_tl`` at import time, so the hooks must run
    *after* the interfaces exist and reloading must happen *before* the hooks (a reload afterwards re-binds the
    pristine bodies and discards the patch).  The final loop re-binds ``ops`` symbols that an interface still
    holds in pristine form, which is what makes ``import module; module.fn`` see the backend kernel.
    """
    _pkg_dir = os.path.dirname(os.path.abspath(__file__))
    imports = []
    for _mod_name in [m.name for m in pkgutil.iter_modules([_pkg_dir])]:
        _iface_path = f"{__package__}.{_mod_name}"
        try:
            _iface = importlib.import_module(_iface_path)
        except Exception:  # pragma: no cover - a module that cannot import here was never available anyway
            continue
        if getattr(_iface, "__file__", None) and _pkg_dir in str(_iface.__file__):
            importlib.reload(_iface)
        imports.append((_iface_path, _iface))
    for _hook in _PATCH_HOOKS:
        _hook()
    for _iface_path, _iface in imports:
        for _attr, _obj in list(vars(_iface).items()):
            if not _attr.endswith("_tl") or isinstance(_obj, ModuleType):
                continue
            _patched = globals().get(_attr)
            # Re-bind only when the interface still holds a pristine body and we hold a different backend symbol.
            # A patch may already have replaced the entry (``gather_patch``): leave that one in place.
            _owner = getattr(_obj, "__module__", "")
            if _patched is not None and _patched is not _obj \
                    and not _owner.startswith(_pkg.__name__) and _owner == _iface_path:
                setattr(_iface, _attr, _patched)


apply_patches()


class KernelUnavailableError(AttributeError):
    """Selected backend lacks this kernel factory; conftest.py turns it into
    a test skip on non-cuda backends. Subclasses AttributeError to keep the
    module ``__getattr__`` / ``hasattr`` protocol intact."""


def __getattr__(name: str) -> Any:  # for static analyzers
    raise KernelUnavailableError(f"tilelang_ops backend {PLATFORM.tilelang_ops_backend!r} has no kernel {name!r}")
