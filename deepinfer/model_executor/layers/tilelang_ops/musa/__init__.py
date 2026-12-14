"""MUSA pure-PyTorch fallback backend for ``tilelang_ops``.

Loaded dynamically by ``deepinfer.model_executor.layers.tilelang_ops.ops`` via
``pkgutil.iter_modules`` when ``PLATFORM.tilelang_ops_backend == "musa"``.
Never imports ``tilelang`` (PRB-16: no MUSA target; ``target="cuda"`` SIGABRTs).
"""

BACKEND_NAME = "musa"

import importlib.util  # noqa: E402

BACKEND_PATCHES = ("gather_patch",)


def install_backend_patches() -> None:
    """``ops.register_patch`` hook: route interface entries a factory closure cannot serve (see ``gather_patch``).

    ``ops`` calls this from ``apply_patches()`` once every backend symbol is registered and all interface
    modules are imported (T13Z).  Running it from this ``__init__`` instead is too early: ``ops`` is still
    importing the backend modules when this module executes, so an interface module that gets imported during
    that window keeps the pristine ``*_tl`` body it bound at import time.  Idempotent via ``gather_patch``.
    """
    for name in BACKEND_PATCHES:
        module = importlib.import_module(f"{__name__}.{name}")
        module.install()


def _register_ops_hook() -> None:
    """Hand ``install_backend_patches`` to ``ops`` while it is importing this package.

    ``ops`` is only half-initialised here (it is importing this very module), so the hook goes straight into
    the registry it created before importing the backend; ``register_patch`` is not defined yet.
    """
    import sys

    ops_mod = sys.modules.get("deepinfer.model_executor.layers.tilelang_ops.ops")
    hooks = getattr(ops_mod, "_PATCH_HOOKS", None) if ops_mod is not None else None
    if hooks is not None and install_backend_patches not in hooks:
        hooks.append(install_backend_patches)


_register_ops_hook()
