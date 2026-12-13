"""MUSA pure-PyTorch fallback backend for ``tilelang_ops``.

Loaded dynamically by ``deepinfer.model_executor.layers.tilelang_ops.ops`` via
``pkgutil.iter_modules`` when ``PLATFORM.tilelang_ops_backend == "musa"``.
Never imports ``tilelang`` (PRB-16: no MUSA target; ``target="cuda"`` SIGABRTs).
"""

BACKEND_NAME = "musa"

import importlib.util  # noqa: E402

BACKEND_PATCHES = ("gather_patch",)


def apply_patches() -> None:
    """Route interface entries a factory closure cannot serve on this build (T13Y: see ``gather_patch``).

    Called by ``tilelang_ops.ops`` after every backend symbol is registered (the interface modules import
    ``ops``, so patching before that would close the import cycle).  Idempotent.
    """
    for name in BACKEND_PATCHES:
        module = importlib.import_module(f"{__name__}.{name}")
        module.install()


apply_patches()  # by the time this package is importable, the interface modules can be imported too
