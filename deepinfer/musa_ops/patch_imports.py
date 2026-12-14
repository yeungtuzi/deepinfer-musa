# SPDX-License-Identifier: Apache-2.0
"""Import hook substituting MUSA shims for accelerator-only packages.

Same ``builtins.__import__`` mechanism as ``deepinfer/npu_ops/patch_imports.py``, plus a registry
(``register``/``unregister``/``patch_attr``) for later tasks, and a replacement is installed
**only when the real package is absent** (``find_spec`` is ``None``).
"""

from __future__ import annotations

import builtins
import importlib
import importlib.machinery
import importlib.util
import logging
import sys
from types import ModuleType

logger = logging.getLogger(__name__)

_SHIMS: dict[str, str] = {}  # missing module name -> shim module path
_SAVED: dict[str, ModuleType] = {}  # module name -> object shadowed in sys.modules
_HOOKED = False
_IMPORT = builtins.__import__


def _musa_active() -> bool:
    from deepinfer.platform import get_platform

    return get_platform().name == "musa"


def _import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    """Only *global* lookups are redirected; relative imports keep their real parent.

    A shim registered for ``deep_select`` is a real package, so ``deep_select.interface``
    resolves through it like any other submodule.
    """
    if level != 0:
        return _IMPORT(name, globals, locals, fromlist, level)
    key = name if name in _SHIMS else name.split(".", 1)[0]
    if key not in _SHIMS:
        return _SAVED.get(key, _IMPORT(name, globals, locals, fromlist, level))
    return sys.modules[key]


_ENGRAM_HOOKED = False


def _defer_engram_sf_patch() -> None:
    """Install the T13f sf host patch the first time the real `engram` module finishes importing.

    `EngramRuntime.initialize` calls `NgramEmbedding.gather_sf()` *before* `buffer.write()`
    (engram.py:212-217), so the patch has to exist by then; and importing the model package from
    here is not acceptable (see the call site). A `meta_path` finder that reports nothing replaces
    the `engram` module's loader, so the patch runs right after that module executes.
    """
    global _ENGRAM_HOOKED
    target = "deepinfer.model_executor.models.v4_modules.engram"
    if _ENGRAM_HOOKED:
        return

    class _EngramSfPatchFinder:
        """One-shot import hook: patch `NgramEmbedding` as soon as `engram` is importable."""

        def find_spec(self, fullname, path, target=None):
            if fullname != _ENGRAM_MODULE:
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                return None
            inner = spec.loader

            class _Loader:
                def create_module(self, spec_):
                    return inner.create_module(spec_)

                def exec_module(self, module):
                    inner.exec_module(module)
                    importlib.import_module("deepinfer.musa_ops.shims.engram_buffer").patch_engram_sf_host()
                    _drop()

            spec.loader = _Loader()
            return spec

    def _drop() -> None:
        global _ENGRAM_HOOKED
        sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _EngramSfPatchFinder)]
        _ENGRAM_HOOKED = True

    _ENGRAM_MODULE = target
    sys.meta_path.insert(0, _EngramSfPatchFinder())
    _ENGRAM_HOOKED = True


def _arm() -> None:
    global _HOOKED, _IMPORT
    if not _HOOKED:
        _IMPORT = builtins.__import__
        builtins.__import__ = _import
        _HOOKED = True


def register(name: str, module: str, *, force: bool = False) -> bool:
    """Route imports of ``name`` to ``module``; False when the real package exists.

    ``PlatformMusa.on_activate()`` passes ``force=True``: ``get_platform()`` caches only after
    ``on_activate()`` returns, so probing it there recurses into ``PlatformMusa.__init__``.
    """
    if not force and not _musa_active():
        return False
    if name in _SHIMS:
        return True
    # find_spec() imports the parent chain first, which is exactly what MUSA lacks, so the probe is
    # limited to top-level names (nested ones are shim-only by construction).
    if "." not in name and importlib.util.find_spec(name) is not None:
        logger.info("patch_imports: real package %r present, shim %r not installed", name, module)
        return False
    shim = importlib.import_module(module)
    logger.info("patch_imports: %r -> %s", name, module)
    _arm()
    _SHIMS[name] = module
    parent = name.rpartition(".")[0]
    if parent in _SHIMS:  # e.g. flash_attn.cute.interface under the flash_attn namespace shim
        setattr(sys.modules[parent], name.rpartition(".")[2], shim)
    if name in sys.modules:
        _SAVED[name] = sys.modules[name]
    sys.modules[name] = shim
    return True


def unregister(name: str) -> bool:
    """Drop ``name`` from the registry; restore the pre-shim module object if one was shadowed."""
    if _SHIMS.pop(name, None) is None:
        return False
    if name in _SAVED:
        sys.modules[name] = _SAVED.pop(name)
    else:
        sys.modules.pop(name, None)
    return True


def patch_attr(target: str, value) -> None:
    """Replace ``<module>.<attr>`` on a registered shim (T9b: ``deep_ep.EngramBuffer``)."""
    module_name, attr = target.rsplit(".", 1)
    if module_name not in _SHIMS:
        raise KeyError(f"{module_name!r} is not a registered shim")
    setattr(sys.modules[module_name], attr, value)


def active() -> dict[str, str]:
    """Snapshot of substitutions (``module name -> shim module path``)."""
    return dict(_SHIMS)


def install_shims(*, force: bool = False) -> dict[str, str]:
    """Install every MUSA shim; idempotent, returns ``active()``.

    T9 registers ``deep_select``/``deep_ep`` plus T9b's ``EngramBuffer`` when present; T10 appends
    flash_mla/deep_gemm/tile_kernels here.
    """
    register("deep_select", "deepinfer.musa_ops.shims.deep_select_shim", force=force)
    register("deep_ep", "deepinfer.musa_ops.shims.deep_ep_shim", force=force)
    # T10a/T10b package shims: the real packages are absent (or CUDA-only) on MUSA and the model
    # import graph needs both (input_metadata.py:9 imports flash_mla.flash_mla_interface).
    register("deep_gemm", "deepinfer.musa_ops.shims.deep_gemm_shim", force=force)
    register("flash_mla", "deepinfer.musa_ops.shims.flash_mla_shim", force=force)
    # ViT attention: vision_encoder/vit.py:13 imports flash_attn.cute.interface (CUDA-only).
    # Deepest dotted name first: the parent is registered in the same pass, so `find_spec` below
    # never has to import a missing parent.
    register("flash_attn.cute.interface", "deepinfer.musa_ops.shims.vit_attn", force=force)
    register("flash_attn.cute", "deepinfer.musa_ops.shims.flash_attn_pkg", force=force)
    register("flash_attn", "deepinfer.musa_ops.shims.flash_attn_pkg", force=force)
    try:  # T9b takes over Engram storage when its module is present
        # Absolute import stays on real module objects: `deepinfer.platform` reached from inside this
        # package would otherwise resolve `from deepinfer import PLATFORM` to the stale package stub and
        # leave `from deepinfer.platform import get_platform` bound to a half-built module (T12a).
        import importlib

        HostEngramBuffer = importlib.import_module("deepinfer.musa_ops.shims.engram_buffer").HostEngramBuffer

        patch_attr("deep_ep.EngramBuffer", HostEngramBuffer)
        # T13f: keep the sf table host-resident on the same per-rank shard layout as the weights.
        # Upstream `gather_sf` (engram.py:96-101) all-gathers over the MCCL `engram_group`, which
        # leaves the sf table on the device while the weights are in host memory; `fetch` then
        # fails with "Index should be on GPU device" (docs/musa/T13_FIRST_RUN.md, T13f).
        #
        # Installed *when engram.py is imported*, never by importing it here: `EngramRuntime.initialize`
        # calls `gather_sf()` before `write()`, and importing the model package during shim install
        # also leaves `torch.save` unusable in this process ("Can't pickle <class 'torch.FloatStorage'>",
        # pre-existing on HEAD and unrelated to Engram). The hook fires ahead of the first `gather_sf`.
        _defer_engram_sf_patch()
    except ImportError:
        logger.info("patch_imports: T9b engram_buffer absent, keeping the placeholder EngramBuffer")
    try:  # T11a force-overrides tile_kernels.{quant,moe,transform,config} even when real pkg exists
        from deepinfer.musa_ops.shims import tile_kernels_shim

        tile_kernels_shim.register(sys.modules[__name__], force=True)
    except ImportError:
        logger.info("patch_imports: T11a tile_kernels_shim absent")
    try:  # T11b force-overrides tile_kernels.{mhc,engram} and their *_kernel submodules
        from deepinfer.musa_ops.shims import tile_kernels_mhc_shim

        tile_kernels_mhc_shim.register(sys.modules[__name__], force=True)
    except ImportError:
        logger.info("patch_imports: T11b tile_kernels_mhc_shim absent")
    try:
        from deepinfer.musa_ops import musa_graph_patch

        musa_graph_patch.install()
    except ImportError:
        logger.info("patch_imports: musa_graph_patch absent")
    return dict(_SHIMS)
