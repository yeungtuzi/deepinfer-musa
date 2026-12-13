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

import inspect
import logging
import threading
import types

import torch as _TORCH

__all__ = ["install", "installed"]

_LOG = logging.getLogger(__name__)
_INSTALLED: list[str] = []
_TENSOR_CUDA_PATCHED = False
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
        if name == "cudaMemGetInfo":
            def cudaMemGetInfo(device: object = None) -> tuple[int, int]:
                """torch 2.9 `memory.mem_get_info` calls `cudart().cudaMemGetInfo(device_idx)` and
                expects `(free, total)` back."""
                import torch

                free, total = torch.musa.mem_get_info()
                return int(free), int(total)
            return cudaMemGetInfo
        raise AttributeError(f"not supported on MUSA: {name}")

def _cudart_proxy():
    proxy = _CudartProxy()
    # `cudart().cudaMemGetInfo()` is how the runtime sizes the KV-cache pool; torch.musa exposes
    # the same query, so route it instead of raising (first hit: cache_engine sizing after load).
    return proxy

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
        elif isinstance(obj, type):
            type.__setattr__(obj, "__deepinfer_bridge__", name)
        setattr(torch.cuda, name, obj)
        done.append(name)
    return done

def _fix_cuda_factory_defaults() -> list[str]:
    """Retarget the device-kwarg defaults that were captured as `torch.device("cuda")` (T12a).

    `torch.nn.Module` and `torch.nn.Conv3d` bind a `device=None` default that Python has already
    turned into `torch.device("cuda")`; C10 then allocates a CUDA tensor, for which a MUSA build
    registers no kernels ("vital place for vision encoder construction").
    """
    import torch

    fixed = []
    for owner in (torch.nn.Module.__init__, torch.nn.Conv3d.__init__):
        defaults = owner.__defaults__ or ()
        if any(isinstance(d, torch.device) and d.type == "cuda" for d in defaults):
            owner.__defaults__ = tuple(
                torch.device("musa", d.index) if isinstance(d, torch.device) and d.type == "cuda" else d for d in defaults
            )
            fixed.append(owner.__qualname__)
    return fixed


_DEVICE_CONTEXT_PATCHED = False


def _patch_device_context() -> bool:
    """Make the DeviceContext modes injected by context managers resolve `cuda` to MUSA (T12a).

    `torch.utils._device.DeviceContext` sits between any `torch.device("cuda")` context manager and
    the factory: with the outer context pushing `cuda`, the factory would receive a CUDA device and
    fail with "PyTorch is not linked with support for cuda devices". Patching the class covers the
    outer context, `torch.set_default_device(...)` and any third-party nesting in one place.
    """
    global _DEVICE_CONTEXT_PATCHED
    if _DEVICE_CONTEXT_PATCHED:
        return False
    from torch.utils._device import DeviceContext

    original = DeviceContext.__torch_function__

    def __torch_function__(self: object, func: object, types: object, args: object = (), kwargs: object = None) -> object:
        if getattr(self.device, "type", "") == "cuda":
            self.device = cuda_device(self.device)
        return original(self, func, types, args, kwargs)

    DeviceContext.__torch_function__ = __torch_function__
    _DEVICE_CONTEXT_PATCHED = True
    return True


def _patch_tensor_cuda_method() -> bool:
    """`Tensor.cuda()` / `nn.Module.cuda()` take no `device=` kwarg, so the module-level factory
    wrapper cannot reach them; without this every `.cuda()` raises
    "PyTorch is not linked with support for cuda devices" (first hit in the EP8 bring-up:
    `parallel_state.py:187 dist.all_reduce(torch.zeros(1).cuda())`)."""
    global _TENSOR_CUDA_PATCHED
    if _TENSOR_CUDA_PATCHED:
        return False
    import torch
    import torch.nn as nn

    def index_of(device: object) -> int:
        return torch.musa.current_device() if device is None else int(cuda_device(device).index)

    def tensor_cuda(self: torch.Tensor, device: object = None, non_blocking: bool = False) -> torch.Tensor:
        return self.to(torch.device("musa", index_of(device)), non_blocking=non_blocking)

    def module_cuda(self: nn.Module, device: object = None) -> nn.Module:
        target = torch.device("musa", index_of(device))
        return self._apply(lambda t: t.to(target))

    torch.Tensor.cuda = tensor_cuda
    nn.Module.cuda = module_cuda
    _TENSOR_CUDA_PATCHED = True
    return True


class _MusaDeviceGuard:
    """`torch.device("cuda")` stand-in that binds the MUSA context manager (T12a).

    `with torch.device("cuda")` routes through `torch.cuda.device`, and this is the only way to
    reach the bridge from a factory function whose default was captured *before* installation.
    """

    __deepinfer_bridge__ = "device"

    def __init__(self, device: object) -> None:
        self._ctx = _MusaDeviceContext(device)

    def __enter__(self) -> None:
        import torch
        from torch.utils._device import DeviceContext

        # torch's own context manager only swaps the CUDA device; the default device (which decides
        # the device of `torch.tensor(...)`/`torch.empty(...)` without a kwarg) must follow (T12a).
        # `torch.set_default_device` itself is unusable here: it resolves the CUDA accelerator first.
        self._ctx.__enter__()
        self._default = DeviceContext(torch.device("musa", torch.musa.current_device()))
        self._default.__enter__()

    def __exit__(self, *exc: object) -> bool:
        self._default.__exit__(*exc)
        return self._ctx.__exit__(*exc)

    def __getitem__(self, key: object) -> object:
        # `torch.device | str` annotations subscript the object; forward to the real class.
        return _TORCH.device[key]

    def __getattr__(self, name: str) -> object:
        return getattr(_TORCH.device, name)


class _MusaDeviceContext:
    """`torch.cuda.device(i)` replacement (T12a).

    torch 2.9's `torch.cuda.device.__enter__` calls `torch.cuda._exchange_device`, absent on a
    MUSA build; `get_model` (model_loader.py:70) enters `with torch.device("cuda")` around every
    construction, so the default device has to be switched through torch.musa.
    """

    __deepinfer_bridge__ = "device"

    def __init__(self, device: object) -> None:
        import torch

        self.idx = None if device is None else torch.musa._get_device_index(device, optional=True)
        self.prev_idx = -1

    def __enter__(self) -> None:
        import torch

        self.prev_idx = torch.musa.current_device()
        if self.idx is not None and self.idx >= 0:
            torch.musa.set_device(self.idx)

    def __exit__(self, *exc: object) -> bool:
        import torch

        if self.prev_idx >= 0:
            torch.musa.set_device(self.prev_idx)
        return False


_TORCH_MODULE = None


def cuda_device(device: object = None) -> torch.device:
    """Resolve `device` (None / "cuda[:i]" / cuda `torch.device`) onto MUSA; other devices pass through."""
    torch = _TORCH  # module level, not the (rebound) sys.modules entry

    if device is None:
        return torch.device("musa", torch.musa.current_device())
    if isinstance(device, str) and device.split(":", 1)[0] == "cuda":
        index = device.partition(":")[2]
        return torch.device("musa", int(index) if index else torch.musa.current_device())
    if isinstance(device, torch.device) and device.type == "cuda":
        return torch.device("musa", device.index)
    return device


class _MusaTorchModule(types.ModuleType):
    """`torch` module whose device-typed defaults treat "cuda" as MUSA (T12a).

    The runtime writes `device="cuda"` at ~450 allocation sites; on a MUSA build that string reaches
    C10 as a CUDA device, which has no kernels. Rewriting those sites is the porting work this bridge
    stands in for, so the rewrite happens once at the module boundary: set_default_device and the
    torch.musa namespace stay untouched.
    """

    _CACHE: dict[str, object] = {}

    def __getattribute__(self, name: str) -> object:
        value = types.ModuleType.__getattribute__(self, name)
        if name.startswith("_") or name in ("device", "musa", "nn", "autograd", "set_default_device"):
            return value
        # Only factories that take a `device` kwarg: classes (Tensor, dtype objects, ...), namespaces
        # and non-device functions must stay the exact objects third-party code type-checks against.
        if not _takes_device(value):
            return value
        if getattr(value, "__deepinfer_cuda_defaults__", False):
            return value
        # `torch.zeros` can surface as a C builtin that refuses attribute assignment, so the wrapper
        # is cached per name instead of being flagged on the object itself.
        cached = _MusaTorchModule._CACHE.get(name)
        if cached is None or getattr(cached, "__wrapped__", None) is not value:
            cached = _cuda_default_wrapper(value)
            cached.__wrapped__ = value
            _MusaTorchModule._CACHE[name] = cached
        return cached

    # The wrapper above makes every attribute read run ``inspect.signature`` on the torch object. On the
    # MUSA build that lands in ``PyThreadState_Get`` with the GIL released (SIGSEGV in
    # ``inspect._signature_from_builtin``, T13Y gate t13z5), so the common factories are bound as
    # class attributes once, under the GIL, and never go through ``__getattribute__`` again.
    _PREBOUND = (
        "arange", "empty", "empty_like", "full", "full_like", "linspace", "ones", "ones_like", "rand", "randint",
        "randn", "tensor", "zeros", "zeros_like", "from_numpy", "as_tensor", "scalar_tensor", "eye", "logspace",
        "randperm",
    )

    def prebind_factories(self) -> None:
        """Bind the wrapped common factories as attributes (runs under the GIL, once per install)."""
        for _name in self._PREBOUND:
            _obj = self.__dict__.get(_name) or types.ModuleType.__getattribute__(self, _name)
            if _takes_device(_obj) and not getattr(_obj, "__deepinfer_cuda_defaults__", False):
                _wrapped = _cuda_default_wrapper(_obj)
                _wrapped.__wrapped__ = _obj
                self._CACHE[_name] = _wrapped
                self.__dict__[_name] = _wrapped  # found before ``__getattribute__`` runs


def _takes_device(fn: object) -> bool:
    """True for the torch tensor factories that accept a `device=`/`device` argument."""
    if not callable(fn):
        return False
    try:
        return "device" in inspect.signature(fn).parameters
    except (TypeError, ValueError):  # C builtins such as torch.zeros expose no signature
        doc = (getattr(fn, "__doc__", "") or "").split("\n", 2)
        return len(doc) > 2 and "device" in doc[2]


def _cuda_default_wrapper(fn: object) -> object:
    if getattr(fn, "__deepinfer_cuda_defaults__", False):
        return fn

    def wrapper(*args: object, **kwargs: object) -> object:
        device = kwargs.get("device")
        # Both spellings reach C10 verbatim and a MUSA build has no CUDA kernels: the string form
        # from ~450 `device="cuda"` sites and `torch.device("cuda")` from `vision_encoder/vit.py:82`.
        if (isinstance(device, str) and device.split(":", 1)[0] == "cuda") or (
            isinstance(device, _TORCH.device) and device.type == "cuda"
        ):
            kwargs["device"] = cuda_device(device)
        return fn(*args, **kwargs)

    wrapper.__deepinfer_cuda_defaults__ = True
    wrapper.__name__ = getattr(fn, "__name__", "torch_call")
    return wrapper


def install_cuda_defaults() -> bool:
    """Swap `sys.modules["torch"]` for `_MusaTorchModule`; idempotent."""
    global _TORCH_MODULE
    import sys

    import torch

    if isinstance(sys.modules.get("torch"), _MusaTorchModule):
        return False
    _TORCH_MODULE = torch
    module = _MusaTorchModule("torch")
    module.__dict__.update(torch.__dict__)
    module.prebind_factories()
    sys.modules["torch"] = module
    return True



def is_available() -> bool:
    import torch

    return torch.musa.is_available()


def device_count() -> int:
    import torch

    return torch.musa.device_count()


def current_device() -> int:
    import torch

    return torch.musa.current_device()


def set_device(device: object) -> None:
    import torch

    torch.musa.set_device(cuda_device(device))


def _patch_device_properties() -> bool:
    """`torch.cuda.get_device_properties(dev)` reads CUDA capabilities; on MUSA return torch.musa's."""
    import torch

    if getattr(torch.cuda.get_device_properties, "__deepinfer_bridge__", None):
        return False

    def get_device_properties(device: object = None):
        if device is None:
            index = torch.musa.current_device()
        elif isinstance(device, int):
            index = device
        else:
            resolved = cuda_device(device)
            index = resolved.index if getattr(resolved, "index", None) is not None else torch.musa.current_device()
        return torch.musa.get_device_properties(index)

    get_device_properties.__deepinfer_bridge__ = "get_device_properties"  # type: ignore[attr-defined]
    torch.cuda.get_device_properties = get_device_properties
    torch.cuda._get_device_properties = get_device_properties
    return True


def _patch_cuda_memory() -> bool:
    """`torch.cuda.memory.mem_get_info()` shells out to `cudart()`; point it at `torch.musa`."""
    import torch
    from torch.cuda import memory as cuda_memory

    if getattr(cuda_memory.mem_get_info, "__deepinfer_bridge__", None):
        return False

    def mem_get_info(device: object = None):
        free, total = torch.musa.mem_get_info(torch.device(device) if device is not None else torch.musa.current_device())
        return int(free), int(total)

    mem_get_info.__deepinfer_bridge__ = "mem_get_info"  # type: ignore[attr-defined]
    cuda_memory.mem_get_info = mem_get_info
    return True


def _patch_cache_ops() -> list[str]:
    """Route the allocator cache-release calls at `torch.musa` (T13T2).

    `torch.cuda.empty_cache()` (torch 2.9.1) is `if is_initialized(): torch._C._cuda_emptyCache()`.
    A torch_musa build has no CUDA runtime, so `torch.cuda.is_initialized()` is permanently False
    (measured: False right after a `musa` allocation) and the call is a silent no-op. Every
    `empty_cache()` in the runtime (`worker/base.py:217,229`, `cache_engine.py:928`,
    `deepseek.py:320`, `eplb/__init__.py:198`) then leaves its blocks in the caching allocator,
    which is what makes `worker/base.py:250` compute `non_torch=29 GiB` out of released memory.
    `torch.cuda.ipc_collect()` and `torch.cuda.memory_summary()` are gated the same way.
    """
    import torch
    from torch.cuda import memory as cuda_memory

    done: list[str] = []

    def empty_cache() -> None:
        torch.musa.empty_cache()

    def ipc_collect() -> bool:
        # Device-to-device IPC handles are not what `torch.cuda.ipc_collect` would close on MUSA;
        # `torch.musa.ipc_collect` exists (measured), so it is the honest forward.
        torch.musa.ipc_collect()
        return True

    def memory_summary(device: object = None, *args: object, **kwargs: object) -> str:
        return torch.musa.memory_summary(device, *args, **kwargs)

    empty_cache.__deepinfer_bridge__ = "empty_cache"  # type: ignore[attr-defined]
    ipc_collect.__deepinfer_bridge__ = "ipc_collect"  # type: ignore[attr-defined]
    memory_summary.__deepinfer_bridge__ = "memory_summary"  # type: ignore[attr-defined]
    for target, name, fn in (
        (torch.cuda, "empty_cache", empty_cache),
        (cuda_memory, "empty_cache", empty_cache),
        (torch.cuda, "ipc_collect", ipc_collect),
        (torch.cuda, "memory_summary", memory_summary),
    ):
        if getattr(getattr(target, name, None), "__deepinfer_bridge__", None) == name:
            done.append(name)
            continue
        setattr(target, name, fn)
        done.append(name)
    return done


def _patch_c_private() -> list[str]:
    """`torch.cuda.current_device()`/`set_device()` call `torch._C._cuda_*`, which a MUSA build lacks."""
    import torch

    done = []
    def synchronize(device: object = None) -> None:
        torch.musa.synchronize(device)

    def reset_peak_memory_stats(device: object = None) -> None:
        torch.musa.reset_peak_memory_stats(device)

    def set_allocator_settings(settings: str) -> None:
        """`worker/base.py:177` only tunes the allocator; the MUSA allocator (eager, T13) has no switch."""
        _LOG.debug("ignoring allocator settings on MUSA: %s", settings)

    original_construct_storage = torch._C._construct_storage_from_data_pointer

    def construct_storage_from_data_pointer(ptr: int, device: object = None, nbytes: int = 0):
        """`engram.py:202` wraps *host-pinned* Engram rows as a CUDA-tagged view before the DeepEP write.

        MUSA's `_construct_storage_from_data_pointer` rejects a host pointer tagged `musa`
        ("MUSA error: invalid argument"), so the tag stays `cpu`: the host pointer really is host
        memory, and `engram_buffer._pin_and_append` only reads it (`src.detach()` / `is_pinned()`).
        """
        if (isinstance(device, _TORCH.device) and device.type in ("cuda", "musa")) or (
            isinstance(device, str) and device.split(":", 1)[0] in ("cuda", "musa")
        ):
            device = _TORCH.device("cpu")
        if device.type == "cpu": return original_construct_storage(ptr, device, nbytes)
        raise RuntimeError(
            "torch._C._construct_storage_from_data_pointer: MUSA cannot tag a host pointer as device "
            f"memory (ptr={ptr:#x}, nbytes={nbytes}); engram rows are host-pinned and must be wrapped "
            "without this call (see deepinfer/musa_ops/engram_pin.py)"
        )

    torch._C._construct_storage_from_data_pointer = construct_storage_from_data_pointer
    done.append("_construct_storage_from_data_pointer")

    for name, fn in (
        ("_cuda_getDevice", current_device),
        ("_cuda_setDevice", set_device),
        ("_cuda_synchronize", synchronize),
        ("_cuda_resetPeakMemoryStats", reset_peak_memory_stats),
        ("_accelerator_setAllocatorSettings", set_allocator_settings),
    ):
        setattr(torch._C, name, fn)  # the C extension module allows attribute assignment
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
            current_device=current_device,
            set_device=set_device,
            synchronize=torch.musa.synchronize,
            reset_peak_memory_stats=torch.musa.reset_peak_memory_stats,
            memory_allocated=torch.musa.memory_allocated,
            max_memory_allocated=torch.musa.max_memory_allocated,
            device=_MusaDeviceGuard,
        )
        _patch_c_private()
        _patch_cuda_memory()
        patched.extend(_patch_cache_ops())
        _patch_device_properties()
        _fix_cuda_factory_defaults()
        _patch_device_context()
        install_cuda_defaults()
        _patch_new()
        _patch_stream()
        if _patch_tensor_cuda_method():
            patched.extend(["Tensor.cuda", "Module.cuda"])
        patched.extend(["Event", "Stream", "Stream.cuda_stream", "current_stream"])
        _INSTALLED = patched
        _LOG.debug("torch.cuda bridge installed: %s", patched)
        return list(_INSTALLED)

def installed() -> list[str]:
    return list(_INSTALLED)
