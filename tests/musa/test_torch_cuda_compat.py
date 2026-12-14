# SPDX-License-Identifier: Apache-2.0
"""T8: torch.cuda.* bridge on MUSA (PRB-04 4 gaps + Stream.cuda_stream)."""
from __future__ import annotations

import importlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")


@pytest.fixture(scope="module")
def bridge():
    from deepinfer.musa_ops import torch_cuda_bridge

    torch_cuda_bridge.install()
    return torch_cuda_bridge


def test_install_idempotent(bridge):
    first = bridge.install()
    assert first == bridge.install() == bridge.installed()
    for name in ("CUDAGraph", "graph", "is_current_stream_capturing", "cudart",
                 "get_sync_debug_mode", "set_sync_debug_mode"):
        assert name in first
    assert "Stream.cuda_stream" in first


def test_cudagraph_accepts_keep_graph(bridge):
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    assert isinstance(graph._graph, torch.musa.MUSAGraph)  # wrapper, see bridge docstring
    assert torch.cuda.CUDAGraph(keep_graph=False) is not None
    assert callable(graph.replay) and callable(graph.instantiate)
    assert hasattr(torch.cuda, "graph")


def test_is_current_stream_capturing(bridge):
    assert torch.cuda.is_current_stream_capturing() is False


def test_sync_debug_mode_stub(bridge):
    old = torch.cuda.set_sync_debug_mode("error")
    assert torch.cuda.get_sync_debug_mode() == "error"
    assert torch.cuda.set_sync_debug_mode(old) == "error"
    assert torch.cuda.get_sync_debug_mode() == old


def test_cudart_proxy(bridge):
    cudart = torch.cuda.cudart()
    assert cudart is not None
    with pytest.raises(AttributeError, match="not supported on MUSA: cudaMalloc"):
        cudart.cudaMalloc(1)


def test_event_and_stream_cuda_stream(bridge):
    event = torch.cuda.Event()
    event.record()
    event.synchronize()
    stream = torch.cuda.Stream()
    assert isinstance(stream.cuda_stream, int)
    assert torch.cuda.current_stream().cuda_stream == torch.musa.current_stream().stream_id


def test_pin_via_cudart(bridge):
    import numpy as np

    from deepinfer.platform import get_platform

    platform = get_platform()
    assert type(platform).__name__ == "PlatformMusa"
    buf = np.zeros(4096, dtype=np.uint8)
    rc = torch.cuda.cudart().cudaHostRegister(buf.ctypes.data, buf.nbytes, 0)
    assert rc == 0, "musaHostRegister failed (PRB-15 ctypes path)"
    assert buf.ctypes.data in platform._pinned
    assert torch.cuda.cudart().cudaHostUnregister(buf.ctypes.data) == 0
    assert buf.ctypes.data not in platform._pinned


def test_platform_activation_installs(bridge):
    from deepinfer.platforms.musa import PlatformMusa

    PlatformMusa()
    assert bridge.installed()


@pytest.mark.parametrize("mod", ["deepinfer.timer", "deepinfer.ve.schema"])
def test_import_side_effect_free(bridge, mod):
    importlib.import_module(mod)


def test_import_worker_base_or_skip(bridge):
    """worker.base's import chain needs third-party extensions; skip if unbuilt."""
    try:
        importlib.import_module("deepinfer.worker.base")
    except ImportError as exc:
        pytest.skip(f"needs unavailable extension: {exc}")


def test_torch_module_no_hot_inspect_signature(bridge, monkeypatch):
    import inspect
    import torch

    def _boom(*args, **kwargs):
        raise AssertionError("hot inspect.signature called during torch attribute access")

    monkeypatch.setattr(inspect, "signature", _boom)
    for attr in ("zeros", "empty", "arange", "cat", "where", "rsqrt", "bmm", "bfloat16", "float32", "Tensor"):
        assert getattr(torch, attr) is not None
    t0 = torch.zeros(2, device="cuda")
    t1 = torch.empty(2, device=torch.device("cuda:0"))
    assert t0.device.type == "musa" and t1.device.type == "musa"
