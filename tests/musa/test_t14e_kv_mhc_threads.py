"""T14E regression tests: _scatter_slots bit-exactness, _sinkhorn custom-stream guard, and thread safety."""
from __future__ import annotations

import threading

import pytest
import torch

import deepinfer  # noqa: F401
from deepinfer.model_executor.layers.tilelang_ops.musa.kv_ops import _scatter_slots
from deepinfer.musa_ops.shims.tile_kernels_mhc_shim import _sinkhorn


def _musa_available() -> bool:
    return hasattr(torch, "musa") and torch.musa.is_available()


pytestmark = pytest.mark.skipif(not _musa_available(), reason="MUSA device required")


def _ref_scatter_cpu(cache_u8: torch.Tensor, slots: list[int], values_u8: torch.Tensor, block_size: int) -> torch.Tensor:
    out = cache_u8.clone()
    for i, s in enumerate(slots):
        if s >= 0:
            out[s // block_size, s % block_size] = values_u8[i]
    return out


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16, torch.uint8])
@pytest.mark.parametrize("noncontig", [False, True])
@pytest.mark.parametrize("slots_list", [[-1, -1, -1, -1], [0, 0, 0, 0], [0, -1, 127, 128, -1, 511, 2047]])
def test_scatter_slots_bit_exact(dtype: torch.dtype, noncontig: bool, slots_list: list[int]) -> None:
    dev = torch.device("musa:0")
    block_size, width = 128, 64
    n = len(slots_list)
    if noncontig:
        raw = torch.zeros((32, 114048), dtype=torch.uint8, device=dev)
        es = torch.empty((), dtype=dtype).element_size()
        cache = raw[:, : block_size * width * es].view(32, block_size, width * es).view(dtype)
    else:
        cache = torch.zeros((32, block_size, width), dtype=dtype, device=dev)
    vals_u8 = torch.arange(n * width, dtype=torch.int64, device=dev).remainder(127).to(torch.uint8).view(n, width)
    vals = vals_u8.view(dtype) if dtype == torch.float8_e4m3fn else vals_u8.to(dtype)
    slots = torch.tensor(slots_list, dtype=torch.int32, device=dev)

    ref = _ref_scatter_cpu(cache.view(torch.uint8).cpu(), slots_list, vals.view(torch.uint8).cpu(), block_size)
    _scatter_slots(cache, slots, vals, block_size)
    torch.musa.synchronize()
    assert torch.equal(cache.view(torch.uint8).cpu(), ref)


def test_sinkhorn_custom_stream_matches_default_stream() -> None:
    dev = torch.device("musa:0")
    x = torch.linspace(-1.0, 1.0, 6 * 4 * 4, dtype=torch.float32, device=dev).view(6, 4, 4)
    torch.musa.synchronize()
    ref = _sinkhorn(x, 20, 1e-6).cpu()

    stream = torch.musa.Stream()
    with torch.musa.stream(stream):
        out = _sinkhorn(x, 20, 1e-6)
    stream.synchronize()
    diff = float((out.cpu() - ref).abs().max().item())
    assert diff <= 1e-6, f"custom stream sinkhorn diff={diff}"


@pytest.mark.parametrize("use_custom_streams", [False, True])
def test_concurrent_scatter_and_sinkhorn_no_hang_and_exact(use_custom_streams: bool) -> None:
    dev = torch.device("musa:0")
    raw = torch.zeros((1024, 114048), dtype=torch.uint8, device=dev)
    cache = raw[:, : 128 * 576].view(1024, 128, 576).view(torch.float8_e4m3fn)
    vals = torch.arange(6 * 576, dtype=torch.int64, device=dev).remainder(127).to(torch.uint8).view(6, 576).view(torch.float8_e4m3fn)
    slots = torch.tensor([0, 1, -1, 130, 511, 1024], dtype=torch.int32, device=dev)
    x = torch.linspace(-1.0, 1.0, 6 * 4 * 4, dtype=torch.float32, device=dev).view(6, 4, 4)

    torch.musa.synchronize()
    ref_sink = _sinkhorn(x, 20, 1e-6).cpu()
    _scatter_slots(cache, slots, vals, 128)
    torch.musa.synchronize()
    ref_rows = cache.view(torch.uint8)[[0, 0, 1, 3, 8], [0, 1, 2, 127, 0]].cpu().clone()
    raw.zero_()
    torch.musa.synchronize()

    sa = torch.musa.Stream() if use_custom_streams else None
    sb = torch.musa.Stream() if use_custom_streams else None
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []
    sink_res: list[torch.Tensor] = []

    def _run_scatter() -> None:
        try:
            torch.musa.set_device(0)
            barrier.wait(timeout=10)
            if sa is not None:
                with torch.musa.stream(sa):
                    for _ in range(40):
                        _scatter_slots(cache, slots, vals, 128)
                sa.synchronize()
            else:
                for _ in range(40):
                    _scatter_slots(cache, slots, vals, 128)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _run_sinkhorn() -> None:
        try:
            torch.musa.set_device(0)
            barrier.wait(timeout=10)
            out = torch.empty(0)
            if sb is not None:
                with torch.musa.stream(sb):
                    for _ in range(40):
                        out = _sinkhorn(x, 20, 1e-6)
                sb.synchronize()
            else:
                for _ in range(40):
                    out = _sinkhorn(x, 20, 1e-6)
            sink_res.append(out.cpu())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    ta = threading.Thread(target=_run_scatter)
    tb = threading.Thread(target=_run_sinkhorn)
    ta.start()
    tb.start()
    ta.join(timeout=30)
    tb.join(timeout=30)
    assert not ta.is_alive() and not tb.is_alive(), "concurrent threads hung"
    assert not errors, f"thread error: {errors[0]}"
    torch.musa.synchronize()

    got_rows = cache.view(torch.uint8)[[0, 0, 1, 3, 8], [0, 1, 2, 127, 0]].cpu()
    assert torch.equal(got_rows, ref_rows)
    assert float((sink_res[0] - ref_sink).abs().max().item()) <= 1e-6
