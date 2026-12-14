"""T14E minimal two-thread reproducer: _scatter_slots + _sinkhorn on MUSA."""
from __future__ import annotations

import faulthandler
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

import deepinfer  # noqa: F401  (initialises MUSA bridge)
from deepinfer.model_executor.layers.tilelang_ops.musa.kv_ops import _scatter_slots
from deepinfer.musa_ops.shims.tile_kernels_mhc_shim import _sinkhorn


def _make_inputs(device: torch.device):
    raw = torch.zeros((8192, 114048), dtype=torch.uint8, device=device)
    cache = raw[:, : 128 * 576].view(8192, 128, 576).view(torch.float8_e4m3fn)
    vals = torch.arange(6 * 576, dtype=torch.int64, device=device).remainder(127).to(torch.uint8).view(6, 576).view(torch.float8_e4m3fn)
    slots = torch.tensor([0, 1, -1, 130, 511, 1024], dtype=torch.int32, device=device)
    x = torch.linspace(-1.0, 1.0, 6 * 4 * 4, dtype=torch.float32, device=device).view(6, 4, 4)
    return raw, cache, vals, slots, x


def _run_mode(mode: str, n_iter: int = 150, warmup: int = 3) -> tuple[float, torch.Tensor, torch.Tensor]:
    dev = torch.device("musa:0")
    raw, cache, vals, slots, x = _make_inputs(dev)
    lock = threading.Lock()
    s_out: list[torch.Tensor] = []
    errors: list[BaseException] = []

    def step_scatter(idx: int) -> None:
        raw.zero_() if idx == 0 else None
        _scatter_slots(cache, slots, vals, 128)

    def step_sinkhorn() -> torch.Tensor:
        return _sinkhorn(x, 20, 1e-6)

    for _ in range(warmup):
        _scatter_slots(cache, slots, vals, 128)
        _sinkhorn(x, 20, 1e-6)
    raw.zero_()
    torch.musa.synchronize()

    t0 = time.perf_counter()
    if mode == "serialized":
        last = torch.empty(0)
        for i in range(n_iter):
            step_scatter(i)
            last = step_sinkhorn()
        s_out.append(last)
    else:
        sa = torch.musa.Stream() if mode == "concurrent_streams" else None
        sb = torch.musa.Stream() if mode == "concurrent_streams" else None
        barrier = threading.Barrier(2)

        def run_worker(fn, stream) -> None:
            try:
                torch.musa.set_device(0)
                barrier.wait(timeout=10)
                with (torch.musa.stream(stream) if stream is not None else _nullctx()):
                    for i in range(n_iter):
                        if mode == "concurrent_locked":
                            with lock:
                                res = fn(i)
                        else:
                            res = fn(i)
                if res is not None:
                    s_out.append(res)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        ta = threading.Thread(target=run_worker, args=(lambda i: step_scatter(i), sa), name="t_scatter")
        tb = threading.Thread(target=run_worker, args=(lambda _i: step_sinkhorn(), sb), name="t_sinkhorn")
        ta.start()
        tb.start()
        ta.join(timeout=60)
        tb.join(timeout=60)
        if ta.is_alive() or tb.is_alive():
            raise TimeoutError(f"mode={mode} hung: scatter_alive={ta.is_alive()} sinkhorn_alive={tb.is_alive()}")
        if errors:
            raise errors[0]
        if sa is not None:
            sa.synchronize()
        if sb is not None:
            sb.synchronize()

    torch.musa.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    # Return compacted written cache rows + sinkhorn output on CPU for parity checks.
    written = cache.view(torch.uint8)[[0, 0, 1, 3, 8], [0, 1, 2, 127, 0]].cpu().clone()
    return elapsed_ms, written, s_out[-1].cpu().clone()


class _nullctx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> None:
        return None


def main() -> int:
    os.environ.setdefault("MUSA_VISIBLE_DEVICES", "0")
    faulthandler.enable()
    faulthandler.dump_traceback_later(20, repeat=True)
    try:
        modes = ("serialized", "concurrent_unlocked", "concurrent_locked", "concurrent_streams")
        ref_cache = ref_sink = None
        for mode in modes:
            ms, w_cache, w_sink = _run_mode(mode)
            if ref_cache is None:
                ref_cache, ref_sink = w_cache, w_sink
                print(f"[t14e_threads] mode={mode:20s} elapsed={ms:8.2f} ms (ref)", flush=True)
            else:
                cache_ok = torch.equal(w_cache, ref_cache)
                diff = float((w_sink - ref_sink).abs().max().item())
                print(
                    f"[t14e_threads] mode={mode:20s} elapsed={ms:8.2f} ms cache_eq={cache_ok} sink_max_diff={diff:.2e}",
                    flush=True,
                )
                assert cache_ok, f"{mode}: cache mismatch"
                assert diff <= 1e-6, f"{mode}: sinkhorn diff {diff}"
        print("[t14e_threads] ALL MODES PASSED (no hang)", flush=True)
        return 0
    finally:
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    raise SystemExit(main())
