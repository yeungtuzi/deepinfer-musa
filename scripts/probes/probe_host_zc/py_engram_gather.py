#!/usr/bin/env python3
"""PRB-14 Python-side probe:
1. Validate upstream engram.py:196-203 cuda_view_for_write on torch_musa
   (isolated subprocesses per mode to avoid context poisoning).
2. Measure PyTorch 264B x N-row gather latency (K in {8, 16, 32, 64})
   from a ~126 MiB host table (500,000 x 264 uint8).
"""
import argparse
import ctypes
import os
import statistics
import subprocess
import sys
import time
import torch
import torch_musa  # noqa: F401


def test_view_mode(mode: str) -> int:
    rt = ctypes.CDLL("/usr/local/musa/lib/libmusart.so")
    rt.musaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    rt.musaHostRegister.restype = ctypes.c_int
    rt.musaHostUnregister.argtypes = [ctypes.c_void_p]
    rt.musaHostUnregister.restype = ctypes.c_int
    rt.musaHostGetDevicePointer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint
    ]
    rt.musaHostGetDevicePointer.restype = ctypes.c_int

    n = 1024  # 4 KiB int32
    cpu = torch.empty(n, dtype=torch.int32, device="cpu")
    ptr = cpu.data_ptr()
    reg_rc = None
    getptr_rc = None
    view_ptr = ptr

    if mode in ("reg_rawptr", "reg_devptr"):
        reg_rc = rt.musaHostRegister(ctypes.c_void_p(ptr), ctypes.c_size_t(cpu.nbytes), ctypes.c_uint(2))
        if mode == "reg_devptr" and reg_rc == 0:
            dp = ctypes.c_void_p()
            getptr_rc = rt.musaHostGetDevicePointer(ctypes.byref(dp), ctypes.c_void_p(ptr), ctypes.c_uint(0))
            if getptr_rc == 0:
                view_ptr = dp.value

    dev = torch.device("musa", torch.musa.current_device())
    try:
        storage = torch._C._construct_storage_from_data_pointer(view_ptr, dev, cpu.nbytes)
        view = torch.empty(0, dtype=cpu.dtype, device=dev).set_(storage, 0, cpu.shape, cpu.stride())
    except Exception as e:
        print(f"VIEW|{mode}|CONSTRUCT_FAIL|reg_rc={reg_rc}|getptr_rc={getptr_rc}|err={type(e).__name__}: {e}")
        if reg_rc == 0:
            rt.musaHostUnregister(ctypes.c_void_p(ptr))
        return 0

    out = torch.empty_like(view)
    try:
        cpu.copy_(torch.arange(n, dtype=torch.int32) + 1000)
        out.copy_(view)
        torch.musa.synchronize()
        r1 = out.cpu()
        ok1 = bool(torch.equal(r1, cpu))

        cpu.copy_(torch.arange(n, dtype=torch.int32) * 3 + 7777)
        out.copy_(view)
        torch.musa.synchronize()
        r2 = out.cpu()
        ok2 = bool(torch.equal(r2, cpu))

        print(f"VIEW|{mode}|PASS={ok1 and ok2}|ok1={ok1}|ok2={ok2}|reg_rc={reg_rc}|getptr_rc={getptr_rc}|ptr_same={view_ptr == ptr}")
    except Exception as e:
        print(f"VIEW|{mode}|COPY_FAIL|reg_rc={reg_rc}|getptr_rc={getptr_rc}|err={type(e).__name__}: {e}")
    del view, storage
    if reg_rc == 0:
        rt.musaHostUnregister(ctypes.c_void_p(ptr))
    return 0


def bench_gather():
    rows, row_bytes = 500_000, 264
    print(f"PY_ENGRAM|rows={rows}|row_bytes={row_bytes}|mb={rows * row_bytes / (1024 * 1024):.2f}", flush=True)

    table_cpu = torch.randint(0, 256, (rows, row_bytes), dtype=torch.uint8)
    table_pin = table_cpu.clone().pin_memory()

    Ks = [8, 16, 32, 64]
    warmup, iters = 20, 200

    for K in Ks:
        idx_a = torch.randint(0, rows, (K,), dtype=torch.int64)
        idx_b = torch.randint(0, rows, (K,), dtype=torch.int64)
        pinned_stage = torch.empty((K, row_bytes), dtype=torch.uint8, pin_memory=True)
        dev_out = torch.empty((K, row_bytes), dtype=torch.uint8, device="musa:0")

        def run_p1(tbl, idx):
            g = torch.index_select(tbl, 0, idx)
            d = g.to("musa:0")
            torch.musa.synchronize()
            return d

        def run_p2(tbl, idx):
            torch.index_select(tbl, 0, idx, out=pinned_stage)
            dev_out.copy_(pinned_stage, non_blocking=True)
            torch.musa.synchronize()
            return dev_out

        for name, fn, tbl in [
            ("py_pageable_to", run_p1, table_cpu),
            ("py_pageable_pin_stage", run_p2, table_cpu),
            ("py_pinned_pin_stage", run_p2, table_pin),
        ]:
            d1 = fn(tbl, idx_a).cpu()
            ok1 = bool(torch.equal(d1, tbl[idx_a]))
            tbl[idx_b[0], 0] = (int(tbl[idx_b[0], 0]) + 17) & 0xFF
            d2 = fn(tbl, idx_b).cpu()
            ok2 = bool(torch.equal(d2, tbl[idx_b]))
            if not (ok1 and ok2):
                print(f"PY_GATHER|{name}|K={K}|FAIL|ok1={ok1}|ok2={ok2}", flush=True)
                continue

            idxs = [torch.randint(0, rows, (K,), dtype=torch.int64) for _ in range(iters)]
            for w in range(warmup):
                fn(tbl, idxs[w % iters])
            times = []
            for it in range(iters):
                t0 = time.perf_counter_ns()
                fn(tbl, idxs[it])
                t1 = time.perf_counter_ns()
                times.append((t1 - t0) / 1e3)
            times.sort()
            med = statistics.median(times)
            p95 = times[int(iters * 0.95)]
            print(f"PY_GATHER|{name}|K={K}|bytes={K*row_bytes}|PASS|med_us={med:.2f}|p95_us={p95:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-view", choices=["unreg", "reg_rawptr", "reg_devptr"])
    args = ap.parse_args()
    if args.test_view:
        sys.exit(test_view_mode(args.test_view))

    for m in ("unreg", "reg_rawptr", "reg_devptr"):
        r = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--test-view", m],
            capture_output=True, text=True, timeout=30
        )
        out = (r.stdout + r.stderr).strip().splitlines()
        print(out[-1] if out else f"VIEW|{m}|EMPTY|rc={r.returncode}", flush=True)
    bench_gather()


if __name__ == "__main__":
    main()
