#!/usr/bin/env python3
"""PRB-15: host pinned-memory semantics probe on MUSA (torch 2.9.1 + torch_musa 2.9.1).

Per API: returned device / is_pinned / peak-RSS delta / full exception. Then
H2D/D2H bandwidth (median of 60, two-pattern correctness pre-check) for
pageable vs each pinned path at 1 MiB and 16 MiB. Read-only; no port code
changed. Feeds docs/musa/PROBE_PINNED.md. Usage: probe_pinned.py [sem|bw|all].
"""
import ctypes, inspect, os, resource, statistics, sys, time  # noqa: E401
import numpy as np
import torch
import torch_musa  # noqa: F401  (registers torch.musa.*)
_RT = os.path.join(os.environ.get("MUSA_HOME", "/usr/local/musa"), "lib", "libmusart.so")
RT = ctypes.CDLL(_RT)
RT.musaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
RT.musaHostRegister.restype = ctypes.c_int
RT.musaHostUnregister.argtypes = [ctypes.c_void_p]
RT.musaHostUnregister.restype = ctypes.c_int

def _rss_kb():
    with open("/proc/self/status") as f:
        return next(int(l.split()[1]) for l in f if l.startswith("VmHWM:"))

def sem(label, fn):
    """One semantics-matrix row; returns the tensor, or None on exception."""
    r0 = _rss_kb()
    try:
        t = fn()
    except Exception as e:  # noqa: BLE001
        print(f"SEM|{label}|EXC|{type(e).__name__}: {e}", flush=True)
        return None
    try:
        pinned = t.is_pinned()
    except Exception as e:  # noqa: BLE001
        pinned = f"EXC {type(e).__name__}"
    print(f"SEM|{label}|device={getattr(t, 'device', '?')}|is_pinned={pinned}|dRSS_KB={_rss_kb() - r0}", flush=True)
    return t

def _timed(fn, warmup=5, iters=60):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        torch.musa.synchronize()
        t0 = time.perf_counter_ns()
        fn()
        torch.musa.synchronize()
        ts.append(time.perf_counter_ns() - t0)
    ts.sort()
    return statistics.median(ts) / 1e3  # median, us

def bench(name, host, dev, nb, non_blocking, h2d):
    """host/dev: one CPU + one MUSA tensor. Two patterns; in and out must both
    change. Device tensors created here, outside the timing loop."""
    pa = torch.randint(0, 256, (nb,), dtype=torch.uint8)
    pb = torch.remainder(pa + 97, 251)
    ok = not bool(torch.equal(pa, pb))
    for pat in (pa, pb):
        if h2d:
            host.copy_(pat)
            dev.copy_(host, non_blocking=non_blocking)
        else:
            dev.copy_(pat)
            host.copy_(dev, non_blocking=non_blocking)
        torch.musa.synchronize()
        ok = ok and bool(torch.equal(dev.cpu() if h2d else host, pat))
    if not ok:
        print(f"BW|{name}|CHECK_FAIL", flush=True)
        return
    cp = (lambda: dev.copy_(host, non_blocking=non_blocking)) if h2d else (lambda: host.copy_(dev, non_blocking=non_blocking))
    med = _timed(cp)
    print(f"BW|{name}|PASS|med_us={med:.2f}|gbs={nb / med / 1e3:.1f}", flush=True)

def run_sem():
    n1, box = 1 << 20, {}
    print(f"ENV|torch={torch.__version__}|torch_musa={getattr(torch_musa, '__version__', '?')}", flush=True)
    print(f"ENV|memlock_RLIMIT={resource.getrlimit(resource.RLIMIT_MEMLOCK)}", flush=True)
    print(f"ENV|pin_memory_sig={inspect.signature(torch.Tensor.pin_memory)}", flush=True)
    torch.zeros(1, device="musa")  # one-time context init; keeps dRSS attribution clean
    sem("pageable cpu baseline", lambda: torch.empty(n1, dtype=torch.uint8, device="cpu"))
    sem("empty(1MiB,uint8,pin_memory=True)", lambda: torch.empty(n1, dtype=torch.uint8, pin_memory=True))
    base = torch.empty(n1, dtype=torch.uint8, device="cpu")
    sem("cpu.pin_memory()  # sig default device='musa'", base.pin_memory)
    sem("cpu.pin_memory(device='cpu')", lambda: base.pin_memory(device="cpu"))
    sem("cpu.pin_memory(device='musa:1')", lambda: base.pin_memory(device="musa:1"))
    ex = [hasattr(torch.musa, a) for a in ("pinned_memory", "is_pinned", "pin_memory")]
    print(f"SEM|torch.musa.pinned_memory/is_pinned/pin_memory|exists={ex[0]}/{ex[1]}/{ex[2]}", flush=True)

    def _mk(kind):
        if kind == "ba":
            b = bytearray((np.arange(n1) % 251).astype(np.uint8).tobytes())
            box["rc_ba"] = RT.musaHostRegister(ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(b))), n1, 0)
            box["keep"] = b
            return torch.frombuffer(b, dtype=torch.uint8)
        a = (np.arange(n1) % 251).astype(np.uint8)
        box["rc_np"] = RT.musaHostRegister(ctypes.c_void_p(a.ctypes.data), n1, 0)
        box["keep"] = a
        return torch.from_numpy(a)

    t_np = sem("musaHostRegister(np,1MiB)+from_numpy", lambda: _mk("np"))
    t_ba = sem("musaHostRegister(bytearray,1MiB)+frombuffer", lambda: _mk("ba"))
    print(f"SEM|musaHostRegister_rc|np={box['rc_np']}|bytearray={box['rc_ba']}", flush=True)
    for tag, t in (("np", t_np), ("ba", t_ba)):
        if t is not None:
            d = t.to("musa")
            torch.musa.synchronize()
            print(f"SEM|hostreg_{tag}_movable|to_musa_ok={bool(torch.equal(d.cpu(), t))}", flush=True)
    sem("torch.tensor(np,device='musa')  # pageable",
        lambda: torch.tensor((np.arange(n1) % 251).astype(np.uint8), device="musa"))

def run_bw():
    for nb in (1 << 20, 16 << 20):
        mb = nb >> 20
        h_page = torch.empty(nb, dtype=torch.uint8)
        h_pin_f = torch.empty(nb, dtype=torch.uint8, pin_memory=True)
        h_pin_m = torch.empty(nb, dtype=torch.uint8, device="cpu").pin_memory()
        a = (np.arange(nb) % 251).astype(np.uint8)
        rc = RT.musaHostRegister(ctypes.c_void_p(a.ctypes.data), nb, 0)
        h_reg = torch.from_numpy(a) if rc == 0 else None
        d_src = torch.empty(nb, dtype=torch.uint8, device="musa")
        d_page = torch.empty(nb, dtype=torch.uint8)
        d_pin = torch.empty(nb, dtype=torch.uint8, pin_memory=True)
        print(f"ENV|hostRegister_rc_{mb}MiB|{rc}", flush=True)
        bench(f"h2d_pageable_{mb}MiB", h_page, d_src, nb, False, True)
        bench(f"h2d_pinfactory_{mb}MiB", h_pin_f, d_src, nb, True, True)
        bench(f"h2d_pinmethod_{mb}MiB", h_pin_m, d_src, nb, True, True)
        if h_reg is not None:
            bench(f"h2d_hostreg_{mb}MiB", h_reg, d_src, nb, True, True)
            RT.musaHostUnregister(ctypes.c_void_p(a.ctypes.data))
        bench(f"d2h_pageable_{mb}MiB", d_page, d_src, nb, False, False)
        bench(f"d2h_pinned_{mb}MiB", d_pin, d_src, nb, True, False)
        del h_page, h_pin_f, h_pin_m, h_reg, d_page, d_pin

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("sem", "all"):
        run_sem()
    if part in ("bw", "all"):
        run_bw()