# SPDX-License-Identifier: Apache-2.0
"""T13L benchmark: Triton-MUSA ``fp8_fp4_mqa_logits`` vs 703 TFLOPS peak & CPU 5492 ms."""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from deepinfer.musa_ops.kernels.mqa_logits_musa import fp8_fp4_mqa_logits  # noqa: E402

FP8_PEAK_TFLOPS = 703.0
CPU_FALLBACK_MS = 5492.0


def _bench_case(T: int, H: int, D: int, K: int, n_iter: int = 15) -> dict:
    dev = torch.device("musa", 0)
    rnd = np.random.RandomState(42)
    q_pay = torch.from_numpy(rnd.randint(0, 127, (T, H, D), dtype=np.uint8)).to(dev)
    k_pay = torch.from_numpy(rnd.randint(0, 127, (K, D), dtype=np.uint8)).to(dev)
    q_sf = torch.full((T, H, D // 32), 127, dtype=torch.uint8, device=dev)
    k_sf = torch.full((K, D // 32), 127, dtype=torch.uint8, device=dev)
    w = torch.randn(T, H, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16).to(dev)
    ks = torch.zeros(T, dtype=torch.int32, device=dev)
    ke = torch.full((T,), K, dtype=torch.int32, device=dev)
    for _ in range(3):
        out = fp8_fp4_mqa_logits((q_pay, q_sf), (k_pay, k_sf), w, ks, ke)
    torch.musa.synchronize()
    assert bool(torch.isfinite(out).all()), "non-finite output in bench"
    ts = []
    for _ in range(n_iter):
        torch.musa.synchronize()
        t0 = time.perf_counter()
        out = fp8_fp4_mqa_logits((q_pay, q_sf), (k_pay, k_sf), w, ks, ke)
        torch.musa.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)
    med_us = sorted(ts)[len(ts) // 2]
    tflops = (2.0 * T * H * K * D) / med_us / 1e6
    return {"T": T, "H": H, "D": D, "klen": K, "med_us": med_us, "tflops": tflops,
            "pct_peak": 100.0 * tflops / FP8_PEAK_TFLOPS,
            "speedup_vs_cpu": (CPU_FALLBACK_MS * 1e3 / med_us) if T == 4096 else float("nan")}


def main() -> None:
    torch.musa.set_device(0)
    print(f"Device: {torch.musa.get_device_name(0)} | Peak ref: {FP8_PEAK_TFLOPS} TFLOPS (fp8) | CPU ref: {CPU_FALLBACK_MS} ms (T=4096)")
    print(f"{'Shape (T,H,D,klen)':<22} {'Median(us)':>12} {'Median(ms)':>11} {'TFLOPS':>9} {'Peak%':>8} {'vs CPU':>10}")
    for T, H, D, K in [(4096, 8, 128, 4096), (16384, 8, 128, 16384)]:
        r = _bench_case(T, H, D, K, n_iter=15)
        sp = f"{r['speedup_vs_cpu']:.1f}x" if np.isfinite(r["speedup_vs_cpu"]) else "-"
        print(f"{f'({T},{H},{D},{K})':<22} {r['med_us']:12.1f} {r['med_us']/1e3:11.3f} {r['tflops']:9.2f} {r['pct_peak']:7.2f}% {sp:>10}")


if __name__ == "__main__":
    main()
