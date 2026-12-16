"""R14-A1: wv fp8_einsum shim V2 component breakdown (microbench, no Event timing).

Measures each step of the V2 path for the real wv shapes:
  a = [T=1, 8, 4096] fp8 + sf (context), b = [8, 1024, 4096] fp8 + sf (wv_weight, 33.5 MiB fp8)
  1) dequant_fp8_transpose01_bf16_musa(a) -> ab_t [8, T, 4096] bf16
  2) _dequant(b, gn=1, gk=32, bf16) -> [8, 1024, 4096] bf16  (67 MiB)   <-- cache candidate
  3) torch.bmm(ab_t, rhs) -> [8, T, 1024]
  4) transpose01_cast_fp8_ue8m0_musa -> (out_q [T,8,1024], out_sf)
Also: whole shim fp8_einsum call; and bmm+cast with a *pre-dequantized* b (cached path).

Run (container): source scripts/env_musa.sh && MUSA_VISIBLE_DEVICES=0 .venv/bin/python probe/r14_a1_wv_breakdown.py
"""
from __future__ import annotations
import os, statistics, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch


def bench(fn, warmup=5, iters=25):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(ts), 4), round(min(ts), 4)


def main():
    dev = torch.device("musa", 0)
    T, gh, r, d = 1, 8, 4096, 1024
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mg
    from deepinfer.musa_ops.shims import deep_gemm_shim as dgs

    aq = torch.randn(T, gh, r, dtype=torch.float32, device=dev).clamp(-3, 3).to(torch.float8_e4m3fn)
    asf = torch.randint(111, 128, (T, gh, r // 128), dtype=torch.int32, device=dev)
    bq = torch.randn(gh, d, r, dtype=torch.float32, device=dev).clamp(-3, 3).to(torch.float8_e4m3fn)
    bsf = torch.randint(111, 128, (gh, d // 32, r // 32), dtype=torch.uint8, device=dev)
    oq = torch.empty(T, gh, d, dtype=torch.float8_e4m3fn, device=dev)
    osf = torch.empty_strided((T, (gh * d) // 128), (1, dgs.get_tma_aligned_size(T, 4)), dtype=torch.int32, device=dev)

    ab_t = torch.empty(gh, T, r, dtype=torch.bfloat16, device=dev)
    r_dqt = bench(lambda: mg.dequant_fp8_transpose01_bf16_musa(aq, asf, ab_t))
    print("[1] dequant_fp8_transpose01_bf16(a)  ms:", r_dqt)

    r_dqb = bench(lambda: dgs._dequant((bq, bsf), 1, 32, torch.bfloat16))
    print("[2] _dequant(b, bf16)                 ms:", r_dqb)

    bb = dgs._dequant((bq, bsf), 1, 32, torch.bfloat16)
    rhs = bb.transpose(1, 2)
    res_t = torch.empty(gh, T, d, dtype=torch.bfloat16, device=dev)
    r_bmm = bench(lambda: torch.bmm(ab_t, rhs, out=res_t))
    print("[3] torch.bmm(ab_t, b^T)              ms:", r_bmm)

    r_cast = bench(lambda: mg.transpose01_cast_fp8_ue8m0_musa(res_t, oq, osf, amax_min=1e-12))
    print("[4] transpose01_cast_fp8_ue8m0        ms:", r_cast)

    def whole():
        return dgs.fp8_einsum("bhr,hdr->bhd", (aq, asf), (bq, bsf), (oq, osf), recipe=(1, 1, 32))
    r_whole = bench(whole)
    print("[5] whole shim fp8_einsum             ms:", r_whole)

    def cached_path():
        bb2 = bb  # already bf16
        rhs2 = bb2.transpose(1, 2)
        res2 = torch.empty(gh, T, d, dtype=torch.bfloat16, device=dev)
        torch.bmm(ab_t, rhs2, out=res2)
        mg.transpose01_cast_fp8_ue8m0_musa(res2, oq, osf, amax_min=1e-12)
    r_cached = bench(cached_path)
    print("[6] bmm+cast with cached bf16 b       ms:", r_cached)

    print("SUMMARY", {
        "dqt_a": r_dqt, "dqt_b": r_dqb, "bmm": r_bmm, "cast": r_cast,
        "whole": r_whole, "cached_path": r_cached,
    })


if __name__ == "__main__":
    main()
