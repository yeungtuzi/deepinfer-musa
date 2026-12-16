"""R14-A2.2c pre-wire: fused wv kernel whole-path timing vs T (decode BS -> prefill).
If flat/mild, use for all T; if ~linear in T, gate small-T only."""
import os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from deepinfer.musa_ops.kernels import wv_fused_einsum_musa as wfe

DEV = torch.device("musa", 0)
torch.musa.set_device(0)
G, D, R = 8, 1024, 4096
SFD, SFR, CSFJ = D // 32, R // 32, R // 32 // 4


def bench(fn, reps=10, iters=20):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.musa.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3 / reps)
    return statistics.median(ts)


def main():
    torch.manual_seed(0)
    wq = (torch.randn(G, D, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
    wsf = torch.exp2((torch.randint(111, 128, (G, SFD, SFR), dtype=torch.int32, device=DEV) - 127).to(torch.float32))
    print(f"{'T':>6} | {'fused whole ms':>14} | {'GEMV acc ms':>12}")
    for T in (1, 4, 16, 64, 128, 512, 1024):
        aq = (torch.randn(T, G, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
        acode = torch.randint(111, 128, (T, G, R // 32), dtype=torch.int64, device=DEV)
        b = acode.reshape(T, G, CSFJ, 4)
        csf = (b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)).to(torch.int32)
        out_q = torch.empty((T, G, D), dtype=torch.float8_e4m3fn, device=DEV)
        out_sf = torch.empty((T, D * G // 32 // 4), dtype=torch.int32, device=DEV)
        ms_whole = bench(lambda: wfe.wv_fp8_einsum_fused(aq, csf, wq, wsf, out_q, out_sf))
        ms_gemv = bench(lambda: wfe.wv_gemm_acc(aq, csf, wq, wsf))
        print(f"{T:>6} | {ms_whole:>14.4f} | {ms_gemv:>12.4f}")


if __name__ == "__main__":
    main()
