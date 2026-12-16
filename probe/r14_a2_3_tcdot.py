"""R14-A2.3: fp8 tl.dot feasibility on the wv shape (G=8, D=1024, R=4096, batch G).
Each group is an independent fp8 GEMM [T,R]@[D,R]^T -> [T,D]. Probe Triton-MUSA fp8 tl.dot
with M padded to 16/32, K blocks of 128, B tiled as [BLOCK_N, BLOCK_K].
Compare: does it compile/run, and TFLOPs vs scalar mag+sign (2.3 TFLOP/s) and bf16 bmm (374)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import triton
import triton.language as tl

DEV = torch.device("musa", 0)
torch.musa.set_device(0)
G, D, R = 8, 1024, 4096


@triton.jit
def _gemm(a_ptr, b_ptr, c_ptr, T_, D_: tl.constexpr, R_: tl.constexpr,
          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    g = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + g * T_ * R_ + offs_m[:, None] * R_ + offs_k[None, :],
                mask=offs_m[:, None] < T_, other=0.0)
    b = tl.load(b_ptr + g * D_ * R_ + offs_n[:, None] * R_ + offs_k[None, :])
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in range(0, R_ // BLOCK_K):
        kk = kb * BLOCK_K + offs_k
        a = tl.load(a_ptr + g * T_ * R_ + offs_m[:, None] * R_ + kk[None, :],
                    mask=offs_m[:, None] < T_, other=0.0)
        b = tl.load(b_ptr + g * D_ * R_ + offs_n[:, None] * R_ + kk[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(c_ptr + g * T_ * D_ + offs_m[:, None] * D_ + offs_n[None, :],
             acc.to(tl.float8e4nv), mask=offs_m[:, None] < T_)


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


import statistics
def main():
    torch.manual_seed(0)
    wq = (torch.randn(G, D, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
    for T in (1, 4, 16, 64, 128, 512, 1024):
        aq = (torch.randn(G, T, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
        for BLOCK_M, BLOCK_N, BLOCK_K in ((16, 64, 128), (32, 64, 128), (64, 64, 128)):
            out = torch.empty((G, T, D), dtype=torch.float8_e4m3fn, device=DEV)
            grid = (G, triton.cdiv(T, BLOCK_M), D // BLOCK_N)
            try:
                ms = bench(lambda: _gemm[grid](aq, wq, out, T,
                          D_=D, R_=R, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4))
                tf = 2 * G * T * D * R / (ms * 1e-3) / 1e12
                print(f"T={T:>4} BM={BLOCK_M:>2} BN={BLOCK_N:>2} BK={BLOCK_K:>3}: {ms:>8.4f} ms  {tf:>7.2f} TFLOP/s")
            except Exception as e:
                print(f"T={T:>4} BM={BLOCK_M:>2} BN={BLOCK_N:>2} BK={BLOCK_K:>3}: FAIL {type(e).__name__}: {str(e)[:80]}")
                break


if __name__ == "__main__":
    main()
