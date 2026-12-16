"""Vendor tilelang 0.1.8+musa.3 fp8 GEMM probe on wv/linear shapes (M>8 path).
Run with PYTHONPATH=probe/tilelang_musa_pkg LD_LIBRARY_PATH=.../z3lib."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import tilelang
import tilelang.language as T
print("tilelang", tilelang.__version__)
DEV = "musa:0"
torch.musa.set_device(0)


def bench_tl_fp8(M, N, K, BM=128, BN=256, BK=128, threads=256, stages=3, reps=10):
    dt = "float8_e4m3fn"
    @tilelang.jit
    def matmul(M, N, K, bm, bn, bk, dt, threads=256, stages=3):
        @T.prim_func
        def main(A: T.Tensor((M, K), dt), B: T.Tensor((K, N), dt), C: T.Tensor((M, N), "float32")):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                As = T.alloc_shared((bm, bk), dt)
                Bs = T.alloc_shared((bk, bn), dt)
                Cl = T.alloc_fragment((bm, bn), "float")
                T.clear(Cl)
                for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    T.copy(A[by * bm, k * bk], As)
                    T.copy(B[k * bk, bx * bn], Bs)
                    T.gemm(As, Bs, Cl)
                T.copy(Cl, C[by * bm, bx * bn])
        return main
    k = matmul(M, N, K, BM, BN, BK, dt, threads=threads, stages=stages)
    A = (torch.randn(M, K, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
    B = (torch.randn(K, N, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
    C = torch.zeros(M, N, device=DEV, dtype=torch.float32)
    k(A, B, C); torch.musa.synchronize()
    ref = A.to(torch.float32) @ B.to(torch.float32)
    cos = torch.nn.functional.cosine_similarity(C.flatten(), ref.flatten(), 0).item()
    for _ in range(2): k(A, B, C)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps): k(A, B, C)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) * 1e3 / reps
    return ms, 2 * M * N * K / (ms * 1e-3) / 1e12, cos


for (M, N, K) in ((1024, 1024, 4096), (4096, 1024, 4096), (1024, 2048, 4096), (8192, 5120, 5120)):
    for (BM, BN, BK) in ((128, 256, 128), (128, 128, 128), (64, 128, 128)):
        try:
            ms, tf, cos = bench_tl_fp8(M, N, K, BM, BN, BK)
            print(f"M={M} N={N} K={K} tile={BM}x{BN}x{BK}: {ms:.4f} ms {tf:.1f} TF cos={cos:.5f}")
        except Exception as e:
            print(f"M={M} N={N} K={K} tile={BM}x{BN}x{BK}: FAIL {type(e).__name__}: {str(e)[:100]}")
