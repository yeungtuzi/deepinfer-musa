import os, sys, time
import torch, tilelang
import tilelang.language as T
print("tilelang", tilelang.__version__)
DEV = "musa:0"; torch.musa.set_device(0)


def bench(M, N, K, bm=128, bn=256, bk=128, stages=3, threads=256, nt=True, passcfg=True):
    @tilelang.jit(**({"pass_configs": {
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }} if passcfg else {}))
    def build(M, N, K, bm, bn, bk, stages, threads):
        @T.prim_func
        def main(A: T.Tensor((M, K), "float8_e4m3fn"), B: T.Tensor((N, K) if nt else (K, N), "float8_e4m3fn"),
                 C: T.Tensor((M, N), "bfloat16")):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                As = T.alloc_shared((bm, bk), "float8_e4m3fn")
                Bs = T.alloc_shared((bn, bk) if nt else (bk, bn), "float8_e4m3fn")
                Cl = T.alloc_fragment((bm, bn), "float32")
                T.clear(Cl)
                for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    T.copy(A[by*bm, k*bk], As)
                    if nt:
                        T.copy(B[bx*bn, k*bk], Bs); T.gemm(As, Bs, Cl, transpose_B=True)
                    else:
                        T.copy(B[k*bk, bx*bn], Bs); T.gemm(As, Bs, Cl)
                T.copy(Cl, C[by*bm, bx*bn])
        return main
    k = build(M, N, K, bm, bn, bk, stages, threads)
    A = (torch.randn(M, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    B = (torch.randn(N, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn) if nt else \
        (torch.randn(K, N, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    C = torch.zeros(M, N, device=DEV, dtype=torch.bfloat16)
    k(A, B, C); torch.musa.synchronize()
    ref = A.to(torch.float32) @ (B.to(torch.float32).t() if nt else B.to(torch.float32))
    cos = torch.nn.functional.cosine_similarity(C.float().flatten(), ref.flatten(), 0).item()
    for _ in range(2): k(A, B, C)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(10): k(A, B, C)
    torch.musa.synchronize()
    ms = (time.perf_counter()-t0)*1e3/10
    return ms, 2*M*N*K/(ms*1e-3)/1e12, cos

for (M,N,K) in ((1024,1024,4096),(1024,2048,4096),(8192,5120,5120)):
    for nt in (True, False):
        for pc in (True, False):
            try:
                ms, tf, cos = bench(M,N,K, nt=nt, passcfg=pc)
                print(f"M={M} N={N} K={K} nt={nt} pass={pc}: {ms:.4f} ms {tf:.1f} TF cos={cos:.5f}")
            except Exception as e:
                print(f"M={M} N={N} K={K} nt={nt} pass={pc}: FAIL {type(e).__name__}: {str(e)[:90]}")
