import os, sys, time
import torch, tilelang
import tilelang.language as T
DEV = "musa:0"; torch.musa.set_device(0)

def bench(M, N, K, bm=128, bn=256, bk=128, stages=3, threads=256, gemm="auto"):
    @tilelang.jit
    def build(M, N, K, bm, bn, bk, stages, threads, gemm):
        @T.prim_func
        def main(A: T.Tensor((M, K), "float8_e4m3fn"), B: T.Tensor((N, K), "float8_e4m3fn"),
                 C: T.Tensor((M, N), "bfloat16")):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                As = T.alloc_shared((bm, bk), "float8_e4m3fn")
                Bs = T.alloc_shared((bn, bk), "float8_e4m3fn")
                Cl = T.alloc_fragment((bm, bn), "float32")
                T.clear(Cl)
                for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    T.copy(A[by*bm, k*bk], As)
                    T.copy(B[bx*bn, k*bk], Bs)
                    if gemm == "sqmma":
                        T.sqmma_gemm(As, Bs, Cl, transpose_B=True)
                    else:
                        T.gemm(As, Bs, Cl, transpose_B=True)
                T.copy(Cl, C[by*bm, bx*bn])
        return main
    try:
        k = build(M, N, K, bm, bn, bk, stages, threads, gemm)
    except Exception as e:
        return f"FAIL build {type(e).__name__}: {str(e)[:80]}"
    A = (torch.randn(M, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    B = (torch.randn(N, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    C = torch.zeros(M, N, device=DEV, dtype=torch.bfloat16)
    k(A, B, C); torch.musa.synchronize()
    for _ in range(2): k(A, B, C)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(10): k(A, B, C)
    torch.musa.synchronize()
    ms = (time.perf_counter()-t0)*1e3/10
    return f"{ms:.4f} ms {2*M*N*K/(ms*1e-3)/1e12:.1f} TF"

M,N,K = 8192,5120,5120
for gemm in ("auto","sqmma"):
    for stages in (2,3,4):
        for threads in (128,256,512):
            print(f"gemm={gemm} stages={stages} threads={threads}:", bench(M,N,K, stages=stages, threads=threads, gemm=gemm))
