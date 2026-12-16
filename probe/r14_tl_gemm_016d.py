import os, sys, time
import torch, tilelang
import tilelang.language as T
DEV = "musa:0"; torch.musa.set_device(0)

def bench(M, N, K, bm, bn, bk, stages, threads, ws, panel=4, order="column"):
    @tilelang.jit(target="musa", pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: not ws})
    def build(M, N, K, bm, bn, bk, stages, threads):
        @T.prim_func
        def main(A: T.Tensor((M, K), "float8_e4m3fn"), B: T.Tensor((N, K), "float8_e4m3fn"),
                 C: T.Tensor((M, N), "float32")):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                T.use_swizzle(panel_size=panel, order=order)
                As = T.alloc_shared((bm, bk), "float8_e4m3fn")
                Bs = T.alloc_shared((bn, bk), "float8_e4m3fn")
                Cl = T.alloc_fragment((bm, bn), "float32")
                T.clear(Cl)
                for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    T.copy(A[by*bm, k*bk], As)
                    T.copy(B[bx*bn, k*bk], Bs)
                    T.gemm(As, Bs, Cl, transpose_B=True, policy=T.GemmWarpPolicy.Square)
                T.copy(Cl, C[by*bm, bx*bn])
        return main
    try:
        k = build(M, N, K, bm, bn, bk, stages, threads)
    except Exception as e:
        return f"FAIL build {type(e).__name__}: {str(e)[:70]}"
    A = (torch.randn(M, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    B = (torch.randn(N, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    C = torch.zeros(M, N, device=DEV, dtype=torch.float32)
    k(A, B, C); torch.musa.synchronize()
    for _ in range(2): k(A, B, C)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(10): k(A, B, C)
    torch.musa.synchronize()
    ms = (time.perf_counter()-t0)*1e3/10
    return f"{ms:.4f} ms {2*M*N*K/(ms*1e-3)/1e12:.1f} TF"

M,N,K = 8192,5120,5120
for (bm,bn,bk,st,th) in (
    (256,256,128,2,512),(256,256,128,3,512),(256,256,128,4,512),
    (256,256,64,3,512),(256,256,64,4,512),
    (256,128,128,3,512),(128,256,128,3,512),
    (256,256,128,3,256),
):
    print(f"{bm}x{bn}x{bk} st={st} th={th}:", bench(M,N,K,bm,bn,bk,st,th,True))
