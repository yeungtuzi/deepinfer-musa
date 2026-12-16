import os, sys, time
import torch, tilelang
import tilelang.language as T
import tilelang.profiler
DEV = "musa:0"; torch.musa.set_device(0)

# Official 0.1.16 benchmark style: target=musa, cython backend, warp-specialized enabled,
# swizzle, 256x256x64, stages=3, threads=512, K-major B with transpose.
def bench(M, N, K, bm, bn, bk, stages, threads, ws, swizzle, nt):
    kw = dict(target="musa", execution_backend="tvm_ffi",
              pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: not ws})
    @tilelang.jit(**kw)
    def build(M, N, K, bm, bn, bk, stages, threads):
        @T.prim_func
        def main(A: T.Tensor((M, K), "float8_e4m3fn"),
                 B: T.Tensor((N, K) if nt else (K, N), "float8_e4m3fn"),
                 C: T.Tensor((M, N), "float32")):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                if swizzle:
                    T.use_swizzle(panel_size=4, order="column")
                As = T.alloc_shared((bm, bk), "float8_e4m3fn")
                Bs = T.alloc_shared((bn, bk) if nt else (bk, bn), "float8_e4m3fn")
                Cl = T.alloc_fragment((bm, bn), "float32")
                T.clear(Cl)
                for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    T.copy(A[by*bm, k*bk], As)
                    if nt:
                        T.copy(B[bx*bn, k*bk], Bs)
                        T.gemm(As, Bs, Cl, transpose_B=True, policy=T.GemmWarpPolicy.Square)
                    else:
                        T.copy(B[k*bk, bx*bn], Bs)
                        T.gemm(As, Bs, Cl, policy=T.GemmWarpPolicy.Square)
                T.copy(Cl, C[by*bm, bx*bn])
        return main
    k = build(M, N, K, bm, bn, bk, stages, threads)
    A = (torch.randn(M, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    B = (torch.randn(N, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn) if nt else \
        (torch.randn(K, N, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    C = torch.zeros(M, N, device=DEV, dtype=torch.float32)
    k(A, B, C); torch.musa.synchronize()
    ref = A.to(torch.float32) @ (B.to(torch.float32).t() if nt else B.to(torch.float32))
    cos = torch.nn.functional.cosine_similarity(C.flatten(), ref.flatten(), 0).item()
    for _ in range(2): k(A, B, C)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(10): k(A, B, C)
    torch.musa.synchronize()
    ms = (time.perf_counter()-t0)*1e3/10
    return ms, 2*M*N*K/(ms*1e-3)/1e12, cos

M,N,K = 8192,5120,5120
for (bm,bn,bk,st,th,ws,sw,nt) in (
    (256,256,64,3,512,True,True,False),
    (256,256,128,3,512,True,True,False),
    (128,256,128,3,256,True,True,True),
    (128,256,128,3,512,True,True,True),
    (128,256,128,3,256,True,False,True),
):
    try:
        ms,tf,cos = bench(M,N,K,bm,bn,bk,st,th,ws,sw,nt)
        print(f"{bm}x{bn}x{bk} st={st} th={th} ws={ws} sw={sw} nt={nt}: {ms:.4f} ms {tf:.1f} TF cos={cos:.5f}")
    except Exception as e:
        print(f"{bm}x{bn}x{bk} st={st} th={th} ws={ws} sw={sw} nt={nt}: FAIL {type(e).__name__}: {str(e)[:90]}")
