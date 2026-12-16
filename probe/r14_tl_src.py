import os, sys, time
import torch, tilelang
import tilelang.language as T
print("TILELANG", tilelang.__version__)
DEV = "musa:0"; torch.musa.set_device(0)
M,N,K = 8192,5120,5120
bm,bn,bk,st,th = 128,256,128,3,256
@tilelang.jit
def build(M, N, K, bm, bn, bk, stages, threads):
    @T.prim_func
    def main(A: T.Tensor((M, K), "float8_e4m3fn"), B: T.Tensor((K, N), "float8_e4m3fn"),
             C: T.Tensor((M, N), "float32")):
        with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
            As = T.alloc_shared((bm, bk), "float8_e4m3fn")
            Bs = T.alloc_shared((bk, bn), "float8_e4m3fn")
            Cl = T.alloc_fragment((bm, bn), "float32")
            T.clear(Cl)
            for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                T.copy(A[by*bm, k*bk], As)
                T.copy(B[k*bk, bx*bn], Bs)
                T.gemm(As, Bs, Cl)
            T.copy(Cl, C[by*bm, bx*bn])
    return main
k = build(M, N, K, bm, bn, bk, st, th)
src = k.get_kernel_source() if hasattr(k, "get_kernel_source") else k.kernel_source()
open(os.environ.get("OUTFILE", "notes/tl_src.txt"), "w").write(src)
print("chars", len(src))
A = (torch.randn(M, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
B = (torch.randn(K, N, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
C = torch.zeros(M, N, device=DEV, dtype=torch.float32)
k(A, B, C); torch.musa.synchronize()
for _ in range(5): k(A, B, C)
torch.musa.synchronize()
t0 = time.perf_counter()
for _ in range(30): k(A, B, C)
torch.musa.synchronize()
ms = (time.perf_counter()-t0)*1e3/30
print(f"{ms:.4f} ms {2*M*N*K/(ms*1e-3)/1e12:.1f} TF")
