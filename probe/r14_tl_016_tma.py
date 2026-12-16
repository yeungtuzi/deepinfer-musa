import os, sys, time
import torch, tilelang
import tilelang.language as T
print("TILELANG", tilelang.__version__)
DEV = "musa:0"; torch.musa.set_device(0)
M,N,K = 8192,5120,5120
BM,BN,BK,threads = 128,256,128,256

@tilelang.jit(target="musa", pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False})
def build(M, N, K, BM, BN, BK, threads):
    @T.prim_func
    def main(A: T.Tensor((M, K), "float8_e4m3fn"), B: T.Tensor((N, K), "float8_e4m3fn"),
             C: T.Tensor((M, N), "float32")):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (bx, by):
            As = T.alloc_shared((BM, BK), "float8_e4m3fn")
            Bs = T.alloc_shared((BN, BK), "float8_e4m3fn")
            Cl = T.alloc_fragment((BM, BN), "float32")
            A_mbar = T.alloc_barrier(threads)
            B_mbar = T.alloc_barrier(threads)
            T.clear(Cl)
            for k in T.serial(T.ceildiv(K, BK)):
                T.tma_copy(A[by*BM, k*BK], As, barrier=A_mbar)
                T.tma_copy(B[bx*BN, k*BK], Bs, barrier=B_mbar)
                T.barrier_arrive(A_mbar); T.barrier_arrive(B_mbar)
                T.barrier_wait(A_mbar, k % 2); T.barrier_wait(B_mbar, k % 2)
                T.sqmma_gemm(As, Bs, Cl, transpose_B=True)
                T.wait_sqmma()
            T.copy(Cl, C[by*BM, bx*BN])
    return main

k = build(M,N,K,BM,BN,BK,threads)
src = k.get_kernel_source()
open("notes/tl_src_016_tma.txt","w").write(src)
A = (torch.randn(M,K,device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
B = (torch.randn(N,K,device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
C = torch.zeros(M,N,device=DEV,dtype=torch.float32)
k(A,B,C); torch.musa.synchronize()
ref = A.to(torch.float32) @ B.to(torch.float32).t()
print("cos", torch.nn.functional.cosine_similarity(C.flatten(), ref.flatten(), 0).item())
for _ in range(3): k(A,B,C)
torch.musa.synchronize()
t0=time.perf_counter()
for _ in range(20): k(A,B,C)
torch.musa.synchronize()
ms=(time.perf_counter()-t0)*1e3/20
print(f"{ms:.4f} ms {2*M*N*K/(ms*1e-3)/1e12:.1f} TF")
print("has_tma_load:", "tma_load" in src)
