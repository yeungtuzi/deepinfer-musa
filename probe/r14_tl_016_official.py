import os, sys, time
import torch, tilelang
import tilelang.language as T
print("TILELANG", tilelang.__version__)
DEV = "musa:0"; torch.musa.set_device(0)

@tilelang.jit(
    target="musa",
    pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False},
)
def matmul(A, B, block_M, block_N, block_K, num_stages, threads):
    M, N, K = T.const("M N K")
    A: T.Tensor((M, K), "float8_e4m3fn")
    B: T.Tensor((K, N), "float8_e4m3fn")
    C = T.empty((M, N), "float32")
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
        T.use_swizzle(panel_size=4, order="column")
        A_shared = T.alloc_shared((block_M, block_K), "float8_e4m3fn")
        B_shared = T.alloc_shared((block_K, block_N), "float8_e4m3fn")
        C_local = T.alloc_fragment((block_M, block_N), "float32")
        T.clear(C_local)
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
            T.copy(A[by * block_M, k * block_K], A_shared, prefer_instruction="tma")
            T.copy(B[k * block_K, bx * block_N], B_shared, prefer_instruction="tma")
            T.gemm(A_shared, B_shared, C_local, policy=T.GemmWarpPolicy.Square)
        T.copy(C_local, C[by * block_M, bx * block_N])
    return C

M,N,K = 8192,5120,5120
k = matmul.compile(M=M, N=N, K=K, block_M=256, block_N=256, block_K=128, num_stages=3, threads=512)
src = k.get_kernel_source()
open("notes/tl_src_016_off.txt","w").write(src)
A = (torch.randn(M,K,device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
B = (torch.randn(K,N,device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
C = k(A, B); torch.musa.synchronize()
ref = A.to(torch.float32) @ B.to(torch.float32)
print("cos", torch.nn.functional.cosine_similarity(C.flatten(), ref.flatten(), 0).item())
for _ in range(3): k(A,B)
torch.musa.synchronize()
t0=time.perf_counter()
for _ in range(20): k(A,B)
torch.musa.synchronize()
ms=(time.perf_counter()-t0)*1e3/20
print(f"{ms:.4f} ms {2*M*N*K/(ms*1e-3)/1e12:.1f} TF")
print("tma:", "tma_load" in src, "ws:", "threadIdx.x >= " in src or "256 <=" in src or "384" in src or "__launch_bounds__(384" in src)
