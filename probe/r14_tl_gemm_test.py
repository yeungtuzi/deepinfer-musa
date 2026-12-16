"""Probe: does tilelang T.gemm compile & run a fp8 GEMM (M>8) on MUSA, and how fast?"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import tilelang
import tilelang.language as T
print("tilelang", tilelang.__version__)
DEV = "musa:0"
torch.musa.set_device(0)

M, N, K = 1024, 1024, 4096

@tilelang.jit(target="cuda", pass_configs={
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
})
def gemm_fp8(M_: int, N_: int, K_: int, BM: int = 64, BN: int = 64, BK: int = 64):
    a = T.dynamic("a")
    @T.prim_func
    def main(A: T.Tensor((M_, K_), "float8_e4m3fn"), B: T.Tensor((N_, K_), "float8_e4m3fn"), C: T.Tensor((M_, N_), "float32")):
        with T.Kernel(T.ceildiv(N_, BN), T.ceildiv(M_, BM), threads=128) as (bx, by):
            A_shared = T.alloc_shared((BM, BK), "float8_e4m3fn")
            B_shared = T.alloc_shared((BN, BK), "float8_e4m3fn")
            C_local = T.alloc_fragment((BM, BN), "float32")
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K_, BK), num_stages=2):
                T.copy(A[by*BM, k*BK], A_shared)
                T.copy(B[bx*BN, k*BK], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.copy(C_local, C[by*BM, bx*BN])
    return main

try:
    k = gemm_fp8(M, N, K)
    print("compiled ok")
    A = torch.randn(M, K, device=DEV).to(torch.float8_e4m3fn)
    B = torch.randn(N, K, device=DEV).to(torch.float8_e4m3fn)
    C = torch.zeros(M, N, device=DEV, dtype=torch.float32)
    k(A, B, C)
    torch.musa.synchronize()
    ref = (A.to(torch.float32) @ B.to(torch.float32).t())
    cos = torch.nn.functional.cosine_similarity(C.flatten(), ref.flatten(), 0).item()
    print("cos", cos)
    for _ in range(3): k(A, B, C)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(20): k(A, B, C)
    torch.musa.synchronize()
    ms = (time.perf_counter()-t0)*1e3/20
    print(f"{ms:.4f} ms  {2*M*N*K/(ms*1e-3)/1e12:.1f} TFLOP/s")
except Exception as e:
    import traceback; traceback.print_exc()
    print("FAIL:", type(e).__name__, str(e)[:300])
