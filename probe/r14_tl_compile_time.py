import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, tilelang
import tilelang.language as T
M_ = os.environ.get("TL_M","1024"); N_ = os.environ.get("TL_N","5120"); K_ = os.environ.get("TL_K","5120")
@tilelang.jit(target="musa", out_idx=[-1], pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False})
def matmul(M, N, K, bm, bn, bk, stages, threads):
    @T.prim_func
    def main(A: T.Tensor((M, K), "float8_e4m3fn"), B: T.Tensor((N, K), "float8_e4m3fn"), C: T.Tensor((M, N), "bfloat16")):
        with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
            T.use_swizzle(panel_size=4, order="column")
            As = T.alloc_shared((bm, bk), "float8_e4m3fn"); Bs = T.alloc_shared((bn, bk), "float8_e4m3fn")
            Cl = T.alloc_fragment((bm, bn), "float32"); T.clear(Cl)
            for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                T.copy(A[by * bm, k * bk], As, prefer_instruction="tma"); T.copy(B[bx * bn, k * bk], Bs, prefer_instruction="tma")
                T.gemm(As, Bs, Cl, transpose_B=True, policy=T.GemmWarpPolicy.Square)
            T.copy(Cl, C[by * bm, bx * bn])
    return main
M, N, K = int(M_), int(N_), int(K_)
t0 = time.perf_counter()
k = matmul(M=M, N=N, K=K, bm=256, bn=128, bk=128, stages=3, threads=256)
print(f"compile {M}x{N}x{K}: {(time.perf_counter()-t0)*1e3:.0f} ms")
