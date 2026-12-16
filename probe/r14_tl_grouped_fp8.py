"""Tilelang grouped FP8 GEMM (per-expert rows via psum, folded blk-128 activation scale in A).

Compares against the Triton SWAR grouped kernel shape (M=1024, E=48, N=5120, K=5120).
"""
import os, sys, time, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, tilelang
import tilelang.language as T
DEV = "musa:0"; torch.musa.set_device(0)

@tilelang.jit(target="musa", pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False})
def grouped(M, N, K, E, BM, BN, BK, stages, threads):
    @T.prim_func
    def main(A: T.Tensor((M, K), "float8_e4m3fn"), W: T.Tensor((E, N, K), "float8_e4m3fn"),
             PS: T.Tensor((E,), "int32"), C: T.Tensor((M, N), "bfloat16")):
        with T.Kernel(T.ceildiv(N, BN), E, threads=threads) as (bx, by):
            T.use_swizzle(panel_size=4, order="column")
            start = T.if_then_else(by == 0, 0, PS[by - 1])
            end = PS[by]
            A_shared = T.alloc_shared((BM, BK), "float8_e4m3fn")
            W_shared = T.alloc_shared((BN, BK), "float8_e4m3fn")
            C_local = T.alloc_fragment((BM, BN), "float32")
            n_m = T.ceildiv(end - start, BM)
            for mi in T.serial(n_m):
                m = start + mi * BM
                T.clear(C_local)
                for k in T.Pipelined(K // BK, num_stages=stages):
                    T.copy(A[m, k * BK], A_shared, prefer_instruction="tma")
                    T.copy(W[by, bx * BN, k * BK], W_shared, prefer_instruction="tma")
                    T.gemm(A_shared, W_shared, C_local, transpose_B=True, policy=T.GemmWarpPolicy.Square)
                T.copy(C_local, C[m, bx * BN])
    return main

def bench(fn, reps=10, iters=5):
    for _ in range(2): fn()
    torch.musa.synchronize(); ts=[]
    for _ in range(iters):
        t0=time.perf_counter()
        for _ in range(reps): fn()
        torch.musa.synchronize(); ts.append((time.perf_counter()-t0)*1e3/reps)
    return statistics.median(ts)

if __name__ == "__main__":
    M, N, K, E = 1024, 5120, 5120, 48
    torch.manual_seed(0)
    A = (torch.randn(M, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    W = (torch.randn(E, N, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    # even split psum
    rows = torch.full((E,), M // E, dtype=torch.int32, device=DEV)
    ps = torch.cumsum(rows, 0).to(torch.int32)
    C = torch.zeros((M, N), dtype=torch.bfloat16, device=DEV)
    ref = torch.empty((M, N), dtype=torch.float32, device=DEV)
    st = 0
    for e in range(E):
        en = int(ps[e].item())
        ref[st:en] = A[st:en].float() @ W[e].float().t()
        st = en
    for (BM, BN, BK, stg, th) in ((32,128,128,3,128),(32,64,128,3,128),(64,128,128,3,256),(16,128,128,3,128),(32,256,128,3,256)):
        try:
            kern = grouped(M=M, N=N, K=K, E=E, BM=BM, BN=BN, BK=BK, stages=stg, threads=th)
            kern(A, W, ps, C); torch.musa.synchronize()
            cos = torch.nn.functional.cosine_similarity(C.float().flatten(), ref.flatten(), 0).item()
            ms = bench(lambda: kern(A, W, ps, C))
            print(f"BM={BM} BN={BN} BK={BK} st={stg} th={th}: {ms:.4f} ms cos={cos:.5f}")
        except Exception as e:
            print(f"BM={BM} BN={BN} BK={BK} th={th}: FAIL {type(e).__name__}: {str(e)[:120]}")
