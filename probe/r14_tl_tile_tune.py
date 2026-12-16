"""Small-M tile tuning for tilelang fp8 GEMM (TME+WS). Sweep bm/bn/bk/threads/stages at M=256,1024."""
import os, sys, time, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, tilelang
import tilelang.language as T
DEV = "musa:0"; torch.musa.set_device(0)

@tilelang.jit(target="musa", out_idx=[-1],
              pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False})
def matmul(M, N, K, bm, bn, bk, stages, threads):
    @T.prim_func
    def main(A: T.Tensor((M, K), "float8_e4m3fn"), B: T.Tensor((N, K), "float8_e4m3fn"),
             C: T.Tensor((M, N), "bfloat16")):
        with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
            T.use_swizzle(panel_size=4, order="column")
            As = T.alloc_shared((bm, bk), "float8_e4m3fn")
            Bs = T.alloc_shared((bn, bk), "float8_e4m3fn")
            Cl = T.alloc_fragment((bm, bn), "float32")
            T.clear(Cl)
            for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                T.copy(A[by * bm, k * bk], As, prefer_instruction="tma")
                T.copy(B[bx * bn, k * bk], Bs, prefer_instruction="tma")
                T.gemm(As, Bs, Cl, transpose_B=True, policy=T.GemmWarpPolicy.Square)
            T.copy(Cl, C[by * bm, bx * bn])
    return main

def bench(fn, reps=20, iters=10):
    for _ in range(3): fn()
    torch.musa.synchronize()
    ts=[]
    for _ in range(iters):
        t0=time.perf_counter()
        for _ in range(reps): fn()
        torch.musa.synchronize()
        ts.append((time.perf_counter()-t0)*1e3/reps)
    return statistics.median(ts)

M, N, K = 1024, 5120, 5120
torch.manual_seed(0)
A = (torch.randn(M, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
B = (torch.randn(N, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
ref = A.float() @ B.float().t()
best = None
cfgs = [(256,256,128,3,512),(128,256,128,3,256),(128,128,128,3,256),(64,256,128,3,256),
        (64,128,128,3,256),(128,256,128,2,256),(256,128,128,3,256),(128,256,64,3,256),
        (64,128,128,3,128),(32,128,128,3,128),(128,256,128,3,512)]
for (bm,bn,bk,st,th) in cfgs:
    try:
        k = matmul(M=M, N=N, K=K, bm=bm, bn=bn, bk=bk, stages=st, threads=th)
        out = k(A, B); torch.musa.synchronize()
        cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), 0).item()
        ms = bench(lambda: k(A, B))
        tf = 2*M*N*K/(ms*1e-3)/1e12
        print(f"bm={bm:3d} bn={bn:3d} bk={bk:3d} st={st} th={th:3d}: {ms:.4f} ms {tf:6.1f} TF cos={cos:.5f}")
        if best is None or ms < best[0]: best = (ms, bm, bn, bk, st, th)
    except Exception as e:
        print(f"bm={bm} bn={bn} bk={bk} st={st} th={th}: FAIL {type(e).__name__}: {str(e)[:70]}")
print("BEST", best)
