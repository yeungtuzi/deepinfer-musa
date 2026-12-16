import os, sys, time, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from deepinfer.musa_ops.kernels import fp8_gemm_tilelang_musa as tlge
DEV = torch.device("musa", 0); torch.musa.set_device(0)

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

for (M,N,K) in ((1024, 5120, 5120), (512, 5120, 5120), (1024, 1024, 4096), (256, 1024, 2304), (4096, 5120, 5120), (1024, 2304, 5120), (2048, 5120, 5120)):
    torch.manual_seed(0)
    aq = (torch.randn(M, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    bq = (torch.randn(N, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    ac = torch.randint(112, 128, (M, K//32), dtype=torch.int64, device=DEV)
    bc = torch.randint(112, 128, (N, K//32), dtype=torch.int64, device=DEV)
    pk = lambda c: (lambda r: (r[...,0]|(r[...,1]<<8)|(r[...,2]<<16)|(r[...,3]<<24)).to(torch.int32))(c.reshape(c.shape[0],-1,4))
    asf, bsf = pk(ac), pk(bc)
    d = torch.zeros((M, N), dtype=torch.bfloat16, device=DEV)
    ms_tl = bench(lambda: tlge.fp8_gemm_nt_tilelang((aq,asf),(bq,bsf),d))
    # bf16 path: dequant + matmul (what shim did before)
    ab = (aq.float()*torch.exp2((ac-127).float()).repeat_interleave(32,1)).bfloat16()
    bb = (bq.float()*torch.exp2((bc-127).float()).repeat_interleave(32,1)).bfloat16()
    ms_bf = bench(lambda: torch.matmul(ab, bb.t(), out=d))
    print(f"M={M} N={N} K={K}: tilelang(fold+gemm) {ms_tl:.4f} ms vs bf16 matmul {ms_bf:.4f} ms  ratio={ms_bf/ms_tl:.2f}x")
