import os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from deepinfer.musa_ops.kernels import wv_fused_einsum_musa as wfe
DEV = torch.device("musa", 0); torch.musa.set_device(0)
G, D, R = 8, 1024, 4096

def bench(fn, reps=10, iters=25):
    for _ in range(3): fn()
    torch.musa.synchronize()
    ts=[]
    for _ in range(iters):
        t0=time.perf_counter()
        for _ in range(reps): fn()
        torch.musa.synchronize()
        ts.append((time.perf_counter()-t0)*1e3/reps)
    return statistics.median(ts)

torch.manual_seed(0)
wq=(torch.randn(G,D,R,device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
wsf=torch.exp2((torch.randint(112,128,(G,D//32,R//32),dtype=torch.int32,device=DEV)-127).to(torch.float32))
wf=wfe.fold_wv_weight(wq,wsf)
for T in (1,4,16,64):
    aq=(torch.randn(T,G,R,device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    acode=torch.randint(112,128,(T,G,R//32),dtype=torch.int64,device=DEV)
    b=acode.reshape(T,G,32,4)
    csf=(b[...,0]|(b[...,1]<<8)|(b[...,2]<<16)|(b[...,3]<<24)).to(torch.int32)
    oq=torch.empty((T,G,D),dtype=torch.float8_e4m3fn,device=DEV)
    osf=torch.empty((T,D*G//32//4),dtype=torch.int32,device=DEV)
    ms_w = bench(lambda: wfe.wv_fp8_einsum_tc_folded(aq,csf,wf,oq,osf))
    ms_g = bench(lambda: wfe.wv_gemm_acc(aq,csf,wq,wsf))
    ms_f = bench(lambda: wfe.fold_context_a(aq,csf))
    print(f"T={T:>3}: wrapper(whole)={ms_w:.4f}  gemm_acc={ms_g:.4f}  fold_a={ms_f:.4f}  cast~={ms_w-ms_g-ms_f:.4f}")
