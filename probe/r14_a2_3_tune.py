import os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, triton
import triton.language as tl
DEV = torch.device("musa", 0); torch.musa.set_device(0)
G, D, R = 8, 1024, 4096

@triton.jit
def _gemm(af_ptr, wf_ptr, c_ptr, T_: tl.constexpr, G_: tl.constexpr, D_: tl.constexpr, R_: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    g = tl.program_id(0); pm = tl.program_id(1); pn = tl.program_id(2)
    om = pm*BM + tl.arange(0, BM); on = pn*BN + tl.arange(0, BN); ok = tl.arange(0, BK)
    mm = om < T_
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, R_ // BK):
        kk = kb*BK + ok
        a = tl.load(af_ptr + om[:,None]*G_*R_ + g*R_ + kk[None,:], mask=mm[:,None], other=0.0)
        b = tl.load(wf_ptr + g*D_*R_ + on[:,None]*R_ + kk[None,:])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(c_ptr + g*T_*D_ + om[:,None]*D_ + on[None,:], acc, mask=mm[:,None])

def bench(fn, reps=10, iters=15):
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
T=1024
af=(torch.randn(T,G,R,device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
wf=(torch.randn(G,D,R,device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
out=torch.empty((G,T,D),dtype=torch.float32,device=DEV)
best=None
for BM in (32,64,128,256):
  for BN in (64,128,256):
    for BK in (64,128):
      if BM*BN > 256*256: continue
      for nw in (4,8):
        grid=(G, triton.cdiv(T,BM), D//BN)
        try:
          ms=bench(lambda: _gemm[grid](af,wf,out,T_=T,G_=G,D_=D,R_=R,BM=BM,BN=BN,BK=BK,num_warps=nw))
          tf=2*G*T*D*R/(ms*1e-3)/1e12
          if best is None or tf>best[0]: best=(tf,BM,BN,BK,nw,ms)
          print(f"BM={BM} BN={BN} BK={BK} nw={nw}: {ms:.4f} ms {tf:.1f} TF")
        except Exception as e:
          print(f"BM={BM} BN={BN} BK={BK} nw={nw}: FAIL {type(e).__name__}")
print("BEST:", best)
