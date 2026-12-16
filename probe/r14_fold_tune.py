"""Fold kernel tuning: block_k/num_warps/grid at M=1024,K=5120 (and with 2D grid variant)."""
import os, sys, time, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, triton
import triton.language as tl
DEV = torch.device("musa", 0); torch.musa.set_device(0)

@triton.jit
def _dec(x):
    u = x.to(tl.int32)
    e = (u >> 3) & 15
    mant = u & 7
    mag = tl.where(e == 0, mant.to(tl.float32) * 0.001953125,
                   (((e + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True))
    return mag * tl.where((u & 0x80) != 0, -1.0, 1.0)

@triton.jit
def _fold2d(a_ptr, sf_ptr, af_ptr, K: tl.constexpr, SFJ: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0); kb = tl.program_id(1)
    ok = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + row * K + ok)
    j = ok // 128; sub = (ok // 32) % 4
    c = tl.load(sf_ptr + row * SFJ + j).to(tl.uint32, bitcast=True)
    code = tl.where(sub == 0, c & 0xFF, tl.where(sub == 1, (c >> 8) & 0xFF,
                  tl.where(sub == 2, (c >> 16) & 0xFF, (c >> 24) & 0xFF)))
    s = tl.math.exp2(code.to(tl.float32) - 127.0)
    tl.store(af_ptr + row * K + ok, (_dec(a) * s).to(tl.float8e4nv))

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

M, K = 1024, 5120
torch.manual_seed(0)
q = (torch.randn(M, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
r = torch.randint(112,128,(M,K//32),dtype=torch.int64,device=DEV).reshape(M,-1,4)
sf = (r[...,0]|(r[...,1]<<8)|(r[...,2]<<16)|(r[...,3]<<24)).to(torch.int32)
out = torch.empty_like(q)
for bk in (128, 256, 512, 1024):
    for nw in (2, 4, 8):
        grid = (M, K // bk)
        def run():
            _fold2d[grid](q.view(torch.uint8), sf, out, K=K, SFJ=sf.shape[1], BLOCK_K=bk, num_warps=nw)
        ms = bench(run)
        print(f"bk={bk} nw={nw}: {ms:.4f} ms ({2*M*K/1e9/(ms*1e-3):.0f} GB/s)")
