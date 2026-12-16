"""Triton fold kernel: fp8 A[M,K] * per-32 scale (packed int32 sf[M,K//128]) -> fp8 A'[M,K]."""
import os, sys, time, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, triton
import triton.language as tl
DEV = torch.device("musa", 0); torch.musa.set_device(0)


@triton.jit
def _e4m3_dec(x):
    u = x.to(tl.int32)
    e = (u >> 3) & 15
    mant = u & 7
    mag = tl.where(e == 0, mant.to(tl.float32) * 0.001953125,
                   (((e + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True))
    return mag * tl.where((u & 0x80) != 0, -1.0, 1.0)


@triton.jit
def _fold2d(a_ptr, sf_ptr, af_ptr, K: tl.constexpr, SFJ: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    kb = tl.program_id(1)
    ok = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + row * K + ok)
    j = ok // 128  # 128 k per int32
    sub = (ok // 32) % 4
    c = tl.load(sf_ptr + row * SFJ + j).to(tl.uint32, bitcast=True)
    code = tl.where(sub == 0, c & 0xFF, tl.where(sub == 1, (c >> 8) & 0xFF,
                  tl.where(sub == 2, (c >> 16) & 0xFF, (c >> 24) & 0xFF)))
    s = tl.math.exp2(code.to(tl.float32) - 127.0)
    tl.store(af_ptr + row * K + ok, (_e4m3_dec(a) * s).to(tl.float8e4nv))


def fold_triton(q, sf, BLOCK_K=512):
    M, K = q.shape
    out = torch.empty_like(q)
    grid = (M, K // BLOCK_K)
    _fold2d[grid](q.view(torch.uint8), sf, out, K=K, SFJ=sf.shape[1], BLOCK_K=BLOCK_K, num_warps=4)
    return out


def bench(fn, reps=20, iters=20):
    for _ in range(3): fn()
    torch.musa.synchronize()
    ts=[]
    for _ in range(iters):
        t0=time.perf_counter()
        for _ in range(reps): fn()
        torch.musa.synchronize()
        ts.append((time.perf_counter()-t0)*1e3/reps)
    return statistics.median(ts)


def unpack_ref(q, sf):
    sfi = sf.to(torch.int64)
    c = torch.stack([sfi & 0xFF, (sfi >> 8) & 0xFF, (sfi >> 16) & 0xFF, (sfi >> 24) & 0xFF], -1).reshape(q.shape[0], q.shape[1]//32)
    s = torch.exp2((c - 127).to(torch.float32)).repeat_interleave(32, 1)
    return (q.to(torch.float32) * s).to(torch.float8_e4m3fn)

torch.manual_seed(0)
for (M, K) in ((1024, 5120), (4096, 5120), (8192, 5120), (8192, 512)):
    q = (torch.randn(M, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    acode = torch.randint(112, 128, (M, K//32), dtype=torch.int64, device=DEV)
    r = acode.reshape(M, -1, 4)
    sf = (r[...,0]|(r[...,1]<<8)|(r[...,2]<<16)|(r[...,3]<<24)).to(torch.int32)
    out = fold_triton(q, sf)
    ref = unpack_ref(q, sf)
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), 0).item()
    ms = bench(lambda: fold_triton(q, sf))
    print(f"M={M} K={K}: fold {ms:.4f} ms  ({2*M*K/1e9/(ms*1e-3):.0f} GB/s)  cos={cos:.6f}")
