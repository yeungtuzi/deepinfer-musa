"""R14-A2.1 diag: localize the fused-GEMV bottleneck. DECODE constexpr (0=exp2,1=bitcast),
USE_ATOMIC, USE_SF as constexpr branches. Shapes G=8 D=1024 R=4096, grid=(8,32,16)."""
import os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import triton
import triton.language as tl

DEV = torch.device("musa", 0)
torch.musa.set_device(0)
G, D, R = 8, 1024, 4096
SFD, SFR = D // 32, R // 32
BLOCK_N, BLOCK_K = 32, 256


@triton.jit
def _empty(out_ptr):
    pid = tl.program_id(0)
    if pid == 1 << 30:
        tl.store(out_ptr, 1.0)


@triton.jit
def _gemv(a_ptr, asf_ptr, q_ptr, sfw_ptr, out_ptr,
          D_: tl.constexpr, R_: tl.constexpr, SFD_: tl.constexpr, SFR_: tl.constexpr,
          BLOCK_N_: tl.constexpr, BLOCK_K_: tl.constexpr,
          DECODE: tl.constexpr, USE_ATOMIC: tl.constexpr, USE_SF: tl.constexpr):
    g = tl.program_id(0)
    nb = tl.program_id(1)
    kb = tl.program_id(2)
    offs_n = nb * BLOCK_N_ + tl.arange(0, BLOCK_N_)
    offs_k = kb * BLOCK_K_ + tl.arange(0, BLOCK_K_)
    a = tl.load(a_ptr + g * R_ + offs_k)
    if USE_SF:
        asf = tl.load(asf_ptr + g * SFR_ + (offs_k // 32))
        asc = tl.math.exp2(asf.to(tl.float32) - 127.0)
    else:
        asc = 1.0
    if DECODE == 0:  # exp2 decode
        s = (a >> 7) & 1
        body = a & 0x7F
        exp = body >> 3
        mant = (body & 0x7).to(tl.float32)
        mag = tl.where(exp == 0, mant * 0.001953125,
                       tl.math.exp2((exp - 7).to(tl.float32)) * (1.0 + mant * 0.125))
        a_f = tl.where(s == 1, -mag, mag) * asc
    else:  # bitcast decode
        sgn = ((a >> 7) & 1) << 31
        body = (a & 0x7F).to(tl.int32)
        exp = body >> 3
        mant = body & 7
        norm_f = (sgn | ((exp + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True)
        sub_f = mant.to(tl.float32) * 0.001953125
        sub_f = tl.where((a & 0x80) != 0, -sub_f, sub_f)
        a_f = tl.where(exp == 0, sub_f, norm_f) * asc
    q = tl.load(q_ptr + g * D_ * R_ + offs_n[:, None] * R_ + offs_k[None, :])
    if USE_SF:
        sfw = tl.load(sfw_ptr + g * SFD_ * SFR_ + (offs_n // 32)[:, None] * SFR_ + (offs_k // 32)[None, :])
        wsc = tl.math.exp2(sfw.to(tl.float32) - 127.0)
    else:
        wsc = 1.0
    if DECODE == 0:
        s = (q >> 7) & 1
        body = q & 0x7F
        exp = body >> 3
        mant = (body & 0x7).to(tl.float32)
        mag = tl.where(exp == 0, mant * 0.001953125,
                       tl.math.exp2((exp - 7).to(tl.float32)) * (1.0 + mant * 0.125))
        w_f = tl.where(s == 1, -mag, mag) * wsc
    else:
        sgn = ((q >> 7) & 1) << 31
        body = (q & 0x7F).to(tl.int32)
        exp = body >> 3
        mant = body & 7
        norm_f = (sgn | ((exp + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True)
        sub_f = mant.to(tl.float32) * 0.001953125
        sub_f = tl.where((q & 0x80) != 0, -sub_f, sub_f)
        w_f = tl.where(exp == 0, sub_f, norm_f) * wsc
    partial = tl.sum(a_f[None, :] * w_f, axis=1)
    if USE_ATOMIC:
        tl.atomic_add(out_ptr + g * D_ + offs_n, partial)
    else:
        tl.store(out_ptr + g * D_ + offs_n, partial)


def bench(fn, reps=20, iters=30):
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.musa.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3 / reps)
    return statistics.median(ts)


def main():
    torch.manual_seed(0)
    wq = (torch.randn(G, D, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
    wsf = torch.randint(111, 128, (G, SFD, SFR), dtype=torch.uint8, device=DEV)
    aq = (torch.randn(G, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
    asf = torch.randint(111, 128, (G, SFR), dtype=torch.uint8, device=DEV)
    wu, au = wq.view(torch.uint8), aq.view(torch.uint8)
    out = torch.zeros(G, D, dtype=torch.float32, device=DEV)
    grid = (G, D // BLOCK_N, R // BLOCK_K)
    e = torch.empty(1, dtype=torch.float32, device=DEV)
    by = G * D * R / 2**30

    def rep(name, **kw):
        ms = bench(lambda: _gemv[grid](au, asf, wu, wsf, out, D_=D, R_=R, SFD_=SFD, SFR_=SFR,
                                       BLOCK_N_=BLOCK_N, BLOCK_K_=BLOCK_K, num_warps=4, **kw))
        print(f"{name:34s} {ms:8.4f} ms  {by/(ms*1e-3):7.1f} GiB/s")

    ms = bench(lambda: _empty[(4096,)](e))
    print(f"{'launch floor (empty, grid 4096)':34s} {ms:8.4f} ms")
    rep("exp2  + atomic + sf", DECODE=0, USE_ATOMIC=True, USE_SF=True)
    rep("bitcast + atomic + sf", DECODE=1, USE_ATOMIC=True, USE_SF=True)
    rep("bitcast + store  + sf", DECODE=1, USE_ATOMIC=False, USE_SF=True)
    rep("bitcast + atomic + const-scale", DECODE=1, USE_ATOMIC=True, USE_SF=False)


if __name__ == "__main__":
    main()
