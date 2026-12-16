"""R14-A2.2a: layout de-risk. Fused wv GEMV (T=1) reading the REAL per-32x32 scale layout
[W, SFD=32, SFR=128] fp32 (scale = 2^k, direct multiply), mag+sign decode. Validate the
d//32==nb scale indexing against an fp32 reference. BLOCK_N=32 BLOCK_K=128 fold-scale."""
import os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import triton
import triton.language as tl

DEV = torch.device("musa", 0)
torch.musa.set_device(0)
G, D, R = 8, 1024, 4096
SFD, SFR = D // 32, R // 32   # 32, 128  (real Wv.weight.sf.view(8,32,128))
BLOCK_N, BLOCK_K = 32, 128


@triton.jit
def _dec(x):
    u = x.to(tl.int32)
    e = (u >> 3) & 15
    mant = u & 7
    mag = tl.where(e == 0, mant.to(tl.float32) * 0.001953125,
                   (((e + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True))
    return mag * tl.where((u & 0x80) != 0, -1.0, 1.0)


@triton.jit
def _gemv(a_ptr, asf_ptr, q_ptr, wsf_ptr, out_ptr,
          D_: tl.constexpr, R_: tl.constexpr, SFD_: tl.constexpr, SFR_: tl.constexpr,
          BLOCK_N_: tl.constexpr, BLOCK_K_: tl.constexpr):
    g = tl.program_id(0)
    nb = tl.program_id(1)
    kb = tl.program_id(2)
    offs_n = nb * BLOCK_N_ + tl.arange(0, BLOCK_N_)
    offs_k = kb * BLOCK_K_ + tl.arange(0, BLOCK_K_)
    a = tl.load(a_ptr + g * R_ + offs_k)
    asf = tl.load(asf_ptr + g * SFR_ + (offs_k // 32))       # a-side per-32 scale [BLOCK_K] fp32
    q = tl.load(q_ptr + g * D_ * R_ + offs_n[:, None] * R_ + offs_k[None, :])
    wsf = tl.load(wsf_ptr + g * SFD_ * SFR_ + nb * SFR_ + (offs_k // 32))  # [BLOCK_K] fp32 (real layout)
    a_scaled = _dec(a) * asf                                  # [BLOCK_K]
    w = _dec(q) * wsf[None, :]                               # [BLOCK_N, BLOCK_K]
    partial = tl.sum(a_scaled[None, :] * w, axis=1)
    tl.atomic_add(out_ptr + g * D_ + offs_n, partial)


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
    # real-layout scale: [G, SFD, SFR] fp32, ue8m0-style 2^k, code in [111,127] -> [2^-16, 1]
    wcode = torch.randint(111, 128, (G, SFD, SFR), dtype=torch.int32, device=DEV)
    wsf = torch.exp2((wcode - 127).to(torch.float32))
    aq = (torch.randn(G, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
    acode = torch.randint(111, 128, (G, SFR), dtype=torch.int32, device=DEV)
    asf = torch.exp2((acode - 127).to(torch.float32))
    wu, au = wq.view(torch.uint8), aq.view(torch.uint8)

    # fp32 reference: replicate [G,SFD,SFR] -> [G,D,R], dequant, einsum
    wsf_rep = wsf.repeat_interleave(32, dim=1).repeat_interleave(32, dim=2)   # [G,D,R]
    asf_rep = asf.repeat_interleave(32, dim=1)                                 # [G,R]
    ref = torch.einsum("gr,gdr->gd", aq.to(torch.float32) * asf_rep,
                       wq.to(torch.float32) * wsf_rep)

    out = torch.zeros(G, D, dtype=torch.float32, device=DEV)
    grid = (G, D // BLOCK_N, R // BLOCK_K)
    run = lambda: (_gemv[grid](au, asf, wu, wsf, out, D_=D, R_=R, SFD_=SFD, SFR_=SFR,
                               BLOCK_N_=BLOCK_N, BLOCK_K_=BLOCK_K, num_warps=4), out.zero_())
    out.zero_()
    _gemv[grid](au, asf, wu, wsf, out, D_=D, R_=R, SFD_=SFD, SFR_=SFR,
                 BLOCK_N_=BLOCK_N, BLOCK_K_=BLOCK_K, num_warps=4)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    rel = ((out - ref).norm() / ref.norm()).item()
    # time (re-zero each rep)
    def timed():
        out.zero_()
        _gemv[grid](au, asf, wu, wsf, out, D_=D, R_=R, SFD_=SFD, SFR_=SFR,
                    BLOCK_N_=BLOCK_N, BLOCK_K_=BLOCK_K, num_warps=4)
    ms = bench(timed)
    by = G * D * R / 2**30
    print(f"real-layout [8,32,128] fp32 scale, T=1 fused GEMV:")
    print(f"  cos vs fp32 ref = {cos:.6f}   relL2 = {rel:.3e}")
    print(f"  {ms:.4f} ms/layer  ({by/(ms*1e-3):.0f} GiB/s)   [bar 0.149 bf16 / 0.096 mag-sign]")


if __name__ == "__main__":
    main()
