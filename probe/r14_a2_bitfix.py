"""R14-A2.1 bitcast rewrite: all with fold-scale + 1D scale + BLOCK_N=32 BLOCK_K=128.
Variants: LUT (ref 0.102), bitcast-opt (.to bitcast), bitcast-normal-only (floor),
bitcast via tl.cast. Isolates whether the bitcast itself or the subnormal branch is slow."""
import os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import triton
import triton.language as tl

DEV = torch.device("musa", 0)
torch.musa.set_device(0)
G, D, R = 8, 1024, 4096
SFD, SFR = D // 32, R // 32
BLOCK_N, BLOCK_K = 32, 128


@triton.jit
def _dec_lut(x, lut_ptr):
    return tl.load(lut_ptr + x.to(tl.int32))


@triton.jit
def _dec_bit(x):
    u = x.to(tl.int32)
    e = (u >> 3) & 15
    norm = (((u & 0x80) << 24) | ((e + 120) << 23) | ((u & 7) << 20)).to(tl.float32, bitcast=True)
    sub = (u & 7).to(tl.float32) * 0.001953125
    sub = tl.where((u & 0x80) != 0, -sub, sub)
    return tl.where(e == 0, sub, norm)


@triton.jit
def _dec_bit_normonly(x):
    u = x.to(tl.int32)
    e = (u >> 3) & 15
    return (((u & 0x80) << 24) | ((e + 120) << 23) | ((u & 7) << 20)).to(tl.float32, bitcast=True)


@triton.jit
def _dec_bit_tlc(x):
    u = x.to(tl.int32)
    e = (u >> 3) & 15
    norm = tl.cast((u & 0x80) << 24 | (e + 120) << 23 | (u & 7) << 20, tl.float32, bitcast=True)
    sub = (u & 7).to(tl.float32) * 0.001953125
    sub = tl.where((u & 0x80) != 0, -sub, sub)
    return tl.where(e == 0, sub, norm)


@triton.jit
def _gemv(a_ptr, asf_ptr, q_ptr, sfw_ptr, lut_ptr, out_ptr,
          D_: tl.constexpr, R_: tl.constexpr, SFD_: tl.constexpr, SFR_: tl.constexpr,
          BLOCK_N_: tl.constexpr, BLOCK_K_: tl.constexpr, MODE: tl.constexpr):
    g = tl.program_id(0)
    nb = tl.program_id(1)
    kb = tl.program_id(2)
    offs_n = nb * BLOCK_N_ + tl.arange(0, BLOCK_N_)
    offs_k = kb * BLOCK_K_ + tl.arange(0, BLOCK_K_)
    a = tl.load(a_ptr + g * R_ + offs_k)
    asf = tl.load(asf_ptr + g * SFR_ + (offs_k // 32))
    q = tl.load(q_ptr + g * D_ * R_ + offs_n[:, None] * R_ + offs_k[None, :])
    sfw = tl.load(sfw_ptr + g * SFD_ * SFR_ + nb * SFR_ + (offs_k // 32))
    ascwsc = tl.math.exp2(asf.to(tl.float32) - 127.0) * tl.math.exp2(sfw.to(tl.float32) - 127.0)
    if MODE == 0:
        a_scaled = _dec_lut(a, lut_ptr) * ascwsc
        w = _dec_lut(q, lut_ptr)
    elif MODE == 1:
        a_scaled = _dec_bit(a) * ascwsc
        w = _dec_bit(q)
    elif MODE == 2:
        a_scaled = _dec_bit_normonly(a) * ascwsc
        w = _dec_bit_normonly(q)
    else:
        a_scaled = _dec_bit_tlc(a) * ascwsc
        w = _dec_bit_tlc(q)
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
    wsf = torch.randint(111, 128, (G, SFD, SFR), dtype=torch.uint8, device=DEV)
    aq = (torch.randn(G, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
    asf = torch.randint(111, 128, (G, SFR), dtype=torch.uint8, device=DEV)
    wu, au = wq.view(torch.uint8), aq.view(torch.uint8)
    lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32).to(DEV)
    out = torch.zeros(G, D, dtype=torch.float32, device=DEV)
    grid = (G, D // BLOCK_N, R // BLOCK_K)
    by = G * D * R / 2**30
    asf_rep = asf.repeat_interleave(32, dim=1).to(torch.float32)
    wsf_rep = wsf.repeat_interleave(32, dim=1).repeat_interleave(32, dim=2).to(torch.float32)
    ref = torch.einsum("gr,gdr->gd", aq.to(torch.float32) * torch.exp2(asf_rep - 127.0),
                       wq.to(torch.float32) * torch.exp2(wsf_rep - 127.0))
    for name, mode in (("LUT decode (ref)", 0), ("bitcast-opt", 1),
                      ("bitcast normal-only (floor)", 2), ("bitcast tl.cast", 3)):
        ms = bench(lambda: _gemv[grid](au, asf, wu, wsf, lut, out, D_=D, R_=R,
                                       SFD_=SFD, SFR_=SFR, BLOCK_N_=BLOCK_N, BLOCK_K_=BLOCK_K, num_warps=4, MODE=mode))
        out.zero_()
        _gemv[grid](au, asf, wu, wsf, lut, out, D_=D, R_=R, SFD_=SFD, SFR_=SFR, BLOCK_N_=BLOCK_N, BLOCK_K_=BLOCK_K,
                    num_warps=4, MODE=mode)
        cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
        print(f"{name:30s} {ms:8.4f} ms  {by/(ms*1e-3):7.1f} GiB/s  cos={cos:.6f}")


if __name__ == "__main__":
    main()
