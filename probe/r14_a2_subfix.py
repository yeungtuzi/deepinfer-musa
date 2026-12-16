"""R14-A2.1 subnormal-branch fix: normal via bitcast, subnormal via MASKED LUT load
(mask=(e==0) -> only subnormal elements gather). vs bitcast-opt (0.111), LUT (0.103),
normal-only floor (0.0555). All fold-scale + 1D + BLOCK_N=32 BLOCK_K=128."""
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
def _dec_masked(x, lut_ptr):
    u = x.to(tl.int32)
    e = (u >> 3) & 15
    norm = (((u & 0x80) << 24) | ((e + 120) << 23) | ((u & 7) << 20)).to(tl.float32, bitcast=True)
    lut_val = tl.load(lut_ptr + u, mask=(e == 0), other=0.0)  # gather only subnormal
    return tl.where(e == 0, lut_val, norm)


@triton.jit
def _dec_full(x):
    u = x.to(tl.int32)
    e = (u >> 3) & 15
    norm = (((u & 0x80) << 24) | ((e + 120) << 23) | ((u & 7) << 20)).to(tl.float32, bitcast=True)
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
        a_scaled = _dec_masked(a, lut_ptr) * ascwsc
        w = _dec_masked(q, lut_ptr)
    else:
        a_scaled = _dec_full(a) * ascwsc
        w = _dec_full(q)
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
    # subnormal prevalence in the test weights
    wsub = ((wu >> 3) & 15 == 0).float().mean().item()
    for name, mode in (("bitcast + masked-LUT sub", 0), ("bitcast full (ref)", 1)):
        ms = bench(lambda: _gemv[grid](au, asf, wu, wsf, lut, out, D_=D, R_=R, SFD_=SFD,
                                       SFR_=SFR, BLOCK_N_=BLOCK_N, BLOCK_K_=BLOCK_K,
                                       num_warps=4, MODE=mode))
        out.zero_()
        _gemv[grid](au, asf, wu, wsf, lut, out, D_=D, R_=R, SFD_=SFD, SFR_=SFR,
                    BLOCK_N_=BLOCK_N, BLOCK_K_=BLOCK_K, num_warps=4, MODE=mode)
        cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
        print(f"{name:26s} {ms:8.4f} ms  {by/(ms*1e-3):7.1f} GiB/s  cos={cos:.6f}")
    print(f"(test-weight subnormal fraction e==0: {wsub:.4f})")


if __name__ == "__main__":
    main()
