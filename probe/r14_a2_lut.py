"""R14-A2.1 variant: LUT decode (gather 256-float e4m3 table) + 1D scale broadcast
(vs exp2 baseline 0.387 ms). BLOCK_N=32 so offs_n//32 == nb (scalar) -> scale is a 1D load."""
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
def _gemv_lut(a_ptr, asf_ptr, q_ptr, sfw_ptr, lut_ptr, out_ptr,
              D_: tl.constexpr, R_: tl.constexpr, SFD_: tl.constexpr, SFR_: tl.constexpr,
              BLOCK_N_: tl.constexpr, BLOCK_K_: tl.constexpr,
              SCALE_1D: tl.constexpr):
    g = tl.program_id(0)
    nb = tl.program_id(1)
    kb = tl.program_id(2)
    offs_n = nb * BLOCK_N_ + tl.arange(0, BLOCK_N_)
    offs_k = kb * BLOCK_K_ + tl.arange(0, BLOCK_K_)
    a = tl.load(a_ptr + g * R_ + offs_k)
    asf = tl.load(asf_ptr + g * SFR_ + (offs_k // 32))
    a_f = tl.load(lut_ptr + a.to(tl.int32)) * tl.math.exp2(asf.to(tl.float32) - 127.0)
    q = tl.load(q_ptr + g * D_ * R_ + offs_n[:, None] * R_ + offs_k[None, :])
    if SCALE_1D:  # offs_n//32 == nb (scalar) when BLOCK_N_==32
        sfw = tl.load(sfw_ptr + g * SFD_ * SFR_ + nb * SFR_ + (offs_k // 32))
        wsc = tl.math.exp2(sfw.to(tl.float32) - 127.0)[None, :]
    else:
        sfw = tl.load(sfw_ptr + g * SFD_ * SFR_ + (offs_n // 32)[:, None] * SFR_ + (offs_k // 32)[None, :])
        wsc = tl.math.exp2(sfw.to(tl.float32) - 127.0)
    w_f = tl.load(lut_ptr + q.to(tl.int32)) * wsc
    partial = tl.sum(a_f[None, :] * w_f, axis=1)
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
    # LUT on CPU (reliable float8 view) -> H2D
    lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32).to(DEV)
    out = torch.zeros(G, D, dtype=torch.float32, device=DEV)
    grid = (G, D // BLOCK_N, R // BLOCK_K)
    by = G * D * R / 2**30

    def rep(name, **kw):
        ms = bench(lambda: _gemv_lut[grid](au, asf, wu, wsf, lut, out, D_=D, R_=R,
                                           SFD_=SFD, SFR_=SFR, BLOCK_N_=BLOCK_N, BLOCK_K_=BLOCK_K,
                                           num_warps=4, **kw))
        print(f"{name:38s} {ms:8.4f} ms  {by/(ms*1e-3):7.1f} GiB/s")

    rep("LUT decode + 2D scale gather", SCALE_1D=False)
    rep("LUT decode + 1D scale broadcast", SCALE_1D=True)

    # correctness of the 1D variant vs fp32 ref
    asf_rep = asf.repeat_interleave(32, dim=1).to(torch.float32)
    wsf_rep = wsf.repeat_interleave(32, dim=1).repeat_interleave(32, dim=2).to(torch.float32)
    a_ref = aq.to(torch.float32) * torch.exp2(asf_rep - 127.0)
    w_ref = wq.to(torch.float32) * torch.exp2(wsf_rep - 127.0)
    ref = torch.einsum("gr,gdr->gd", a_ref, w_ref)
    out.zero_()
    _gemv_lut[grid](au, asf, wu, wsf, lut, out, D_=D, R_=R, SFD_=SFD, SFR_=SFR,
                    BLOCK_N_=BLOCK_N, BLOCK_K_=BLOCK_K, num_warps=4, SCALE_1D=True)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    print(f"1D variant vs fp32 ref cos = {cos:.6f}")


if __name__ == "__main__":
    main()
