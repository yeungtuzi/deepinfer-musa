"""R14-A2.2b whole-path: fused GEMV (k-split+atomic, fp32 acc) + Triton output-quant
(per-32-channel ue8m0 + e4m3). Time the WHOLE path vs bf16-path whole 0.149 ms.
T=1. cos of dequant(quantized out) vs fp32 ref."""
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
def _dec(x):
    u = x.to(tl.int32)
    e = (u >> 3) & 15
    mant = u & 7
    mag = tl.where(e == 0, mant.to(tl.float32) * 0.001953125,
                   (((e + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True))
    return mag * tl.where((u & 0x80) != 0, -1.0, 1.0)


@triton.jit
def _gemv(a_ptr, asf_ptr, q_ptr, wsf_ptr, acc_ptr,
          D_: tl.constexpr, R_: tl.constexpr, SFD_: tl.constexpr, SFR_: tl.constexpr,
          BLOCK_N_: tl.constexpr, BLOCK_K_: tl.constexpr):
    g = tl.program_id(0)
    nb = tl.program_id(1)
    kb = tl.program_id(2)
    offs_n = nb * BLOCK_N_ + tl.arange(0, BLOCK_N_)
    offs_k = kb * BLOCK_K_ + tl.arange(0, BLOCK_K_)
    a = tl.load(a_ptr + g * R_ + offs_k)
    asf = tl.load(asf_ptr + g * SFR_ + (offs_k // 32))
    q = tl.load(q_ptr + g * D_ * R_ + offs_n[:, None] * R_ + offs_k[None, :])
    wsf = tl.load(wsf_ptr + g * SFD_ * SFR_ + nb * SFR_ + (offs_k // 32))
    a_scaled = _dec(a) * (asf * wsf)          # fold weight scale into a (nb fixed)
    partial = tl.sum(a_scaled[None, :] * _dec(q), axis=1)
    tl.atomic_add(acc_ptr + g * D_ + offs_n, partial)


@triton.jit
def _quant(acc_ptr, q_ptr, sf_ptr, D_: tl.constexpr):
    g = tl.program_id(0)
    db = tl.program_id(1)                      # d-block of 32
    offs = db * 32 + tl.arange(0, 32)
    acc = tl.load(acc_ptr + g * D_ + offs)
    amax = tl.max(tl.abs(acc))
    e = tl.math.ceil(tl.math.log2(tl.maximum(amax, 1e-9) / 448.0))
    scale = tl.math.exp2(e)
    qv = acc / scale
    tl.store(q_ptr + g * D_ + offs, qv.to(tl.float8e4nv))
    tl.store(sf_ptr + g * (D_ // 32) + db, e + 127.0)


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
    wsf = torch.exp2((torch.randint(111, 128, (G, SFD, SFR), dtype=torch.int32, device=DEV) - 127).to(torch.float32))
    aq = (torch.randn(G, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
    asf = torch.exp2((torch.randint(111, 128, (G, SFR), dtype=torch.int32, device=DEV) - 127).to(torch.float32))
    wu, au = wq.view(torch.uint8), aq.view(torch.uint8)
    acc = torch.zeros(G, D, dtype=torch.float32, device=DEV)
    oq = torch.empty(G, D, dtype=torch.float8_e4m3fn, device=DEV)
    osf = torch.empty(G, SFD, dtype=torch.float32, device=DEV)
    grid = (G, D // BLOCK_N, R // BLOCK_K)
    ggrid = (G, SFD)

    def whole():
        acc.zero_()
        _gemv[grid](au, asf, wu, wsf, acc, D_=D, R_=R, SFD_=SFD, SFR_=SFR,
                     BLOCK_N_=BLOCK_N, BLOCK_K_=BLOCK_K, num_warps=4)
        _quant[ggrid](acc, oq, osf, D_=D)

    whole()
    # cos: dequant(quantized out) vs fp32 ref
    wsf_rep = wsf.repeat_interleave(32, 1).repeat_interleave(32, 2)
    asf_rep = asf.repeat_interleave(32, 1)
    ref = torch.einsum("gr,gdr->gd", aq.to(torch.float32) * asf_rep, wq.to(torch.float32) * wsf_rep)
    oq_f = oq.to(torch.float32) * (torch.exp2(osf - 127.0)).repeat_interleave(32, 1)
    cos = torch.nn.functional.cosine_similarity(oq_f.flatten(), ref.flatten(), dim=0).item()

    ms_whole = bench(whole)
    ms_gemv = bench(lambda: (_gemv[grid](au, asf, wu, wsf, acc, D_=D, R_=R, SFD_=SFD, SFR_=SFR,
                              BLOCK_N_=BLOCK_N, BLOCK_K_=BLOCK_K, num_warps=4)))
    by = G * D * R / 2**30
    print(f"whole path (GEMV+quant): {ms_whole:.4f} ms   GEMV-only: {ms_gemv:.4f} ms"
          f"   quant≈{ms_whole-ms_gemv:.4f} ms")
    print(f"  cos(dequant(quant) vs fp32 ref) = {cos:.6f}   [bf16-path whole bar = 0.149 ms]")


if __name__ == "__main__":
    main()
