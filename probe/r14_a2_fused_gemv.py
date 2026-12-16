"""R14-A2.1: fused fp8 wv ein sum single kernel (T=1 decode shape), Triton-MUSA.
In-kernel e4m3 decode + ue8m0 scale (dynamic dequant), k-split + atomic_add.
Checks: (1) e4m3 decode vs torch, (2) block dequant vs _dequant, (3) fused vs fp32 ref cos,
(4) timing vs 0.149 ms/layer bar. Shapes G=8 D=1024 R=4096 (wv)."""
import os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import triton
import triton.language as tl

DEV = torch.device("musa", 0)
torch.musa.set_device(0)
G, D, R = 8, 1024, 4096
SFD, SFR = D // 32, R // 32  # 32, 128


@triton.jit
def _e4m3(x):
    s = (x >> 7) & 1
    body = x & 0x7F
    exp = body >> 3
    mant = (body & 0x7).to(tl.float32)
    mag = tl.where(exp == 0, mant * 0.001953125,  # 2^-9
                   tl.math.exp2((exp - 7).to(tl.float32)) * (1.0 + mant * 0.125))
    return tl.where(s == 1, -mag, mag)


@triton.jit
def _wv_fp8_gemv(a_ptr, asf_ptr, q_ptr, sfw_ptr, out_ptr,
                 D_: tl.constexpr, R_: tl.constexpr, SFD_: tl.constexpr, SFR_: tl.constexpr,
                 BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    g = tl.program_id(0)
    nb = tl.program_id(1)
    kb = tl.program_id(2)
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + g * R_ + offs_k)
    asf = tl.load(asf_ptr + g * SFR_ + (offs_k // 32))
    a_f = _e4m3(a) * tl.math.exp2(asf.to(tl.float32) - 127.0)
    q = tl.load(q_ptr + g * D_ * R_ + offs_n[:, None] * R_ + offs_k[None, :])
    sfw = tl.load(sfw_ptr + g * SFD_ * SFR_ + (offs_n // 32)[:, None] * SFR_ + (offs_k // 32)[None, :])
    w_f = _e4m3(q) * tl.math.exp2(sfw.to(tl.float32) - 127.0)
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
    # canonical quantized operands
    wq = (torch.randn(G, D, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
    wsf = torch.randint(111, 128, (G, SFD, SFR), dtype=torch.uint8, device=DEV)
    aq = (torch.randn(G, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
    asf = torch.randint(111, 128, (G, SFR), dtype=torch.uint8, device=DEV)
    wu, au = wq.view(torch.uint8), aq.view(torch.uint8)

    # (1) e4m3 decode: Triton vs torch
    @triton.jit
    def _dec_kernel(x_ptr, o_ptr, N: tl.constexpr):
        i = tl.program_id(0) * N + tl.arange(0, N)
        tl.store(o_ptr + i, _e4m3(tl.load(x_ptr + i)))
    x = torch.randint(0, 256, (G * D * R,), dtype=torch.uint8, device=DEV)
    o = torch.empty(G * D * R, dtype=torch.float32, device=DEV)
    _dec_kernel[(x.numel() // 1024,)](x, o, N=1024)
    ref = x.view(torch.float8_e4m3fn).to(torch.float32)
    m = ~ref.isnan()  # 0x7F -> NaN in torch; skip
    d1 = (o[m] - ref[m]).abs().max().item()

    # (2) block dequant: replicate vs _dequant(bf16)
    from deepinfer.musa_ops.shims import deep_gemm_shim as dgs
    wsf_rep = wsf.repeat_interleave(32, dim=1).repeat_interleave(32, dim=2).to(torch.float32)
    my_bf16 = (wq.to(torch.float32) * torch.exp2(wsf_rep - 127.0)).to(torch.bfloat16)
    shim_bf16 = dgs._dequant((wq, wsf), 1, 32, torch.bfloat16)
    d2 = (my_bf16.float() - shim_bf16.float()).abs().max().item()

    # (3) fp32 reference acc
    asf_rep = asf.repeat_interleave(32, dim=1).to(torch.float32)
    a_ref = aq.to(torch.float32) * torch.exp2(asf_rep - 127.0)          # [G,R]
    w_ref = wq.to(torch.float32) * torch.exp2(wsf_rep - 127.0)          # [G,D,R]
    ref_acc = torch.einsum("gr,gdr->gd", a_ref, w_ref)                   # [G,D]

    # fused kernel
    out = torch.zeros(G, D, dtype=torch.float32, device=DEV)
    BLOCK_N, BLOCK_K = 32, 256
    grid = (G, D // BLOCK_N, R // BLOCK_K)
    def run():
        out.zero_()
        _wv_fp8_gemv[grid](au, asf, wu, wsf, out, D_=D, R_=R, SFD_=SFD, SFR_=SFR,
                           BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4)
    run()
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref_acc.flatten(), dim=0).item()
    rel = ((out - ref_acc).norm() / ref_acc.norm()).item()

    # (4) timing
    ms = bench(run)
    gbs = G * D * R / (ms * 1e-3) / 2**30
    print(f"(1) e4m3 decode vs torch      max|d| = {d1:.3e}")
    print(f"(2) block dequant vs _dequant max|d| = {d2:.3e}  (bf16 rounding)")
    print(f"(3) fused vs fp32 ref         cos = {cos:.6f}  relL2 = {rel:.3e}")
    print(f"(4) fused kernel              {ms:.4f} ms/layer  ({gbs:.0f} GiB/s on 32 MiB weight)"
          f"   [bar: 0.149 ms]")
    print(f"    grid={grid} BLOCK_N={BLOCK_N} BLOCK_K={BLOCK_K} warps=4")


if __name__ == "__main__":
    main()
