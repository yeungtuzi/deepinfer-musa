"""R14-A2.3 pure-fp8 TC end-to-end: pre-fold weight scale into an fp8 copy once at init
(w_folded = fp8(w * wsf)), at runtime fold a (a_folded = fp8(a * asf)) then ONE fp8 tl.dot
-> fp32 acc -> output quant. Time vs scalar fused (0.107) and bf16-path (0.149). T=1..128."""
import os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import triton
import triton.language as tl

DEV = torch.device("musa", 0)
torch.musa.set_device(0)
G, D, R = 8, 1024, 4096
SFD, SFR, CSFJ = D // 32, R // 32, R // 32 // 4
BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 128


@triton.jit
def _dec(x):
    u = x.to(tl.int32)
    e = (u >> 3) & 15
    mant = u & 7
    mag = tl.where(e == 0, mant.to(tl.float32) * 0.001953125,
                   (((e + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True))
    return mag * tl.where((u & 0x80) != 0, -1.0, 1.0)


@triton.jit
def _fold_a(a_ptr, csf_ptr, af_ptr, T_, G_: tl.constexpr, R_: tl.constexpr, CSFJ_: tl.constexpr):
    """a_folded[t,g,r] = fp8(a * exp2(ue8m0_code - 127)) elementwise; one program per (t,g,r-chunk)."""
    pid = tl.program_id(0)
    t = pid // G_
    g = pid % G_
    offs = tl.arange(0, 256)
    for base in range(0, R_, 256):
        r = base + offs
        a = tl.load(a_ptr + (t * G_ + g) * R_ + r)
        kb = r // 32
        csf = tl.load(csf_ptr + (t * G_ + g) * CSFJ_ + (kb // 4))
        sub = kb % 4
        code = tl.where(sub == 0, csf & 0xFF, tl.where(sub == 1, (csf >> 8) & 0xFF,
                      tl.where(sub == 2, (csf >> 16) & 0xFF, (csf >> 24) & 0xFF)))
        asf = tl.math.exp2(code.to(tl.float32) - 127.0)
        v = _dec(a) * asf
        tl.store(af_ptr + (t * G_ + g) * R_ + r, v.to(tl.float8e4nv))


@triton.jit
def _gemm_tc(af_ptr, wf_ptr, c_ptr, T_, D_: tl.constexpr, R_: tl.constexpr,
             BLOCK_M_: tl.constexpr, BLOCK_N_: tl.constexpr, BLOCK_K_: tl.constexpr):
    g = tl.program_id(0)
    pm = tl.program_id(1)
    pn = tl.program_id(2)
    om = pm * BLOCK_M_ + tl.arange(0, BLOCK_M_)
    on = pn * BLOCK_N_ + tl.arange(0, BLOCK_N_)
    ok = tl.arange(0, BLOCK_K_)
    acc = tl.zeros((BLOCK_M_, BLOCK_N_), dtype=tl.float32)
    for kb in range(0, R_ // BLOCK_K_):
        kk = kb * BLOCK_K_ + ok
        a = tl.load(af_ptr + g * T_ * R_ + om[:, None] * R_ + kk[None, :], mask=om[:, None] < T_, other=0.0)
        b = tl.load(wf_ptr + g * D_ * R_ + on[:, None] * R_ + kk[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(c_ptr + g * T_ * D_ + om[:, None] * D_ + on[None, :], acc, mask=om[:, None] < T_)


def bench(fn, reps=10, iters=20):
    for _ in range(3):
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
    wsf = torch.exp2((torch.randint(112, 128, (G, SFD, SFR), dtype=torch.int32, device=DEV) - 127).to(torch.float32))
    # pre-fold weight once at init
    wf = (wq.to(torch.float32) * wsf.repeat_interleave(32, 1).repeat_interleave(32, 2)).to(torch.float8_e4m3fn)
    print(f"{'T':>6} | {'fold_a':>8} | {'tc gemm':>8} | {'whole':>8} | {'TFLOP/s':>8}")
    for T in (1, 4, 16, 64, 128, 512, 1024):
        aq = (torch.randn(T, G, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
        acode = torch.randint(112, 128, (T, G, R // 32), dtype=torch.int64, device=DEV)
        b = acode.reshape(T, G, CSFJ, 4)
        csf = (b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)).to(torch.int32)
        af = torch.empty_like(aq)
        out = torch.empty((G, T, D), dtype=torch.float32, device=DEV)
        fgrid = (T * G,)
        ggrid = (G, triton.cdiv(T, BLOCK_M), D // BLOCK_N)
        ms_fold = bench(lambda: _fold_a[fgrid](aq.view(torch.uint8), csf, af, T, G_=G, R_=R, CSFJ_=CSFJ))
        ms_gemm = bench(lambda: _gemm_tc[ggrid](af, wf, out, T, D_=D, R_=R,
                                                BLOCK_M_=BLOCK_M, BLOCK_N_=BLOCK_N, BLOCK_K_=BLOCK_K, num_warps=4))
        def whole():
            _fold_a[fgrid](aq.view(torch.uint8), csf, af, T, G_=G, R_=R, CSFJ_=CSFJ)
            _gemm_tc[ggrid](af, wf, out, T, D_=D, R_=R,
                            BLOCK_M_=BLOCK_M, BLOCK_N_=BLOCK_N, BLOCK_K_=BLOCK_K, num_warps=4)
        ms_whole = bench(whole)
        tf = 2 * G * T * D * R / (ms_whole * 1e-3) / 1e12
        print(f"{T:>6} | {ms_fold:>8.4f} | {ms_gemm:>8.4f} | {ms_whole:>8.4f} | {tf:>8.2f}")


if __name__ == "__main__":
    main()
