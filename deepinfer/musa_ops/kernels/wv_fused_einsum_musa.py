"""R14-A2: fused fp8 wv ein sum (``bhr,hdr->bhd``) for MTT S5000 (mp_31).

Replaces the ``deep_gemm.fp8_einsum`` V2 chain (``dequant_fp8_transpose01_bf16`` +
``_dequant(b)`` + ``torch.bmm`` + ``transpose01_cast_fp8_ue8m0``) for the attention wv
projection. The wv weight is ``[G, D, R]`` fp8 e4m3 with a per-32x32-block ue8m0 scale
``[G, D//32, R//32]`` (fp32, value 2^k). One Triton GEMV kernel (token-batched, k-split +
``atomic_add``) decodes the weight in-kernel (e4m3 bit-manipulation + scale multiply), so the
weight is streamed as fp8 with no bf16 intermediate; the weight scale is folded into the
activation (valid because BLOCK_N == the 32-row scale granularity, so ``d//32`` is constant per
program). The fp32 accumulator is transposed to ``[G, T, D]`` bf16 and re-quantized by the
existing ``transpose01_cast_fp8_ue8m0_musa``, keeping the production ``out_sf`` layout.

Measured (``probe/r14_a2_wholepath.py``, T=1, GPU0): whole path 0.107 ms vs the bf16-cache path
0.149 ms (28% faster); cos(dequant(quant) vs fp32 ref) 0.99965. Layout de-risk
(``probe/r14_a2_layout.py``): cos 1.000000.

Constraints: ``BLOCK_K`` must satisfy ``BLOCK_K == 4 * 32`` so one packed int32 of the context
scale (4 ue8m0 codes) is consumed per program; ``BLOCK_N`` must equal the weight-scale row
granularity (32) for the fold to be valid.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from deepinfer.musa_ops.kernels import mp31_gemm_musa

_BLOCK_N = 32
_BLOCK_K = 128
_NUM_WARPS = 4

_BUF_CACHE: dict[tuple, torch.Tensor] = {}


def _buf(key: tuple, shape: tuple, dtype: torch.dtype, device: torch.device, zero: bool) -> torch.Tensor:
    buf = _BUF_CACHE.get(key)
    if buf is None or buf.device != device or buf.shape != torch.Size(shape):
        buf = torch.empty(shape, dtype=dtype, device=device)
        _BUF_CACHE[key] = buf
    if zero:
        buf.zero_()
    return buf


@triton.jit
def _e4m3_dec(x):
    """e4m3fn uint8 -> fp32. Magnitude via bit-assembly for normals, ``mant * 2^-9`` for
    subnormals, sign applied by a single multiply (faster than per-branch ``tl.where`` on
    Triton-MUSA; see probe/r14_a2_signfix.py)."""
    u = x.to(tl.int32)
    e = (u >> 3) & 15
    mant = u & 7
    mag = tl.where(
        e == 0,
        mant.to(tl.float32) * 0.001953125,
        (((e + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True),
    )
    return mag * tl.where((u & 0x80) != 0, -1.0, 1.0)


@triton.jit
def _wv_gemm_kernel(
    a_ptr, csf_ptr, q_ptr, wsf_ptr, acc_ptr,
    G: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
    SFD: tl.constexpr, SFR: tl.constexpr, CSFJ: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """out[t, g, d] += sum_r a[t, g, r] * q[g, d, r]; one program per (t*g, d-block, k-chunk).

    ``a_ptr``/``q_ptr`` are uint8 views of the fp8 tensors. ``csf_ptr`` is the packed context
    scale (int32, 4 ue8m0 codes per int32 along r//32). ``wsf_ptr`` is the fp32 weight scale
    ``[G, SFD, SFR]`` (per 32x32 block). ``acc_ptr`` is the fp32 accumulator ``[T, G, D]``.
    """
    pid0 = tl.program_id(0)
    t = pid0 // G
    g = pid0 % G
    nb = tl.program_id(1)
    kb = tl.program_id(2)
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)

    a = tl.load(a_ptr + (t * G + g) * R + offs_k)
    # context scale: BLOCK_K//32 ue8m0 codes packed 4 per int32 -> exactly one int32 per program.
    csf = tl.load(csf_ptr + (t * G + g) * CSFJ + kb).to(tl.uint32, bitcast=True)
    sub = offs_k // 32 - (BLOCK_K // 32) * kb  # {0,1,2,3} per element
    c0 = csf & 0xFF
    c1 = (csf >> 8) & 0xFF
    c2 = (csf >> 16) & 0xFF
    c3 = (csf >> 24) & 0xFF
    code = tl.where(sub == 0, c0, tl.where(sub == 1, c1, tl.where(sub == 2, c2, c3)))
    asf = tl.math.exp2(code.to(tl.float32) - 127.0)  # [BLOCK_K]

    # weight scale [G, SFD, SFR]; nb is the d-block (BLOCK_N == scale granularity), folded into a.
    wsf = tl.load(wsf_ptr + g * SFD * SFR + nb * SFR + (offs_k // 32))  # [BLOCK_K] fp32
    a_scaled = _e4m3_dec(a) * (asf * wsf)  # [BLOCK_K]

    q = tl.load(q_ptr + g * D * R + offs_n[:, None] * R + offs_k[None, :])  # [BLOCK_N, BLOCK_K] u8
    partial = tl.sum(a_scaled[None, :] * _e4m3_dec(q), axis=1)  # [BLOCK_N]
    tl.atomic_add(acc_ptr + (t * G + g) * D + offs_n, partial)


def wv_gemm_acc(context_fp8: torch.Tensor, context_sf: torch.Tensor, wv_q: torch.Tensor,
                wv_sf: torch.Tensor) -> torch.Tensor:
    """Run the fused GEMV only; returns the fp32 accumulator ``[T, G, D]`` (zeroed each call)."""
    T, G, R = context_fp8.shape
    _, D, _ = wv_q.shape
    SFD, SFR = int(wv_sf.shape[1]), int(wv_sf.shape[2])
    CSFJ = int(context_sf.shape[2])
    acc = _buf(("acc", T, G, D), (T, G, D), torch.float32, context_fp8.device, zero=True)
    grid = (T * G, D // _BLOCK_N, R // _BLOCK_K)
    _wv_gemm_kernel[grid](
        context_fp8.view(torch.uint8), context_sf, wv_q.view(torch.uint8), wv_sf, acc,
        G=G, D=D, R=R, SFD=SFD, SFR=SFR, CSFJ=CSFJ,
        BLOCK_N=_BLOCK_N, BLOCK_K=_BLOCK_K, num_warps=_NUM_WARPS,
    )
    return acc


def wv_fp8_einsum_fused(context_fp8: torch.Tensor, context_sf: torch.Tensor, wv_q: torch.Tensor,
                        wv_sf: torch.Tensor, out_q: torch.Tensor, out_sf: torch.Tensor) -> bool:
    """Full fused wv ein sum: GEMV -> ``[G, T, D]`` bf16 -> ``transpose01_cast_fp8_ue8m0``.

    Writes ``out_q`` (``[T, G, D]`` fp8 e4m3) and ``out_sf`` (packed/TMA-aligned) exactly as the
    ``fp8_einsum`` V2 path. Returns False if the reuse-cast kernel is unavailable.
    """
    T, G, R = context_fp8.shape
    _, D, _ = wv_q.shape
    acc = wv_gemm_acc(context_fp8, context_sf, wv_q, wv_sf)
    res_t = _buf(("res", G, T, D), (G, T, D), torch.bfloat16, context_fp8.device, zero=False)
    res_t.copy_(acc.transpose(0, 1))  # [T,G,D] -> [G,T,D] + fp32 -> bf16
    return mp31_gemm_musa.transpose01_cast_fp8_ue8m0_musa(res_t, out_q, out_sf)

def fold_wv_weight(wv_q: torch.Tensor, wv_sf: torch.Tensor) -> torch.Tensor:
    """Fold the per-32x32 fp32 weight scale into an fp8 weight copy (one time at init).

    ``wv_q`` is ``[G, D, R]`` fp8 e4m3 (uint8 view accepted); ``wv_sf`` is ``[G, D//32, R//32]``
    fp32 (value 2^k). Returns an fp8 e4m3 ``[G, D, R]`` tensor. Evidence: accuracy probe
    ``probe/r14_a2_3_foldacc.py`` -> cos >= 0.99999, relL2 ~3e-3, no saturation.
    """
    D_ = wv_q.shape[1]
    R_ = wv_q.shape[2]
    w_deq = wv_q.to(torch.float32) if wv_q.dtype != torch.uint8 else wv_q.view(torch.float8_e4m3fn).to(torch.float32)
    sf = wv_sf.to(torch.float32)
    if sf.ndim == 3:
        sf = sf.repeat_interleave(D_ // sf.shape[1], dim=1).repeat_interleave(R_ // sf.shape[2], dim=2)
    return (w_deq * sf).to(torch.float8_e4m3fn)


def fold_context_a(context_fp8: torch.Tensor, context_sf: torch.Tensor) -> torch.Tensor:
    """Fold the packed per-32 ue8m0 context scale into an fp8 activation copy.

    ``context_fp8``: ``[T, G, R]`` fp8 e4m3; ``context_sf``: ``[T, G, R//32//4]`` packed int32
    (4 ue8m0 codes per int32, little-endian). Returns fp8 e4m3 ``[T, G, R]``.
    """
    T, G_, R_ = context_fp8.shape
    sfi = context_sf.to(torch.int64)
    codes = torch.stack([sfi & 0xFF, (sfi >> 8) & 0xFF, (sfi >> 16) & 0xFF, (sfi >> 24) & 0xFF],
                        dim=-1).reshape(T, G_, R_ // 32)
    scale = torch.exp2((codes - 127).to(torch.float32)).repeat_interleave(32, dim=2)
    a = context_fp8.to(torch.float32) if context_fp8.dtype != torch.uint8 else context_fp8.view(torch.float8_e4m3fn).to(torch.float32)
    return (a * scale).to(torch.float8_e4m3fn)


@triton.jit
def _wv_tc_gemm_kernel(
    af_ptr, wf_ptr, acc_ptr, T_: tl.constexpr, G_: tl.constexpr, D_: tl.constexpr, R_: tl.constexpr,
    BLOCK_M_: tl.constexpr, BLOCK_N_: tl.constexpr, BLOCK_K_: tl.constexpr,
):
    """One fp8 tl.dot over the whole R for a (g, m-block, n-block) tile -> fp32 acc [G, T, D]."""
    g = tl.program_id(0)
    pm = tl.program_id(1)
    pn = tl.program_id(2)
    om = pm * BLOCK_M_ + tl.arange(0, BLOCK_M_)
    on = pn * BLOCK_N_ + tl.arange(0, BLOCK_N_)
    ok = tl.arange(0, BLOCK_K_)
    m_mask = om < T_
    acc = tl.zeros((BLOCK_M_, BLOCK_N_), dtype=tl.float32)
    # a is [T, G, R] (token-major), w is [G, D, R], acc is [G, T, D]; so a row om is token om.
    for kb in range(0, R_ // BLOCK_K_):
        kk = kb * BLOCK_K_ + ok
        a = tl.load(af_ptr + om[:, None] * G_ * R_ + g * R_ + kk[None, :], mask=m_mask[:, None], other=0.0)
        b = tl.load(wf_ptr + g * D_ * R_ + on[:, None] * R_ + kk[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(acc_ptr + g * T_ * D_ + om[:, None] * D_ + on[None, :], acc, mask=m_mask[:, None])


@triton.jit
def _fold_a_kernel(a_ptr, csf_ptr, af_ptr, T_, G_: tl.constexpr, R_: tl.constexpr,
                   CSFJ_: tl.constexpr, BLOCK_R_: tl.constexpr):
    """``af[t,g,r] = fp8(dec(a) * exp2(ue8m0_code - 127))``; one program per (t, g)."""
    pid = tl.program_id(0)
    t = pid // G_
    g = pid % G_
    offs = tl.arange(0, BLOCK_R_)
    for base in range(0, R_, BLOCK_R_):
        r = base + offs
        a = tl.load(a_ptr + (t * G_ + g) * R_ + r)
        kb = r // 32
        csf = tl.load(csf_ptr + (t * G_ + g) * CSFJ_ + (kb // 4))
        sub = kb % 4
        code = tl.where(sub == 0, csf & 0xFF, tl.where(sub == 1, (csf >> 8) & 0xFF,
                      tl.where(sub == 2, (csf >> 16) & 0xFF, (csf >> 24) & 0xFF)))
        asf = tl.math.exp2(code.to(tl.float32) - 127.0)
        v = _e4m3_dec(a) * asf
        tl.store(af_ptr + (t * G_ + g) * R_ + r, v.to(tl.float8e4nv))


_TC_BLOCK_M = 64
_TC_BLOCK_N = 64
_TC_BLOCK_K = 128
_TC_NUM_WARPS = 4


def wv_fp8_einsum_tc_folded(context_fp8: torch.Tensor, context_sf: torch.Tensor,
                            wv_folded: torch.Tensor, out_q: torch.Tensor, out_sf: torch.Tensor) -> bool:
    """Pure-fp8 tensor-core wv ein sum. ``wv_folded`` is the pre-folded fp8 weight
    ``[G, D, R]`` (weight scale already folded at init; see ``fold_wv_weight``). Folds the
    context scale into a fp8 activation copy, runs one fp8 ``tl.dot`` per tile, casts the fp32
    accumulator to bf16 in ``[G, T, D]`` and re-quantizes via the production
    ``transpose01_cast_fp8_ue8m0_musa``. Returns False if the reuse-cast kernel is unavailable.
    """
    T, G, R = context_fp8.shape
    D = int(wv_folded.shape[1])
    CSFJ = int(context_sf.shape[2])
    af = _buf(("af", T, G, R), (T, G, R), torch.float8_e4m3fn, context_fp8.device, zero=False)
    _fold_a_kernel[(T * G,)](context_fp8.view(torch.uint8), context_sf, af, T,
                             G_=G, R_=R, CSFJ_=CSFJ, BLOCK_R_=256, num_warps=4)
    acc = _buf(("tc_acc", G, T, D), (G, T, D), torch.float32, context_fp8.device, zero=False)
    grid = (G, (T + _TC_BLOCK_M - 1) // _TC_BLOCK_M, D // _TC_BLOCK_N)
    _wv_tc_gemm_kernel[grid](af, wv_folded, acc, T_=T, G_=G, D_=D, R_=R,
                             BLOCK_M_=_TC_BLOCK_M, BLOCK_N_=_TC_BLOCK_N, BLOCK_K_=_TC_BLOCK_K,
                             num_warps=_TC_NUM_WARPS)
    res_t = _buf(("tc_res", G, T, D), (G, T, D), torch.bfloat16, context_fp8.device, zero=False)
    res_t.copy_(acc)
    return mp31_gemm_musa.transpose01_cast_fp8_ue8m0_musa(res_t, out_q, out_sf)
