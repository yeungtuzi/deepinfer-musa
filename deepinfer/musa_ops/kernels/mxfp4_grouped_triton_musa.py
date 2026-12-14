# SPDX-License-Identifier: Apache-2.0
"""Fused Triton MXFP4 grouped GEMM for MUSA prefill (adapted from xiaotu-sglang qfnmx_fused_moe)."""

import os

import torch
import triton
import triton.language as tl

GKS = tl.constexpr(32)


@triton.jit
def _e2m1_nibble(nib):
    nib = nib.to(tl.int32)
    sign = (nib >> 3) & 1
    ex = (nib >> 1) & 3
    man = nib & 1
    val_n = tl.math.exp2(ex.to(tl.float32) - 1.0) * (1.0 + 0.5 * man.to(tl.float32))
    val_s = 0.5 * man.to(tl.float32)
    val = tl.where(ex == 0, val_s, val_n)
    return tl.where(sign == 1, -val, val)


@triton.jit
def _m_grouped_mxfp4_i32sf_kernel(
    a_ptr,
    a_stride_m,
    bq_ptr,
    bq_stride_e,
    bq_stride_n,
    bsf_ptr,
    bsf_stride_e,
    bsf_stride_n,
    bsf_stride_k,
    psum_ptr,
    d_ptr,
    d_stride_m,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_n = tl.program_id(1)

    base = tl.where(pid_e > 0, tl.load(psum_ptr + pid_e - 1, mask=pid_e > 0, other=0), 0)
    end = tl.load(psum_ptr + pid_e)
    if end <= base:
        return

    n = pid_n * BN + tl.arange(0, BN)
    nmask = n < N
    w_off = pid_e.to(tl.int64) * bq_stride_e
    s_off = pid_e.to(tl.int64) * bsf_stride_e
    sf_row_off = s_off + n.to(tl.int64) * bsf_stride_n

    mt = 0
    while mt * BM < (end - base):
        g_rows = base + mt * BM + tl.arange(0, BM)
        rmask = g_rows < end
        acc = tl.zeros((BM, BN), dtype=tl.float32)

        for kk in tl.range(0, K, BK, num_stages=1):
            a = tl.load(
                a_ptr + g_rows[:, None] * a_stride_m + (kk + tl.arange(0, BK))[None, :],
                mask=rmask[:, None],
                other=0.0,
            )
            a_e, a_o = tl.split(tl.reshape(a, (BM, BK // 2, 2)))

            bro = tl.load(
                bq_ptr + w_off + n[:, None] * bq_stride_n + ((kk >> 1) + tl.arange(0, BK // 2))[None, :],
                mask=nmask[:, None],
                other=0,
            )
            w_lo = _e2m1_nibble(bro & 0x0F)
            w_hi = _e2m1_nibble((bro >> 4) & 0x0F)

            # One int32 scale word holds 4 consecutive ue8m0 bytes (4 * 32 = 128 K elements).
            # BK == 64 spans 2 groups (bytes 0,1 if (kk & 64)==0 else bytes 2,3).
            w_k = kk >> 7
            sh_lo = ((kk >> 5) & 3) * 8
            sc_word = tl.load(
                bsf_ptr + sf_row_off + w_k * bsf_stride_k,
                mask=nmask,
                other=0x7F7F7F7F,
            ).to(tl.uint32)
            sh = tl.where(tl.arange(0, 32) < 16, sh_lo, sh_lo + 8)
            sc = (sc_word[:, None] >> sh[None, :]) & 0xFF
            sc_h = tl.exp2(sc.to(tl.float32) - 127.0)
            b_lo = tl.trans((w_lo * sc_h).to(tl.bfloat16))
            b_hi = tl.trans((w_hi * sc_h).to(tl.bfloat16))
            acc = tl.dot(a_e.to(tl.bfloat16), b_lo, acc)
            acc = tl.dot(a_o.to(tl.bfloat16), b_hi, acc)

        tl.store(
            d_ptr + g_rows[:, None] * d_stride_m + n[None, :],
            acc.to(tl.bfloat16),
            mask=rmask[:, None] & nmask[None, :],
        )
        mt += 1


def m_grouped_mxfp4_gemm_triton(
    a_bf16: torch.Tensor,
    bq: torch.Tensor,
    b_sf: torch.Tensor,
    m_indices: torch.Tensor,
    d: torch.Tensor,
    bm: int = 64,
    bn: int = 64,
) -> bool:
    """Run fused Triton MXFP4 grouped GEMM directly on column/row-major ``int32`` scales."""
    if os.environ.get("DEEPINFER_MUSA_TRITON_GROUPED_FP4", "0") != "1":
        return False
    if a_bf16.device.type != "musa" or a_bf16.dtype != torch.bfloat16 or d.dtype != torch.bfloat16:
        return False
    if bq.ndim != 3 or b_sf.ndim != 3 or m_indices.ndim != 1 or m_indices.dtype != torch.int32:
        return False
    M, K = int(a_bf16.shape[0]), int(a_bf16.shape[1])
    E, N, half_k = int(bq.shape[0]), int(bq.shape[1]), int(bq.shape[2])
    if M == 0 or N == 0 or E == 0:
        return True
    if half_k * 2 != K or (K % 128) != 0 or int(d.shape[0]) != M or int(d.shape[1]) != N or int(m_indices.shape[0]) < E:
        return False
    if b_sf.dtype != torch.int32 or int(b_sf.shape[0]) != E or int(b_sf.shape[1]) != N or int(b_sf.shape[2]) < K // 128:
        return False

    a_c = a_bf16 if a_bf16.stride(1) == 1 else a_bf16.contiguous()
    if d.stride(1) != 1:
        return False
    bqb = bq.view(torch.uint8)
    if bqb.stride(2) != 1:
        return False
    ps = m_indices.contiguous()

    with torch.musa.device(a_c.device):
        _m_grouped_mxfp4_i32sf_kernel[(E, triton.cdiv(N, bn))](
            a_c,
            a_c.stride(0),
            bqb,
            bqb.stride(0),
            bqb.stride(1),
            b_sf,
            b_sf.stride(0),
            b_sf.stride(1),
            b_sf.stride(2),
            ps,
            d,
            d.stride(0),
            N,
            K,
            BM=bm,
            BN=bn,
            BK=64,
            num_warps=4,
            num_stages=1,
        )
    return True
