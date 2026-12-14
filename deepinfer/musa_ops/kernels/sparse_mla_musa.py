# SPDX-License-Identifier: Apache-2.0
"""MUSA Triton kernel for sparse MLA prefill attention (adapted from xiaotu-sglang J364).

Computes online-softmax sparse attention over ``indices [total_q, topk]`` pointing into
``kv_2d [total_k, head_dim]`` BF16 rows using ``tl.dot`` BF16 tensor cores, keeping
``num_stages=1`` (MUSA Triton constraint <= 2).
"""
from __future__ import annotations

from typing import Callable

import torch
import triton
import triton.language as tl


@triton.jit
def _sparse_mla_fwd_fused_kernel(
    q_ptr,
    kv_ptr,
    idx_ptr,
    lens_ptr,
    sink_ptr,
    max_ptr,
    lse_ptr,
    out_ptr,
    stride_q_t,
    stride_q_h,
    stride_q_d,
    stride_kv_t,
    stride_kv_d,
    stride_idx_t,
    stride_idx_c,
    stride_st_t,
    stride_st_h,
    stride_o_t,
    stride_o_h,
    stride_o_d,
    total_k,
    num_heads,
    HEAD_DIM: tl.constexpr,
    DV: tl.constexpr,
    NUM_CAND,
    HAS_LENS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    scale: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    hoffs = hb * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    doffs = tl.arange(0, BLOCK_D)
    hmask = hoffs < num_heads
    dmask = doffs < HEAD_DIM

    qb = tl.load(
        q_ptr + t * stride_q_t + hoffs[:, None] * stride_q_h + doffs[None, :] * stride_q_d,
        mask=hmask[:, None] & dmask[None, :],
        other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full((HEAD_BLOCK,), float("-inf"), tl.float32)
    l_i = tl.zeros((HEAD_BLOCK,), tl.float32)
    acc = tl.zeros((HEAD_BLOCK, BLOCK_D), tl.float32)

    if HAS_LENS:
        n_eff = tl.minimum(tl.load(lens_ptr + t).to(tl.int32), NUM_CAND)
    else:
        n_eff = NUM_CAND

    for n0 in range(0, n_eff, BLOCK_N):
        noffs = n0 + tl.arange(0, BLOCK_N)
        nmask = noffs < n_eff
        kidx = tl.load(idx_ptr + t * stride_idx_t + noffs * stride_idx_c, mask=nmask, other=-1)
        vmask = (kidx >= 0) & (kidx < total_k) & nmask
        safe_k = tl.where(vmask, kidx, 0).to(tl.int64)
        kb = tl.load(
            kv_ptr + safe_k[:, None] * stride_kv_t + doffs[None, :] * stride_kv_d,
            mask=vmask[:, None] & dmask[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        s = tl.dot(qb, tl.trans(kb)) * scale
        s = tl.where(vmask[None, :], s, float("-inf"))
        blk_max = tl.max(s, axis=1)
        has_valid = blk_max > float("-inf")
        m_new = tl.where(has_valid, tl.maximum(m_i, blk_max), m_i)
        safe_m = tl.where(m_new > float("-inf"), m_new, 0.0)
        p = tl.where(vmask[None, :], tl.exp(s - safe_m[:, None]), 0.0)
        alpha = tl.where((m_i > float("-inf")) & (m_new > float("-inf")), tl.exp(m_i - safe_m), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kb)
        m_i = m_new

    if HAS_SINK:
        sink = tl.load(sink_ptr + hoffs, mask=hmask, other=0.0).to(tl.float32)
        m_fin = tl.maximum(m_i, sink)
        alpha_f = tl.where(m_i > float("-inf"), tl.exp(m_i - m_fin), 0.0)
        denom = l_i * alpha_f + tl.exp(sink - m_fin)
        out_val = acc * (alpha_f / denom)[:, None]
        max_out = m_fin
        lse_out = m_fin + tl.log(denom)
    else:
        empty = (l_i <= 0.0) | (m_i <= float("-inf"))
        denom = tl.where(empty, 1.0, l_i)
        out_val = tl.where(empty[:, None], 0.0, acc / denom[:, None])
        max_out = m_i
        lse_out = tl.where(empty, float("-inf"), m_i + tl.log(denom))

    tl.store(max_ptr + t * stride_st_t + hoffs * stride_st_h, max_out, mask=hmask)
    tl.store(lse_ptr + t * stride_st_t + hoffs * stride_st_h, lse_out, mask=hmask)
    omask = hmask[:, None] & (doffs[None, :] < DV)
    tl.store(
        out_ptr + t * stride_o_t + hoffs[:, None] * stride_o_h + doffs[None, :] * stride_o_d,
        out_val.to(tl.bfloat16),
        mask=omask,
    )


@triton.jit
def _sparse_mla_fwd_kernel(
    q_ptr,
    kv_ptr,
    idx_ptr,
    lens_ptr,
    max_ptr,
    l_ptr,
    acc_ptr,
    stride_q_t,
    stride_q_h,
    stride_q_d,
    stride_kv_t,
    stride_kv_d,
    stride_idx_t,
    stride_idx_c,
    stride_st_t,
    stride_st_h,
    stride_acc_t,
    stride_acc_h,
    stride_acc_d,
    total_k,
    num_heads,
    HEAD_DIM: tl.constexpr,
    NUM_CAND,
    HAS_LENS: tl.constexpr,
    scale: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    hoffs = hb * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    doffs = tl.arange(0, BLOCK_D)
    hmask = hoffs < num_heads
    dmask = doffs < HEAD_DIM

    qb = tl.load(
        q_ptr + t * stride_q_t + hoffs[:, None] * stride_q_h + doffs[None, :] * stride_q_d,
        mask=hmask[:, None] & dmask[None, :],
        other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full((HEAD_BLOCK,), float("-inf"), tl.float32)
    l_i = tl.zeros((HEAD_BLOCK,), tl.float32)
    acc = tl.zeros((HEAD_BLOCK, BLOCK_D), tl.float32)

    if HAS_LENS:
        n_eff = tl.minimum(tl.load(lens_ptr + t).to(tl.int32), NUM_CAND)
    else:
        n_eff = NUM_CAND

    for n0 in range(0, n_eff, BLOCK_N):
        noffs = n0 + tl.arange(0, BLOCK_N)
        nmask = noffs < n_eff
        kidx = tl.load(idx_ptr + t * stride_idx_t + noffs * stride_idx_c, mask=nmask, other=-1)
        vmask = (kidx >= 0) & (kidx < total_k) & nmask
        safe_k = tl.where(vmask, kidx, 0).to(tl.int64)
        kb = tl.load(
            kv_ptr + safe_k[:, None] * stride_kv_t + doffs[None, :] * stride_kv_d,
            mask=vmask[:, None] & dmask[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        s = tl.dot(qb, tl.trans(kb)) * scale
        s = tl.where(vmask[None, :], s, float("-inf"))
        blk_max = tl.max(s, axis=1)
        has_valid = blk_max > float("-inf")
        m_new = tl.where(has_valid, tl.maximum(m_i, blk_max), m_i)
        safe_m = tl.where(m_new > float("-inf"), m_new, 0.0)
        p = tl.where(vmask[None, :], tl.exp(s - safe_m[:, None]), 0.0)
        alpha = tl.where((m_i > float("-inf")) & (m_new > float("-inf")), tl.exp(m_i - safe_m), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kb)
        m_i = m_new

    tl.store(max_ptr + t * stride_st_t + hoffs * stride_st_h, m_i, mask=hmask)
    tl.store(l_ptr + t * stride_st_t + hoffs * stride_st_h, l_i, mask=hmask)
    tl.store(
        acc_ptr + t * stride_acc_t + hoffs[:, None] * stride_acc_h + doffs[None, :] * stride_acc_d,
        acc,
        mask=hmask[:, None] & dmask[None, :],
    )


def flash_mla_sparse_fwd_triton(
    query: torch.Tensor,
    kv_2d_bf16: torch.Tensor,
    indices_2d: torch.Tensor,
    sm_scale: float,
    dv: int,
    *,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    finalize_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused Triton sparse MLA forward on MUSA (``H_kv == 1``, ``head_dim <= 512``)."""
    total_q, num_heads, head_dim = query.shape
    num_cand = int(indices_2d.shape[-1])
    if total_q == 0:
        return (
            torch.empty((0, num_heads, dv), dtype=query.dtype, device=query.device),
            torch.empty((0, num_heads), dtype=torch.float32, device=query.device),
            torch.empty((0, num_heads), dtype=torch.float32, device=query.device),
        )

    m = torch.full((total_q, num_heads), float("-inf"), dtype=torch.float32, device=query.device)
    l = torch.zeros((total_q, num_heads), dtype=torch.float32, device=query.device)
    if num_cand == 0:
        acc_dv = torch.zeros((total_q, num_heads, dv), dtype=torch.float32, device=query.device)
        return finalize_fn(m, l, acc_dv, m, attn_sink, num_heads, query.dtype)

    q_bf16 = query.to(torch.bfloat16) if query.dtype != torch.bfloat16 else query
    idx = indices_2d.contiguous()
    lens = topk_length.contiguous() if topk_length is not None else m
    head_block = min(64, max(1, triton.next_power_of_2(num_heads)))
    block_n = 32 if head_block >= 32 else 64
    num_warps = 8 if head_block >= 32 else 4
    grid = (total_q, triton.cdiv(num_heads, head_block))
    if query.dtype == torch.bfloat16 and dv <= head_dim:
        out = torch.empty((total_q, num_heads, dv), dtype=torch.bfloat16, device=query.device)
        lse = torch.empty((total_q, num_heads), dtype=torch.float32, device=query.device)
        sink_t = (
            attn_sink.to(device=query.device, dtype=torch.float32).contiguous()
            if attn_sink is not None
            else m
        )
        with torch.musa.device(query.device):
            _sparse_mla_fwd_fused_kernel[grid](
                q_bf16,
                kv_2d_bf16,
                idx,
                lens,
                sink_t,
                m,
                lse,
                out,
                q_bf16.stride(0),
                q_bf16.stride(1),
                q_bf16.stride(2),
                kv_2d_bf16.stride(0),
                kv_2d_bf16.stride(1),
                idx.stride(0),
                idx.stride(1),
                m.stride(0),
                m.stride(1),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                kv_2d_bf16.shape[0],
                num_heads,
                head_dim,
                dv,
                num_cand,
                HAS_LENS=(topk_length is not None),
                HAS_SINK=(attn_sink is not None),
                scale=float(sm_scale),
                HEAD_BLOCK=head_block,
                BLOCK_D=triton.next_power_of_2(head_dim),
                BLOCK_N=block_n,
                num_warps=num_warps,
                num_stages=1,
            )
        return out, m, lse

    acc = torch.empty((total_q, num_heads, head_dim), dtype=torch.float32, device=query.device)
    with torch.musa.device(query.device):
        _sparse_mla_fwd_kernel[grid](
            q_bf16,
            kv_2d_bf16,
            idx,
            lens,
            m,
            l,
            acc,
            q_bf16.stride(0),
            q_bf16.stride(1),
            q_bf16.stride(2),
            kv_2d_bf16.stride(0),
            kv_2d_bf16.stride(1),
            idx.stride(0),
            idx.stride(1),
            m.stride(0),
            m.stride(1),
            acc.stride(0),
            acc.stride(1),
            acc.stride(2),
            kv_2d_bf16.shape[0],
            num_heads,
            head_dim,
            num_cand,
            HAS_LENS=(topk_length is not None),
            scale=float(sm_scale),
            HEAD_BLOCK=head_block,
            BLOCK_D=triton.next_power_of_2(head_dim),
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=1,
        )
    return finalize_fn(m, l, acc[..., :dv], m, attn_sink, num_heads, query.dtype)
