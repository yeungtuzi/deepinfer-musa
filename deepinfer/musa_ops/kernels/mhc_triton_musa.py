# SPDX-License-Identifier: Apache-2.0
"""MUSA Triton kernels for Hyper-Connections (HC/mHC) hot operators."""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


def _fast_mhc_enabled() -> bool:
    return os.environ.get("DEEPINFER_MUSA_FAST_MHC", "1") != "0"


@triton.jit
def _hc_prenorm_gemm_kernel(
    a_ptr,
    b_ptr,
    out_mul_ptr,
    sqr_sum_ptr,
    K,
    N,
    stride_at,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_os,
    stride_ot,
    stride_on,
    stride_ss,
    stride_st,
    N_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_s = tl.program_id(1)

    k_start = (pid_s * K) // N_SPLITS
    k_end = ((pid_s + 1) * K) // N_SPLITS

    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    mul_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    sq_acc = 0.0

    k_base = k_start
    while k_base < k_end:
        k_offs = k_base + tl.arange(0, BLOCK_K)
        k_mask = k_offs < k_end
        a_vec = tl.load(a_ptr + pid_t * stride_at + k_offs * stride_ak, mask=k_mask, other=0.0).to(tl.float32)
        sq_acc += tl.sum(a_vec * a_vec, axis=0)
        b_blk = tl.load(
            b_ptr + n_offs[:, None] * stride_bn + k_offs[None, :] * stride_bk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        mul_acc += tl.sum(b_blk * a_vec[None, :], axis=1)
        k_base += BLOCK_K

    tl.store(
        out_mul_ptr + pid_s * stride_os + pid_t * stride_ot + n_offs * stride_on,
        mul_acc,
        mask=n_mask,
    )
    tl.store(sqr_sum_ptr + pid_s * stride_ss + pid_t * stride_st, sq_acc)


def _split_bf16x2_weight(fn: torch.Tensor) -> torch.Tensor:
    ff = fn if fn.dtype == torch.float32 else fn.float()
    w_hi = ff.bfloat16()
    w_lo = (ff - w_hi.float()).bfloat16()
    return torch.cat([w_hi, w_lo], dim=0)


def tf32_hc_prenorm_gemm_musa(
    a: torch.Tensor,
    b: torch.Tensor,
    out_mul: torch.Tensor,
    sqr_sum: torch.Tensor,
    n_splits: int = 1,
) -> None:
    """Compute prenorm HC projection ``a @ b.T`` and ``(a*a).sum(-1)`` without 16-way Python loops."""
    T, K = int(a.shape[0]), int(a.shape[1])
    N = int(b.shape[0])
    if T == 0:
        return

    splits = max(1, int(n_splits))
    if (
        _fast_mhc_enabled()
        and a.device.type == "musa"
        and b.device.type == "musa"
        and out_mul.dtype == torch.float32
        and sqr_sum.dtype == torch.float32
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        if T <= 64 and N <= 32 and mp31_gemm_musa.hc_prenorm_gemm_musa(a, b, out_mul, sqr_sum, splits, compute_mul=True):
            return
        if T > 64 and a.dtype == torch.bfloat16 and b.dtype in (torch.float32, torch.bfloat16):
            sq_target = sqr_sum if splits == 1 else sqr_sum[0]
            if mp31_gemm_musa.hc_prenorm_gemm_musa(a, b, out_mul, sq_target, 1, compute_mul=False):
                w_cat = _split_bf16x2_weight(b)
                y2 = torch.matmul(a, w_cat.t())
                mul_full = y2[:, :N].float() + y2[:, N:].float()
                if splits == 1:
                    out_mul.copy_(mul_full)
                else:
                    out_mul[0].copy_(mul_full)
                    out_mul[1:].zero_()
                    sqr_sum[1:].zero_()
                return
        if T <= 256 and N <= 64 and splits <= 32:
            block_n = max(16, triton.next_power_of_2(N))
            block_k = 128
            if out_mul.ndim == 2:
                stride_os, stride_ot, stride_on = 0, out_mul.stride(0), out_mul.stride(1)
            else:
                stride_os, stride_ot, stride_on = out_mul.stride(0), out_mul.stride(1), out_mul.stride(2)
            if sqr_sum.ndim == 1:
                stride_ss, stride_st = 0, sqr_sum.stride(0)
            else:
                stride_ss, stride_st = sqr_sum.stride(0), sqr_sum.stride(1)
            with torch.musa.device(a.device):
                _hc_prenorm_gemm_kernel[(T, splits)](
                    a,
                    b,
                    out_mul,
                    sqr_sum,
                    K,
                    N,
                    a.stride(0),
                    a.stride(1),
                    b.stride(0),
                    b.stride(1),
                    stride_os,
                    stride_ot,
                    stride_on,
                    stride_ss,
                    stride_st,
                    N_SPLITS=splits,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                    num_warps=4,
                    num_stages=1,
                )
            return

    af = a if a.dtype == torch.float32 else a.float()
    bf = b if b.dtype == torch.float32 else b.float()
    if not _fast_mhc_enabled() and splits > 1:
        for s, (ac, bc) in enumerate(zip(torch.tensor_split(af, splits, dim=-1), torch.tensor_split(bf, splits, dim=-1))):
            out_mul[s].copy_(torch.matmul(ac, bc.t()))
            sqr_sum[s].copy_((ac * ac).sum(dim=-1))
        return
    mul_full = torch.matmul(af, bf.t())
    sq_full = (af * af).sum(dim=-1)
    if splits == 1:
        out_mul.copy_(mul_full)
        sqr_sum.copy_(sq_full)
    else:
        out_mul[0].copy_(mul_full)
        if splits > 1:
            out_mul[1:].zero_()
        sqr_sum[0].copy_(sq_full)
        if splits > 1:
            sqr_sum[1:].zero_()


@triton.jit
def _sinkhorn_kernel(
    x_ptr,
    out_ptr,
    eps,
    repeat,
    M: tl.constexpr,
    REPEAT_CONST: tl.constexpr,
    OUT_IS_BF16: tl.constexpr,
    OUT_IS_FP16: tl.constexpr,
):
    pid = tl.program_id(0)
    r = tl.arange(0, M)[:, None]
    c = tl.arange(0, M)[None, :]
    offs = pid * (M * M) + r * M + c

    y = tl.load(x_ptr + offs).to(tl.float32)
    row_max = tl.max(y, axis=1)[:, None]
    y = tl.exp(y - row_max)
    y = y / tl.sum(y, axis=1)[:, None] + eps
    y = y / (tl.sum(y, axis=0)[None, :] + eps)

    if REPEAT_CONST > 0:
        for _ in range(REPEAT_CONST - 1):
            y = y / (tl.sum(y, axis=1)[:, None] + eps)
            y = y / (tl.sum(y, axis=0)[None, :] + eps)
    else:
        for _ in range(repeat - 1):
            y = y / (tl.sum(y, axis=1)[:, None] + eps)
            y = y / (tl.sum(y, axis=0)[None, :] + eps)

    if OUT_IS_BF16:
        y = y.to(tl.bfloat16)
    elif OUT_IS_FP16:
        y = y.to(tl.float16)
    tl.store(out_ptr + offs, y)


def mhc_sinkhorn_triton(
    x: torch.Tensor,
    out: torch.Tensor,
    repeat: int,
    eps: float,
) -> bool:
    """Run register-resident Sinkhorn normalization on MUSA; returns False if fallback is needed."""
    if not _fast_mhc_enabled():
        return False
    if x.device.type != "musa" or out.device.type != "musa":
        return False
    if x.ndim != 3 or x.shape[1] != x.shape[2]:
        return False
    M = int(x.shape[1])
    rep = int(repeat)
    if M not in (2, 4, 8, 16) or rep < 1:
        return False
    N = int(x.shape[0])
    if N == 0:
        return True
    if out.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False

    xc = x.contiguous()
    direct_out = out.is_contiguous() and out.shape == xc.shape
    out_buf = out if direct_out else torch.empty(xc.shape, dtype=out.dtype, device=out.device)
    with torch.musa.device(xc.device):
        _sinkhorn_kernel[(N,)](
            xc,
            out_buf,
            float(eps),
            rep,
            M=M,
            REPEAT_CONST=rep if rep <= 32 else 0,
            OUT_IS_BF16=(out.dtype == torch.bfloat16),
            OUT_IS_FP16=(out.dtype == torch.float16),
            num_warps=1,
            num_stages=1,
        )
    if not direct_out:
        out.copy_(out_buf)
    return True


@triton.jit
def _reduce_partials_rmsnorm_kernel(
    mul_spl_ptr,
    sq_spl_ptr,
    out_mul_ptr,
    out_sq_ptr,
    out_ptr,
    stride_ms_s,
    stride_ms_t,
    stride_ms_n,
    stride_ss_s,
    stride_ss_t,
    stride_om_t,
    stride_om_n,
    stride_osq_t,
    stride_o_t,
    stride_o_n,
    N,
    rms_group_size,
    rms_eps,
    N_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_t = tl.program_id(0)
    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    mul_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    sq_acc = 0.0
    for s in range(N_SPLITS):
        sq_acc += tl.load(sq_spl_ptr + s * stride_ss_s + pid_t * stride_ss_t).to(tl.float32)
        mul_acc += tl.load(
            mul_spl_ptr + s * stride_ms_s + pid_t * stride_ms_t + n_offs * stride_ms_n,
            mask=n_mask,
            other=0.0,
        ).to(tl.float32)

    rstd = tl.rsqrt(sq_acc / rms_group_size + rms_eps)
    tl.store(out_sq_ptr + pid_t * stride_osq_t, sq_acc)
    tl.store(out_mul_ptr + pid_t * stride_om_t + n_offs * stride_om_n, mul_acc, mask=n_mask)
    tl.store(out_ptr + pid_t * stride_o_t + n_offs * stride_o_n, mul_acc * rstd, mask=n_mask)


def mhc_reduce_partials_and_rmsnorm_triton(
    out_mul_splitted: torch.Tensor,
    sqrsum_splitted: torch.Tensor,
    out_mul: torch.Tensor,
    sqrsum: torch.Tensor,
    out: torch.Tensor,
    rms_group_size: int,
    rms_eps: float,
    n_splits: int,
) -> bool:
    """Single-kernel partial reduction + rsqrt scale for common [splits, T, 1, N] HC tensors."""
    if not _fast_mhc_enabled():
        return False
    if out.device.type != "musa" or out.dtype != torch.float32:
        return False
    if n_splits < 1 or n_splits > 32 or out.ndim != 2:
        return False
    T, N = int(out.shape[0]), int(out.shape[1])
    if T == 0:
        return True
    if N > 64 or out_mul_splitted.shape[0] < n_splits or sqrsum_splitted.shape[0] < n_splits:
        return False
    if out_mul_splitted.shape[1] != T or out_mul_splitted.shape[-1] != N:
        return False
    if out_mul_splitted.ndim == 4 and out_mul_splitted.shape[2] == 1 and sqrsum_splitted.ndim == 3 and sqrsum_splitted.shape[2] == 1 and out_mul.ndim == 3 and out_mul.shape[1] == 1 and sqrsum.ndim == 2 and sqrsum.shape[1] == 1:
        ms_s, ms_t, ms_n = out_mul_splitted.stride(0), out_mul_splitted.stride(1), out_mul_splitted.stride(3)
        ss_s, ss_t = sqrsum_splitted.stride(0), sqrsum_splitted.stride(1)
        om_t, om_n = out_mul.stride(0), out_mul.stride(2)
        osq_t = sqrsum.stride(0)
    elif out_mul_splitted.ndim == 3 and sqrsum_splitted.ndim == 2 and out_mul.ndim == 2 and sqrsum.ndim == 1:
        ms_s, ms_t, ms_n = out_mul_splitted.stride(0), out_mul_splitted.stride(1), out_mul_splitted.stride(2)
        ss_s, ss_t = sqrsum_splitted.stride(0), sqrsum_splitted.stride(1)
        om_t, om_n = out_mul.stride(0), out_mul.stride(1)
        osq_t = sqrsum.stride(0)
    else:
        return False

    block_n = max(16, triton.next_power_of_2(N))
    with torch.musa.device(out.device):
        _reduce_partials_rmsnorm_kernel[(T,)](
            out_mul_splitted,
            sqrsum_splitted,
            out_mul,
            sqrsum,
            out,
            ms_s,
            ms_t,
            ms_n,
            ss_s,
            ss_t,
            om_t,
            om_n,
            osq_t,
            out.stride(0),
            out.stride(1),
            N,
            float(rms_group_size),
            float(rms_eps),
            N_SPLITS=int(n_splits),
            BLOCK_N=block_n,
            num_warps=1,
            num_stages=1,
        )
    return True


@triton.jit
def _pre_split_mixes_kernel(
    inp_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    stride_it,
    stride_ic,
    stride_pre_t,
    stride_pre_c,
    stride_post_t,
    stride_post_c,
    stride_comb_t,
    stride_comb_c,
    post_mult_value,
    pre_eps,
    M: tl.constexpr,
    M2: tl.constexpr,
):
    pid_t = tl.program_id(0)
    sc0 = tl.load(scale_ptr + 0).to(tl.float32)
    sc1 = tl.load(scale_ptr + 1).to(tl.float32)
    sc2 = tl.load(scale_ptr + 2).to(tl.float32)

    m_offs = tl.arange(0, M)
    in_pre = tl.load(inp_ptr + pid_t * stride_it + m_offs * stride_ic).to(tl.float32)
    b_pre = tl.load(base_ptr + m_offs).to(tl.float32)
    pre_v = tl.sigmoid(in_pre * sc0 + b_pre) + pre_eps
    tl.store(pre_ptr + pid_t * stride_pre_t + m_offs * stride_pre_c, pre_v)

    in_post = tl.load(inp_ptr + pid_t * stride_it + (M + m_offs) * stride_ic).to(tl.float32)
    b_post = tl.load(base_ptr + M + m_offs).to(tl.float32)
    post_v = tl.sigmoid(in_post * sc1 + b_post) * post_mult_value
    tl.store(post_ptr + pid_t * stride_post_t + m_offs * stride_post_c, post_v)

    c_offs = tl.arange(0, M2)
    in_comb = tl.load(inp_ptr + pid_t * stride_it + (2 * M + c_offs) * stride_ic).to(tl.float32)
    b_comb = tl.load(base_ptr + 2 * M + c_offs).to(tl.float32)
    comb_v = in_comb * sc2 + b_comb
    tl.store(comb_ptr + pid_t * stride_comb_t + c_offs * stride_comb_c, comb_v)


def mhc_pre_split_mixes_triton(
    input_mixes: torch.Tensor,
    mhc_scale: torch.Tensor,
    mhc_base: torch.Tensor,
    pre_layer_mix: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    mhc_post_mult_value: float,
    mhc_pre_eps: float,
) -> bool:
    """Single-kernel split of pre/post/comb mixes for power-of-2 mhc_mult."""
    if not _fast_mhc_enabled():
        return False
    if input_mixes.device.type != "musa":
        return False
    T = int(input_mixes.shape[0])
    if T == 0:
        return True
    M = int(pre_layer_mix.shape[-1])
    if M not in (2, 4, 8):
        return False
    if pre_layer_mix.dtype != torch.float32 or post_layer_mix.dtype != torch.float32 or comb_res_mix.dtype != torch.float32:
        return False
    sc = mhc_scale.contiguous()
    bs = mhc_base.contiguous()
    with torch.musa.device(input_mixes.device):
        _pre_split_mixes_kernel[(T,)](
            input_mixes,
            sc,
            bs,
            pre_layer_mix,
            post_layer_mix,
            comb_res_mix,
            input_mixes.stride(0),
            input_mixes.stride(1),
            pre_layer_mix.stride(0),
            pre_layer_mix.stride(1),
            post_layer_mix.stride(0),
            post_layer_mix.stride(1),
            comb_res_mix.stride(0),
            comb_res_mix.stride(1),
            float(mhc_post_mult_value),
            float(mhc_pre_eps),
            M=M,
            M2=M * M,
            num_warps=1,
            num_stages=1,
        )
    return True
