# SPDX-License-Identifier: Apache-2.0
"""MUSA-side Triton GPU implementation of the four ``*_mqa_logits`` kernels."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl

_WORD = 32
_LUT_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _build_host_luts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e4m3 = np.empty(256, dtype=np.float32)
    for c in range(256):
        s, e, m = (-1.0 if (c & 0x80) else 1.0), (c >> 3) & 0xF, c & 7
        e4m3[c] = 0.0 if (c & 0x7F) == 0x7F else (s * (m / 8.0) * (2.0 ** -9) if e == 0 else s * (1.0 + m / 8.0) * (2.0 ** (e - 7)))
    e2m1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    ue8m0 = np.array([0x00400000] + [c << 23 for c in range(1, 255)] + [0x7F800000], dtype=np.uint32).view(np.float32)
    return e4m3, e2m1, ue8m0


_HOST_E4M3, _HOST_E2M1, _HOST_UE8M0 = _build_host_luts()


def _get_luts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = 0 if device.index is None else int(device.index)
    if idx not in _LUT_CACHE:
        _LUT_CACHE[idx] = tuple(torch.from_numpy(a).to(device) for a in (_HOST_E4M3, _HOST_E2M1, _HOST_UE8M0))
    return _LUT_CACHE[idx]


@triton.jit
def _dequant_2d_k(pay_ptr, sf_ptr, out_ptr, val_lut, sf_lut, rows, dim, pay_cols, s_r, s_c, sf_sr, sf_sc,
                  IS_FP4: tl.constexpr, HAS_SF: tl.constexpr, BLOCK_C: tl.constexpr):
    r = tl.program_id(0)
    if r >= rows:
        return
    c = tl.arange(0, BLOCK_C)
    m = c < pay_cols
    raw = tl.load(tl.cast(pay_ptr, tl.pointer_type(tl.uint8)) + r * s_r + c * s_c, mask=m, other=0).to(tl.int32)
    u8_sf = tl.cast(sf_ptr, tl.pointer_type(tl.uint8))
    if IS_FP4:
        v0, v1 = tl.load(val_lut + (raw & 0x0F), mask=m, other=0.0), tl.load(val_lut + ((raw >> 4) & 0x0F), mask=m, other=0.0)
        if HAS_SF:
            s = tl.load(sf_lut + tl.load(u8_sf + r * sf_sr + (c // 16) * sf_sc, mask=m, other=127).to(tl.int32), mask=m, other=1.0)
            v0, v1 = v0 * s, v1 * s
        tl.store(out_ptr + r * dim + c * 2, v0.to(tl.bfloat16), mask=(c * 2) < dim)
        tl.store(out_ptr + r * dim + c * 2 + 1, v1.to(tl.bfloat16), mask=(c * 2 + 1) < dim)
    else:
        v = tl.load(val_lut + raw, mask=m, other=0.0)
        if HAS_SF:
            v = v * tl.load(sf_lut + tl.load(u8_sf + r * sf_sr + (c // 32) * sf_sc, mask=m, other=127).to(tl.int32), mask=m, other=1.0)
        tl.store(out_ptr + r * dim + c, v.to(tl.bfloat16), mask=c < dim)


@triton.jit
def _dequant_paged_kv_k(kv_ptr, out_ptr, val_lut, sf_lut, n_blk, blk_size, dim, pay_cols, sf_col_off,
                        stride_blk, stride_tok, stride_c, IS_FP4: tl.constexpr, BLOCK_C: tl.constexpr):
    slot = tl.program_id(0)
    if slot >= n_blk * blk_size:
        return
    base = tl.cast(kv_ptr, tl.pointer_type(tl.uint8)) + (slot // blk_size) * stride_blk + (slot % blk_size) * stride_tok
    u8_sf, c = base + sf_col_off * stride_c, tl.arange(0, BLOCK_C)
    m = c < pay_cols
    raw = tl.load(base + c * stride_c, mask=m, other=0).to(tl.int32)
    if IS_FP4:
        s = tl.load(sf_lut + tl.load(u8_sf + (c // 16) * stride_c, mask=m, other=127).to(tl.int32), mask=m, other=1.0)
        v0, v1 = tl.load(val_lut + (raw & 0x0F), mask=m, other=0.0) * s, tl.load(val_lut + ((raw >> 4) & 0x0F), mask=m, other=0.0) * s
        tl.store(out_ptr + slot * dim + c * 2, v0.to(tl.bfloat16), mask=(c * 2) < dim)
        tl.store(out_ptr + slot * dim + c * 2 + 1, v1.to(tl.bfloat16), mask=(c * 2 + 1) < dim)
    else:
        s = tl.load(sf_lut + tl.load(u8_sf + (c // 32) * stride_c, mask=m, other=127).to(tl.int32), mask=m, other=1.0)
        tl.store(out_ptr + slot * dim + c, (tl.load(val_lut + raw, mask=m, other=0.0) * s).to(tl.bfloat16), mask=c < dim)


@triton.jit
def _mqa_score_dense_shared_k(q_ptr, k_ptr, w_ptr, ke_ptr, out_ptr, T, N, K, ks0, w_stride_t, ke_stride,
                              H: tl.constexpr, D: tl.constexpr, H_PAD: tl.constexpr, D_PAD: tl.constexpr,
                              BLOCK_T: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_t, pid_n = tl.program_id(0), tl.program_id(1)
    t_offs, n_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T), pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    d_offs, h_offs, th_offs = tl.arange(0, D_PAD), tl.arange(0, H_PAD), tl.arange(0, BLOCK_T * H_PAD)
    q_t, q_h = pid_t * BLOCK_T + (th_offs // H_PAD), th_offs % H_PAD
    q = tl.load(q_ptr + (q_t[:, None] * H + q_h[:, None]) * D + d_offs[None, :],
                mask=(q_t[:, None] < T) & (q_h[:, None] < H) & (d_offs[None, :] < D), other=0.0)
    k_idx = ks0 + n_offs
    k = tl.load(k_ptr + k_idx[:, None] * D + d_offs[None, :],
                mask=(n_offs[:, None] < N) & (k_idx[:, None] >= 0) & (k_idx[:, None] < K) & (d_offs[None, :] < D), other=0.0)
    acc = tl.reshape(tl.maximum(tl.dot(q, tl.trans(k), out_dtype=tl.float32), 0.0), (BLOCK_T, H_PAD, BLOCK_N))
    w = tl.load(w_ptr + t_offs[:, None] * w_stride_t + h_offs[None, :], mask=(t_offs[:, None] < T) & (h_offs[None, :] < H), other=0.0).to(tl.float32)
    res = tl.sum(acc * w[:, :, None], axis=1)
    ke = tl.load(ke_ptr + t_offs * ke_stride, mask=t_offs < T, other=0)
    valid = (n_offs[None, :] < (ke[:, None] - ks0)) & (k_idx[None, :] >= 0) & (k_idx[None, :] < K)
    res = tl.where(valid, res, -1.0e30)
    tl.store(out_ptr + t_offs[:, None] * N + n_offs[None, :], res.to(tl.bfloat16), mask=(t_offs[:, None] < T) & (n_offs[None, :] < N))


@triton.jit
def _mqa_score_indexed_k(q_ptr, k_ptr, w_ptr, idx_ptr, out_ptr, T, N, w_stride_t,
                         H: tl.constexpr, D: tl.constexpr, H_PAD: tl.constexpr, D_PAD: tl.constexpr, BLOCK_N: tl.constexpr):
    t, n_offs = tl.program_id(0), tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    h_offs, d_offs, n_m = tl.arange(0, H_PAD), tl.arange(0, D_PAD), n_offs < N
    idx = tl.load(idx_ptr + t * N + n_offs, mask=n_m, other=-1)
    valid_k = (idx >= 0) & n_m
    safe_idx = tl.where(valid_k, idx, 0)
    q = tl.load(q_ptr + (t * H + h_offs[:, None]) * D + d_offs[None, :], mask=(h_offs[:, None] < H) & (d_offs[None, :] < D), other=0.0)
    k = tl.load(k_ptr + safe_idx[:, None] * D + d_offs[None, :], mask=valid_k[:, None] & (d_offs[None, :] < D), other=0.0)
    acc = tl.maximum(tl.dot(q, tl.trans(k), out_dtype=tl.float32), 0.0)
    w = tl.load(w_ptr + t * w_stride_t + h_offs, mask=h_offs < H, other=0.0).to(tl.float32)
    res = tl.where(idx == -1, -1.0e30, tl.sum(acc * w[:, None], axis=0))
    tl.store(out_ptr + t * N + n_offs, res.to(tl.bfloat16), mask=n_m)


@triton.jit
def _build_dense_idx_k(ks_ptr, ke_ptr, idx_ptr, N, K, ks_s, ke_s, BLOCK_N: tl.constexpr):
    t, n_offs = tl.program_id(0), tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    ks, ke = tl.load(ks_ptr + t * ks_s), tl.load(ke_ptr + t * ke_s)
    pos = ks + n_offs
    tl.store(idx_ptr + t * N + n_offs, tl.where((n_offs < (ke - ks)) & (pos >= 0) & (pos < K), pos, -1), mask=n_offs < N)


@triton.jit
def _build_sparse_idx_k(cand_ptr, idx_ptr, N, K, nb, B, c_s0, c_s1, BLOCK_N: tl.constexpr):
    t, n_offs = tl.program_id(0), tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m = n_offs < N
    bid = tl.load(cand_ptr + t * c_s0 + (n_offs // B) * c_s1, mask=m & ((n_offs // B) < nb), other=-1)
    pos = bid * B + (n_offs % B)
    tl.store(idx_ptr + t * N + n_offs, tl.where((bid >= 0) & (pos >= 0) & (pos < K), pos, -1), mask=m)


@triton.jit
def _build_paged_idx_k(lens_ptr, bt_ptr, qidx_ptr, idx_ptr, N, blk_size, bt_rows, bt_cols, l_s, bt_s0, bt_s1,
                       HAS_QIDX: tl.constexpr, BLOCK_N: tl.constexpr):
    t, n_offs = tl.program_id(0), tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m, klen = n_offs < N, tl.load(lens_ptr + t * l_s)
    t_bt = tl.minimum(tl.maximum(tl.load(qidx_ptr + t) if HAS_QIDX else t, 0), bt_rows - 1)
    blk = n_offs // blk_size
    page = tl.load(bt_ptr + t_bt * bt_s0 + tl.minimum(blk, bt_cols - 1) * bt_s1, mask=m & (blk < bt_cols), other=-1)
    tl.store(idx_ptr + t * N + n_offs, tl.where(n_offs >= klen, -1, tl.where((page >= 0) & (blk < bt_cols), page * blk_size + (n_offs % blk_size), -2)), mask=m)


@triton.jit
def _build_paged_sparse_idx_k(cand_ptr, bt_ptr, idx_ptr, N, nb, B, blk_size, total_slots, bt_rows, bt_cols, c_s0, c_s1, bt_s0, bt_s1,
                              USE_BT: tl.constexpr, BLOCK_N: tl.constexpr):
    t, n_offs = tl.program_id(0), tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m = n_offs < N
    bid = tl.load(cand_ptr + t * c_s0 + (n_offs // B) * c_s1, mask=m & ((n_offs // B) < nb), other=-1)
    off = n_offs % B
    if USE_BT:
        pos = bid * B + off
        blk = pos // blk_size
        page = tl.load(bt_ptr + tl.minimum(t, bt_rows - 1) * bt_s0 + tl.minimum(blk, bt_cols - 1) * bt_s1, mask=m & (bid >= 0) & (blk < bt_cols), other=-1)
        slot = page * blk_size + (pos % blk_size)
        out = tl.where((bid < 0) | (pos < 0), -1, tl.where((page >= 0) & (blk < bt_cols) & (slot < total_slots), slot, -2))
    else:
        slot = bid + off
        out = tl.where((bid >= 0) & (slot >= 0) & (slot < total_slots), slot, -1)
    tl.store(idx_ptr + t * N + n_offs, out, mask=m)


def _split(x: Any) -> tuple[torch.Tensor, torch.Tensor | None]: return (x[0], x[1]) if isinstance(x, tuple) else (x, None)

def _infer_dim(q: Any, kv: Any = None, dim: int | None = None) -> int:
    if dim is not None: return int(dim)
    qq, qsf = _split(q)
    if qsf is not None: return int(qsf.shape[-1]) * _WORD
    if kv is not None and _split(kv)[1] is not None: return int(_split(kv)[1].shape[-1]) * _WORD
    return int(qq.shape[-1])

def _dequant_2d(pay: torch.Tensor, sf: torch.Tensor | None, dim: int) -> torch.Tensor:
    e4m3_lut, e2m1_lut, sf_lut = _get_luts(pay.device)
    p2 = pay.reshape(-1, pay.shape[-1])
    rows, stored = int(p2.shape[0]), int(p2.shape[1])
    out = torch.empty((rows, dim), dtype=torch.bfloat16, device=pay.device)
    if rows > 0:
        has_sf, s2 = sf is not None, (sf.reshape(-1, sf.shape[-1]) if sf is not None else p2)
        is_fp4 = (stored * 2 == dim) and (stored != dim) and (p2.element_size() == 1)
        _dequant_2d_k[(rows,)](p2, s2, out, e2m1_lut if is_fp4 else e4m3_lut, sf_lut, rows, dim, stored,
                               p2.stride(0), p2.stride(1), s2.stride(0), s2.stride(1),
                               IS_FP4=is_fp4, HAS_SF=has_sf, BLOCK_C=max(16, triton.next_power_of_2(stored)), num_warps=4, num_stages=2)
    return out

def _prepare_q_w(q: Any, weights: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    qq, qsf = _split(q)
    if qq.dim() == 4: qq, qsf = qq.squeeze(1), (qsf.squeeze(1) if qsf is not None and qsf.dim() == 4 else qsf)
    T, H = int(qq.shape[0]), int(qq.shape[1])
    return _dequant_2d(qq, qsf, dim).view(T, H, dim), (weights if weights.stride(-1) == 1 else weights.contiguous()), T, H

def _run_indexed_score(q_bf: torch.Tensor, k_bf: torch.Tensor, w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    T, H, D, N = *q_bf.shape, int(idx.shape[1])
    out = torch.empty((T, N), dtype=torch.bfloat16, device=q_bf.device)
    if T > 0 and N > 0:
        _mqa_score_indexed_k[(T, triton.cdiv(N, 64))](
            q_bf, k_bf, w, idx, out, T, N, w.stride(0),
            H=H, D=D, H_PAD=max(16, triton.next_power_of_2(H)), D_PAD=max(16, triton.next_power_of_2(D)), BLOCK_N=64, num_warps=4, num_stages=2)
    return out

def _dequant_paged_cache(kv_cache: torch.Tensor, dim: int) -> torch.Tensor:
    n_blk, blk_size, _, rec = kv_cache.shape
    g = dim // _WORD
    is_fp4 = rec < (dim + g)
    pay_cols = min(dim // 2, rec - g) if is_fp4 else dim
    e4m3_lut, e2m1_lut, sf_lut = _get_luts(kv_cache.device)
    out = torch.zeros((n_blk * blk_size, dim), dtype=torch.bfloat16, device=kv_cache.device)
    if n_blk * blk_size > 0 and pay_cols > 0:
        _dequant_paged_kv_k[(n_blk * blk_size,)](
            kv_cache, out, e2m1_lut if is_fp4 else e4m3_lut, sf_lut, n_blk, blk_size, dim, pay_cols, rec - g,
            kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(3),
            IS_FP4=is_fp4, BLOCK_C=max(16, triton.next_power_of_2(pay_cols)), num_warps=4, num_stages=2)
    return out

def _resolve_cand(schedule_metadata: torch.Tensor, candidate_blocks: torch.Tensor | None) -> torch.Tensor:
    if candidate_blocks is not None: return candidate_blocks
    if isinstance(schedule_metadata, torch.Tensor) and schedule_metadata.dim() == 2: return schedule_metadata
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg
    assert dg._MQA_CAND[0] is not None, "no candidate_blocks provided"
    return dg._MQA_CAND[0]


def fp8_fp4_mqa_logits(q, kv, weights, ks, ke, max_seqlen_k: int = 0, *, dim: int | None = None) -> torch.Tensor:
    """Dense MQA logits: sum_h relu(q[t,h,:] @ k[ks[t]+j,:]) * weights[t,h] -> [T, klen_max] bf16."""
    D = _infer_dim(q, kv, dim)
    q_bf, w, T, H = _prepare_q_w(q, weights, D)
    kq, ksf = _split(kv)
    K, ks, ke = int(kq.shape[0]), ks.reshape(-1), ke.reshape(-1)
    if T == 0:
        return torch.empty((0, 0), dtype=torch.bfloat16, device=q_bf.device)
    ks_min, ks_max, klen_max = [int(v) for v in torch.stack([ks[:T].min(), ks[:T].max(), (ke[:T] - ks[:T]).max()]).tolist()]
    if klen_max <= 0:
        return torch.empty((T, 0), dtype=torch.bfloat16, device=q_bf.device)
    k_bf = _dequant_2d(kq, ksf, D)
    if ks_min == ks_max:
        out = torch.empty((T, klen_max), dtype=torch.bfloat16, device=q_bf.device)
        H_PAD = max(2, triton.next_power_of_2(H))
        BLOCK_T, BLOCK_N = max(16 // H_PAD, min(16, 128 // H_PAD)), (128 if klen_max >= 128 else 64)
        _mqa_score_dense_shared_k[(triton.cdiv(T, BLOCK_T), triton.cdiv(klen_max, BLOCK_N))](
            q_bf, k_bf, w, ke, out, T, klen_max, K, ks_min, w.stride(0), ke.stride(0),
            H=H, D=D, H_PAD=H_PAD, D_PAD=max(16, triton.next_power_of_2(D)), BLOCK_T=BLOCK_T, BLOCK_N=BLOCK_N, num_warps=4, num_stages=2)
        return out
    idx = torch.empty((T, klen_max), dtype=torch.int32, device=q_bf.device)
    _build_dense_idx_k[(T, triton.cdiv(klen_max, 256))](ks, ke, idx, klen_max, K, ks.stride(0), ke.stride(0), BLOCK_N=256)
    return _run_indexed_score(q_bf, k_bf, w, idx)


def fp8_fp4_sparse_mqa_logits(q, kv, weights, schedule_metadata, num_candidate_blocks, candidate_block_size,
                              use_unaligned_ks: bool = False, *, candidate_blocks: torch.Tensor | None = None, dim: int | None = None) -> torch.Tensor:
    """Sparse prefill MQA logits over candidate blocks ``cand[t, b] * B + offset``."""
    D = _infer_dim(q, kv, dim)
    q_bf, w, T, _ = _prepare_q_w(q, weights, D)
    kq, ksf = _split(kv)
    cand = _resolve_cand(schedule_metadata, candidate_blocks)
    nb, B = int(cand.shape[1]), int(candidate_block_size)
    N = nb * B
    if T == 0 or N == 0:
        return torch.empty((T, N), dtype=torch.bfloat16, device=q_bf.device)
    idx = torch.empty((T, N), dtype=torch.int32, device=q_bf.device)
    _build_sparse_idx_k[(T, triton.cdiv(N, 256))](cand, idx, N, int(kq.shape[0]), nb, B, cand.stride(0), cand.stride(1), BLOCK_N=256)
    return _run_indexed_score(q_bf, _dequant_2d(kq, ksf, D), w, idx)


def fp8_fp4_paged_mqa_logits(q, kv_cache, weights, context_lens, block_tables, schedule_metadata, max_context_len,
                             *, indices=None, use_ascend_kv_layout: bool = False, dim: int | None = None) -> torch.Tensor:
    """Paged dense MQA logits over ``kv_cache[n_blk, blk, 1, rec]``; ``dim`` comes from args/q_sf."""
    D = _infer_dim(q, None, dim)
    q_bf, w, T, _ = _prepare_q_w(q, weights, D)
    lens = context_lens.reshape(-1)
    N = int(lens[:T].max().item()) if T else 0
    if T == 0 or N <= 0:
        return torch.empty((T, max(0, N)), dtype=torch.bfloat16, device=q_bf.device)
    idx, qidx = torch.empty((T, N), dtype=torch.int32, device=q_bf.device), (indices.reshape(-1) if indices is not None else lens)
    _build_paged_idx_k[(T, triton.cdiv(N, 256))](
        lens, block_tables, qidx, idx, N, int(kv_cache.shape[1]), int(block_tables.shape[0]), int(block_tables.shape[1]),
        lens.stride(0), block_tables.stride(0), block_tables.stride(1), HAS_QIDX=(indices is not None), BLOCK_N=256)
    return _run_indexed_score(q_bf, _dequant_paged_cache(kv_cache, D), w, idx)


def fp8_fp4_paged_sparse_mqa_logits(q, kv_cache, weights, schedule_metadata, num_candidate_blocks, candidate_block_size,
                                    *, candidate_blocks: torch.Tensor | None = None, block_tables: torch.Tensor | None = None, dim: int | None = None) -> torch.Tensor:
    """Paged sparse MQA logits over physical cache slots (or logical blocks when ``block_tables`` is given)."""
    D = _infer_dim(q, None, dim)
    q_bf, w, T, _ = _prepare_q_w(q, weights, D)
    cand = _resolve_cand(schedule_metadata, candidate_blocks)
    nb, B = int(cand.shape[1]), int(candidate_block_size)
    N = nb * B
    if T == 0 or N == 0:
        return torch.empty((T, N), dtype=torch.bfloat16, device=q_bf.device)
    k_bf, idx, bt = _dequant_paged_cache(kv_cache, D), torch.empty((T, N), dtype=torch.int32, device=q_bf.device), (block_tables if block_tables is not None else cand)
    _build_paged_sparse_idx_k[(T, triton.cdiv(N, 256))](
        cand, bt, idx, N, nb, B, int(kv_cache.shape[1]), int(k_bf.shape[0]), int(bt.shape[0]), int(bt.shape[1]),
        cand.stride(0), cand.stride(1), bt.stride(0), bt.stride(1), USE_BT=(block_tables is not None), BLOCK_N=256)
    return _run_indexed_score(q_bf, k_bf, w, idx)


__all__ = ["fp8_fp4_mqa_logits", "fp8_fp4_sparse_mqa_logits", "fp8_fp4_paged_mqa_logits", "fp8_fp4_paged_sparse_mqa_logits"]
