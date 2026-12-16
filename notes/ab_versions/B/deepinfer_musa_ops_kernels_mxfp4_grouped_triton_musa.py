# SPDX-License-Identifier: Apache-2.0
"""Fused Triton MXFP4 grouped GEMM for MUSA prefill (adapted from xiaotu-sglang qfnmx_fused_moe)."""

import os
import weakref
from collections import OrderedDict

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


_GROUPED_SCRATCH: dict[tuple[str, int], torch.Tensor] = {}
_GROUPED_CAPTURE_SCRATCH: dict[tuple[str, int, int], torch.Tensor] = {}
_GROUPED_SCRATCH_PINNED: list[torch.Tensor] = []
_BSF_SWAR112_SAFE: dict[int, tuple[weakref.ref, int, int, int, bool]] = {}


def _get_capture_safe_1d(
    pool_name: str,
    need: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return a cached 1D scratch buffer safe across eager & MUSA Graph capture."""
    dev_idx = 0 if device.index is None else int(device.index)
    capturing = bool(torch.musa.is_available() and torch.musa.is_current_stream_capturing())

    key = (pool_name, dev_idx)
    buf = _GROUPED_SCRATCH.get(key)
    if buf is not None and buf.dtype == dtype and buf.numel() >= need:
        return buf[:need]

    if capturing:
        stream_ptr = int(torch.musa.current_stream(device).musa_stream)
        cap_key = (pool_name, dev_idx, stream_ptr)
        cap_buf = _GROUPED_CAPTURE_SCRATCH.get(cap_key)
        if cap_buf is None or cap_buf.dtype != dtype or cap_buf.numel() < need:
            cap_buf = torch.empty(need, dtype=dtype, device=device)
            _GROUPED_SCRATCH_PINNED.append(cap_buf)
            _GROUPED_CAPTURE_SCRATCH[cap_key] = cap_buf
        return cap_buf[:need]

    buf = torch.empty(need, dtype=dtype, device=device)
    _GROUPED_SCRATCH[key] = buf
    return buf[:need]


def _get_grouped_w_bf16_scratch(E: int, N: int, K: int, device: torch.device) -> torch.Tensor:
    """Return an (E, N, K) bf16 scratch view without mutating graph-external pools during capture."""
    return _get_capture_safe_1d("w_bf16", int(E) * int(N) * int(K), torch.bfloat16, device).view(E, N, K)


def _get_grouped_w_fp8_scratch(E: int, N: int, K: int, device: torch.device) -> torch.Tensor:
    """Return an (E, N, K) float8_e4m3fn scratch view safe across MUSA Graph capture."""
    return _get_capture_safe_1d("w_fp8", int(E) * int(N) * int(K), torch.float8_e4m3fn, device).view(E, N, K)


def _get_grouped_a_fp8_scratch(M: int, K: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (a8[M, K], blk_sc[M, K // 128]) scratch buffers safe across MUSA Graph capture."""
    a8 = _get_capture_safe_1d("a_fp8", int(M) * int(K), torch.float8_e4m3fn, device).view(M, K)
    bsc = _get_capture_safe_1d("a_bsc", int(M) * (int(K) // 128), torch.float32, device).view(M, int(K) // 128)
    return a8, bsc


def _tensor_version_safe(t: torch.Tensor) -> int:
    try:
        if hasattr(t, "is_inference") and t.is_inference():
            return -1
        return int(t._version)
    except RuntimeError:
        return -1


def _is_bsf_swar112_safe(b_sf: torch.Tensor, capturing: bool) -> bool:
    """Validate lazily during eager/warmup (never .item() during graph capture) that b_sf ∈ [112..124]."""
    key = id(b_sf)
    ptr = int(b_sf.data_ptr())
    numel = int(b_sf.numel())
    ver = _tensor_version_safe(b_sf)
    entry = _BSF_SWAR112_SAFE.get(key)
    if entry is not None:
        wref, c_ptr, c_numel, c_ver, ok = entry
        if wref() is b_sf and c_ptr == ptr and c_numel == numel and c_ver == ver:
            return ok
    if capturing or numel == 0:
        return False
    if b_sf.dtype == torch.uint8:
        u = b_sf
    elif b_sf.stride(-1) == 1:
        u = b_sf.view(torch.uint8)
    elif b_sf.ndim >= 2 and b_sf.stride(-2) == 1:
        # Zero-copy view for TMA column-major int32 scales (e.g., (E, N, K//128) with stride(1)==1)
        u = b_sf.transpose(-1, -2).view(torch.uint8)
    else:
        u = b_sf.contiguous().view(torch.uint8)
    ok = bool(int(u.min().item()) >= 112 and int(u.max().item()) <= 124)
    if len(_BSF_SWAR112_SAFE) >= 512:
        _BSF_SWAR112_SAFE.clear()
    _BSF_SWAR112_SAFE[key] = (weakref.ref(b_sf), ptr, numel, ver, ok)
    return ok


@triton.jit
def _grouped_bf16_mm_graph_kernel(
    a_ptr,
    w_ptr,
    psum_ptr,
    out_ptr,
    M_max,
    E,
    N,
    K,
    stride_am,
    stride_ak,
    stride_we,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MAX_MTILES: tl.constexpr,
):
    """MUSA-Graph-safe grouped BF16 GEMM (A[M,K] @ W[e,N,K]^T -> Out[M,N]) using psum layout."""
    pid_n = tl.program_id(0)
    pid_m_slot = tl.program_id(1)
    pid_e = tl.program_id(2)

    total_m = tl.minimum(tl.load(psum_ptr + E - 1), M_max)
    has_prev = pid_e > 0
    prev_idx = tl.where(has_prev, pid_e - 1, 0)
    start = tl.where(has_prev, tl.load(psum_ptr + prev_idx, mask=has_prev, other=0), 0)
    end = tl.load(psum_ptr + pid_e)

    start = tl.maximum(0, tl.minimum(start, total_m))
    end = tl.maximum(start, tl.minimum(end, total_m))

    m_start = start + pid_m_slot * BM
    if end > m_start:
        offs_n = pid_n * BN + tl.arange(0, BN)
        n_mask = offs_n < N
        offs_k_base = tl.arange(0, BK)
        w_e_ptr = w_ptr + pid_e.to(tl.int64) * stride_we

        for m_off in range(m_start, end, MAX_MTILES * BM):
            offs_m = m_off + tl.arange(0, BM)
            m_mask = offs_m < end

            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, K, BK):
                offs_k = k0 + offs_k_base
                k_mask = offs_k < K
                a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * stride_am + offs_k[None, :].to(tl.int64) * stride_ak
                # Load W as coalesced (BN, BK) then transpose inside tl.dot for tensor core reuse.
                w_ptrs = w_e_ptr + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :].to(tl.int64) * stride_wk
                a_tile = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
                acc = tl.dot(a_tile, tl.trans(w_tile), acc)

            out_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :].to(tl.int64) * stride_on
            tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


def m_grouped_mxfp4_tc_graph_musa(
    a_bf16: torch.Tensor,
    bq: torch.Tensor,
    b_sf: torch.Tensor,
    m_indices: torch.Tensor,
    d: torch.Tensor,
) -> bool:
    """Two-stage MUSA-Graph-safe grouped MXFP4->BF16 active-expert GEMM."""
    if (
        a_bf16.device.type != "musa"
        or a_bf16.dtype != torch.bfloat16
        or d.dtype != torch.bfloat16
        or a_bf16.ndim != 2
        or d.ndim != 2
        or bq.ndim != 3
        or m_indices.ndim != 1
    ):
        return False
    M, K = a_bf16.shape
    N = d.shape[1]
    E = bq.shape[0]
    if M <= 0 or N <= 0 or K <= 0 or E <= 0 or d.shape[0] != M or m_indices.shape[0] < E:
        return False

    from deepinfer.musa_ops.kernels import mp31_gemm_musa

    w_bf16 = _get_grouped_w_bf16_scratch(E, N, K, a_bf16.device)
    if not mp31_gemm_musa.dequant_mxfp4_active_bf16_musa(bq, b_sf, m_indices, w_bf16, M):
        return False

    bm = 32 if M > 64 else 16
    bn = 64
    bk = 64
    max_mtiles = 1
    psum = m_indices.contiguous()
    grid = (triton.cdiv(N, bn), max_mtiles, E)
    with torch.musa.device(a_bf16.device):
        _grouped_bf16_mm_graph_kernel[grid](
            a_bf16,
            w_bf16,
            psum,
            d,
            M,
            E,
            N,
            K,
            a_bf16.stride(0),
            a_bf16.stride(1),
            w_bf16.stride(0),
            w_bf16.stride(1),
            w_bf16.stride(2),
            d.stride(0),
            d.stride(1),
            BM=bm,
            BN=bn,
            BK=bk,
            MAX_MTILES=max_mtiles,
            num_warps=4,
            num_stages=1,
        )
    return True


@triton.jit
def _grouped_fp8_blk128_mm_graph_kernel(
    a_ptr,
    bsc_ptr,
    w_ptr,
    psum_ptr,
    out_ptr,
    M_max,
    E,
    N,
    K,
    stride_am,
    stride_bm,
    stride_we,
    stride_wn,
    stride_om,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """MUSA-Graph-safe grouped FP8 Tensor Core GEMM with blk-128 activation scaling (w_inv folded in bsc)."""
    pid_n = tl.program_id(0)
    pid_e = tl.program_id(1)

    total_m = tl.minimum(tl.load(psum_ptr + E - 1), M_max)
    has_prev = pid_e > 0
    prev_idx = tl.where(has_prev, pid_e - 1, 0)
    start = tl.where(has_prev, tl.load(psum_ptr + prev_idx, mask=has_prev, other=0), 0)
    end = tl.load(psum_ptr + pid_e)

    start = tl.maximum(0, tl.minimum(start, total_m))
    end = tl.maximum(start, tl.minimum(end, total_m))
    if end <= start:
        return

    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    offs_k_base = tl.arange(0, BK)
    w_e_ptr = w_ptr + pid_e.to(tl.int64) * stride_we

    m_off = start
    while m_off < end:
        offs_m = m_off + tl.arange(0, BM)
        m_mask = offs_m < end
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for bk in range(0, K // BK):
            offs_k = bk * BK + offs_k_base
            a_tile = tl.load(a_ptr + offs_m[:, None].to(tl.int64) * stride_am + offs_k[None, :], mask=m_mask[:, None], other=0.0)
            w_tile = tl.load(w_e_ptr + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :], mask=n_mask[:, None], other=0.0)
            sc = tl.load(bsc_ptr + offs_m.to(tl.int64) * stride_bm + bk, mask=m_mask, other=0.0)
            acc += tl.dot(a_tile, tl.trans(w_tile)) * sc[:, None]
        tl.store(
            out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=m_mask[:, None] & n_mask[None, :],
        )
        m_off += BM


_W8_CACHE: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()


def _get_cached_w8_fp8(bq, b_sf, E: int, N: int, K: int, device):
    """Per-weight SWAR112 dequant of all experts into a cached fp8 tensor (LRU, env-capped)."""
    key = (int(bq.data_ptr()), int(b_sf.data_ptr()), int(E), int(N), int(K))
    t = _W8_CACHE.get(key)
    if t is not None:
        _W8_CACHE.move_to_end(key)
        return t
    from deepinfer.musa_ops.kernels import mp31_gemm_musa

    out = torch.empty((E, N, K), dtype=torch.float8_e4m3fn, device=device)
    ps_full = torch.arange(1, E + 1, dtype=torch.int32, device=device)
    if not mp31_gemm_musa.dequant_mxfp4_active_fp8_swar112_musa(bq, b_sf, ps_full, out, E):
        return None
    _W8_CACHE[key] = out
    _W8_CACHE.move_to_end(key)
    max_entries = int(os.environ.get("DEEPINFER_MUSA_SWAR_W8_CACHE_MAX", "6"))
    while len(_W8_CACHE) > max_entries:
        _W8_CACHE.popitem(last=False)
    return out


def m_grouped_fp8_mxfp4_swar_tc_graph_musa(
    aq: torch.Tensor,
    a_sf: torch.Tensor,
    bq: torch.Tensor,
    b_sf: torch.Tensor,
    m_indices: torch.Tensor,
    d: torch.Tensor,
) -> bool:
    """Lossless SWAR112 MXFP4->FP8 + direct FP8 gk32->blk128 + FP8 Tensor Core grouped GEMM."""
    _dbg = os.environ.get("DEEPINFER_MUSA_SWAR_DEBUG") == "1"
    if os.environ.get("DEEPINFER_MUSA_GROUPED_FP8_TC", "1") == "0":
        if _dbg: print(f"[SWAR] off via env M={int(aq.shape[0])}", flush=True)
        return False
    if (
        aq.device.type != "musa"
        or aq.dtype != torch.float8_e4m3fn
        or a_sf is None
        or a_sf.dtype not in (torch.int32, torch.uint8)
        or d.dtype != torch.bfloat16
        or aq.ndim != 2
        or a_sf.ndim != 2
        or d.ndim != 2
        or bq.ndim != 3
        or b_sf.ndim != 3
        or m_indices.ndim != 1
        or m_indices.dtype != torch.int32
        or d.stride(1) != 1
    ):
        return False
    M, K = int(aq.shape[0]), int(aq.shape[1])
    E, N, half_k = int(bq.shape[0]), int(bq.shape[1]), int(bq.shape[2])
    m_limit = int(os.environ.get("DEEPINFER_MUSA_GROUPED_TC_BIG_M_MAX", "4096")) if os.environ.get(
        "DEEPINFER_MUSA_GROUPED_TC_BIG_M", "0") == "1" else 4096
    if (
        M <= 0
        or M > m_limit
        or N <= 0
        or K <= 0
        or E <= 0
        or E > 128
        or (K & 127) != 0
        or half_k * 2 != K
        or int(d.shape[0]) != M
        or int(d.shape[1]) != N
        or int(m_indices.shape[0]) < E
    ):
        if _dbg: print(f"[SWAR] shape-fail M={M} K={K} E={E} N={N} d={tuple(d.shape)}", flush=True)
        return False

    capturing = bool(torch.musa.is_available() and torch.musa.is_current_stream_capturing())
    if not _is_bsf_swar112_safe(b_sf, capturing):
        if _dbg: print(f"[SWAR] bsf-unsafe M={M}", flush=True)
        return False

    from deepinfer.musa_ops.kernels import mp31_gemm_musa

    a8, bsc = _get_grouped_a_fp8_scratch(M, K, aq.device)
    ps = m_indices.contiguous()

    if not mp31_gemm_musa.rescale_active_fp8_gk32_to_blk128_musa(aq, a_sf, ps, a8, bsc, M, w_inv_scale=2.0 ** (-9)):
        if _dbg: print(f"[SWAR] rescale-fail M={M}", flush=True)
        return False
    use_w8_cache = os.environ.get("DEEPINFER_MUSA_SWAR_W8_CACHE", "0") == "1"
    w8 = _get_cached_w8_fp8(bq, b_sf, E, N, K, aq.device) if use_w8_cache else None
    if w8 is None:
        w8 = _get_grouped_w_fp8_scratch(E, N, K, aq.device)
        if not mp31_gemm_musa.dequant_mxfp4_active_fp8_swar112_musa(bq, b_sf, ps, w8, M):
            if _dbg: print(f"[SWAR] dequant-fail M={M}", flush=True)
            return False
    if _dbg: print(f"[SWAR] OK M={M} E={E} N={N} K={K}", flush=True)

    bm = 32 if M > 64 else 16
    grid = (triton.cdiv(N, 64), E)
    with torch.musa.device(aq.device):
        _grouped_fp8_blk128_mm_graph_kernel[grid](
            a8,
            bsc,
            w8,
            ps,
            d,
            M,
            E,
            N,
            K,
            a8.stride(0),
            bsc.stride(0),
            w8.stride(0),
            w8.stride(1),
            d.stride(0),
            BM=bm,
            BN=64,
            BK=128,
            num_warps=4,
            num_stages=2,
        )
    return True

