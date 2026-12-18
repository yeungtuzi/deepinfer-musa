# SPDX-License-Identifier: Apache-2.0
"""MUSA reference shim for ``deep_gemm`` (30 CONTRACT_SPEC §2 symbols + ``cublaslt_gemm_nt``).

Tier A - Complete Reference Implementations (8 + 1 alias):
  bf16_gemm_nt, fp8_fp4_gemm_nt, transform_sf_into_required_layout, tf32_hc_prenorm_gemm,
  m_grouped_fp8_fp4_gemm_nt_contiguous, m_grouped_bf16_gemm_nt_contiguous,
  transform_weights_for_mega_moe, fp8_einsum (+ cublaslt_gemm_nt alias).
Tier B - Shape / Semantic Placeholders (11):
  Decomposed: bf16_mega_gate, bf16_mega_moe (EP=1), fp8_fp4_mega_moe (EP=1),
  get_sparse_mqa_logits_metadata, get_paged_mqa_logits_metadata, get_paged_sparse_mqa_logits_metadata.
  NotImplementedError: mega_mhc, fp8_fp4_mqa_logits, fp8_fp4_sparse_mqa_logits,
  fp8_fp4_paged_mqa_logits, fp8_fp4_paged_sparse_mqa_logits.
Tier C - Probes / Constants / Buffers (11):
  SymmBuffer, get_theoretical_mk_alignment_for_contiguous_layout, set_mk_alignment_for_contiguous_layout,
  get_mk_alignment_for_contiguous_layout, get_block_m_for_mega_moe, get_tma_aligned_size,
  get_num_sms, set_num_sms, locality_domain, set_pdl, use_deterministic_algorithms.
"""
from __future__ import annotations

import atexit
import os
import sys
import numpy as np
from types import SimpleNamespace
from typing import Any
import torch
import torch.nn.functional as F

_MK_ALIGNMENT, _NUM_SMS, _PDL, _DETERMINISTIC = 128, None, False, False
_FP4_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


_UE8M0_LUT: dict[tuple, torch.Tensor] = {}
_FP4_LUT_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _fp4_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), dtype)
    tbl = _FP4_LUT_CACHE.get(key)
    if tbl is None:
        tbl = torch.tensor(_FP4_LUT, dtype=dtype, device=device)
        _FP4_LUT_CACHE[key] = tbl
    return tbl


def ue8m0_lut(device: torch.device | None = None) -> torch.Tensor:
    """``2**(e-127)`` for all 256 ue8m0 codes, built as exact f32 bit patterns ``e << 23``.

    ``ldexp`` and ``exp2`` on this MUSA build return a *wrong* value for some elements of large
    host->device migrated tensors (observed 2**5 instead of 2**(-127) for e=0; self-consistent on
    re-read, so it is not a race -- see docs/musa/T13_FIRST_RUN.md §14.1). Writing the f32 bits
    directly is exact by construction: bit-identical to IEEE ``ldexp(1.0, e-127)`` incl. the 127
    ue8m0 values below 2**-126, which live in the MUSA subnormal range.
    """
    dev = torch.device(device) if device is not None else None
    key = str(dev)
    tbl = _UE8M0_LUT.get(key)
    if tbl is None:
        tbl = (torch.arange(256, dtype=torch.int64) << 23).to(torch.int32).view(torch.float32)
        tbl = tbl.to(dev) if dev is not None else tbl
        _UE8M0_LUT[key] = tbl
    return tbl


def _unpack_sf(sf: torch.Tensor) -> torch.Tensor:
    """Unpack packed ue8m0 scales to f32 powers of two (T13g: LUT gather, no per-tensor op chain)."""
    if sf.dtype not in (torch.int32, torch.uint8) and str(sf.dtype) != "torch.float8_e8m0fnu":
        return sf.to(torch.float32)
    if not sf.is_contiguous() or sf.stride(-1) != 1:
        # Column-major (TMA-aligned) scale grids: a uint8 view of a non-unit last stride raises
        # "must be 1 to view Int as Byte". When shape[-1] == 1, PyTorch treats stride (1, m_pad) as
        # contiguous, so `.contiguous()` would no-op; copy into a fresh dense buffer instead.
        dense = torch.empty(sf.shape, dtype=sf.dtype, device=sf.device)
        dense.copy_(sf)
        sf = dense
    if sf.dtype == torch.int32:
        u8 = sf.view(torch.uint8).reshape(*sf.shape[:-1], sf.shape[-1] * 4)  # 4 ue8m0 bytes per int32, LE
    else:
        u8 = sf.view(torch.uint8)
    return ue8m0_lut(sf.device)[u8.long()]


def _infer_group(dim: int, sdim: int, blk: int | None) -> tuple[int, int]:
    if blk and sdim >= (dim + blk - 1) // blk:
        return blk, (dim + blk - 1) // blk
    return (dim // sdim, sdim) if dim % sdim == 0 else (max(1, (dim + sdim - 1) // sdim), sdim)


def _is_fp4(q: torch.Tensor, sf: torch.Tensor | None) -> bool:
    return (
        q.element_size() == 1
        and q.dtype in (torch.uint8, torch.int8)
        and sf is not None
        and int(q.shape[-1]) * 2 == int(sf.shape[-1]) * 4 * 32
    )


# T14D: the Triton dequant kernels in ``kernels/fp4_dequant_musa.py`` are DISABLED.
# (1) They are a branch-invariant second implementation of a path the non-Triton code below already gets
#     bit-exact (tests/musa/test_deep_gemm_shim.py::test_fp4_dequant_matches_ref), so they carry real risk
#     for unproven gain on the shapes that matter.
# (2) The gate admitted a uint8 scale grid, but the kernel indexes ``sf`` as one ue8m0 byte per scale column
#     while the measured layout is int32 word packing (``_unpack_sf``: 4 bytes per word). On the uint8 grid
#     used by T14B's test the kernel also overrides ``out``'s width, emitting (R, C_stored) where the shim
#     contract is (R, 2*C_stored) -- the test only passed because it never checked the width.
# The int32 expert-weight grid from ``v4_modules/containers.py`` and ``PlatformMusa.fp8_sf_type`` are both
# int32, so fp4 weights never reach the uint8 branch; a byte grid exists only for FP8 payloads, where
# ``_is_fp4`` is False anyway. Enabling needs that contract settled first -- tracked as ``to-be-GPU-ized``
# in docs/musa/SLOW_OPS_BACKLOG.md.
_TRITON_DEQUANT_ENABLED = False


def _dequant(
    x: Any,
    block_r: int | None,
    block_c: int | None,
    dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not isinstance(x, tuple):
        res = x.to(dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res
    q, sf = x
    # FP4 e2m1 pairs arrive as int8 (T12b packs them bit-exactly as int8) or uint8; two 4-bit values
    # share a byte, so the dequantized width is twice the stored width. Distinguished from an FP8
    # payload by the scale grid: an FP4 weight keeps cols/32 scales while FP8 keeps cols/128.
    is_fp4 = _is_fp4(q, sf)
    want_fp4 = (q.dtype == torch.uint8) or is_fp4
    if (
        dtype == torch.bfloat16
        and q.device.type == "musa"
        and q.ndim == 2
        and sf is not None
        and sf.ndim == 2
        and sf.dtype in (torch.int32, torch.uint8)
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        if mp31_gemm_musa.is_available():
            R = int(q.shape[0])
            C = int(q.shape[1]) * (2 if want_fp4 else 1)
            sf_c = int(sf.shape[-1]) * (4 if sf.dtype == torch.int32 else 1)
            gr, kr = _infer_group(R, int(sf.shape[-2]), block_r)
            gc, kc = _infer_group(C, sf_c, block_c)
            fit = (kr <= int(sf.shape[-2])) and (kc <= sf_c) and (kr * gr >= R) and (kc * gc >= C)
            if fit:
                if want_fp4:
                    fast = mp31_gemm_musa.dequant_fp4_2d_musa(q, sf, gr, gc, out=out)
                else:
                    fast = mp31_gemm_musa.dequant_fp8_2d_musa(q, sf, gr, gc, out=out)
                if fast is not None:
                    return fast
    elif (
        dtype == torch.bfloat16
        and q.device.type == "musa"
        and q.ndim == 3
        and sf is not None
        and sf.ndim == 3
        and int(sf.shape[0]) == int(q.shape[0])
        and sf.dtype in (torch.int32, torch.uint8)
        and out is None
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        if mp31_gemm_musa.is_available():
            B0, R1 = int(q.shape[0]), int(q.shape[1])
            C1 = int(q.shape[2]) * (2 if want_fp4 else 1)
            sf_c = int(sf.shape[-1]) * (4 if sf.dtype == torch.int32 else 1)
            gr, kr = _infer_group(R1, int(sf.shape[1]), block_r)
            gc, kc = _infer_group(C1, sf_c, block_c)
            fit = (kr * gr == R1) and (kc <= sf_c) and (kc * gc >= C1)
            if fit and q.is_contiguous() and sf.is_contiguous():
                q2 = q.reshape(B0 * R1, int(q.shape[2]))
                s2 = sf.reshape(B0 * kr, int(sf.shape[2]))
                fast = (
                    mp31_gemm_musa.dequant_fp4_2d_musa(q2, s2, gr, gc)
                    if want_fp4
                    else mp31_gemm_musa.dequant_fp8_2d_musa(q2, s2, gr, gc)
                )
                if fast is not None:
                    return fast.reshape(B0, R1, C1)
    if _TRITON_DEQUANT_ENABLED and q.device.type == "musa" and q.ndim == 2 and dtype in (torch.bfloat16, torch.float32) and _triton_sf_ok(sf, q.device):
        R = int(q.shape[0])
        C = int(q.shape[1]) * (2 if want_fp4 else 1)
        if sf is None:
            gr, gc, fit = 1, (2 if want_fp4 else 1), True
        else:
            sf_c = int(sf.shape[-1]) * (4 if sf.dtype == torch.int32 else 1)
            gr, kr = _infer_group(R, int(sf.shape[-2]), block_r)
            gc, kc = _infer_group(C, sf_c, block_c)
            fit = (kr <= int(sf.shape[-2])) and (kc <= sf_c) and (kr * gr >= R) and (kc * gc >= C)
        if want_fp4 and fit and (gc >= 2 and gc % 2 == 0):
            from deepinfer.musa_ops.kernels import fp4_dequant_musa
            return fp4_dequant_musa.dequant_fp4_2d(q, sf, gr, gc, dtype, out=out)
        if (not want_fp4) and q.dtype == torch.float8_e4m3fn and fit:
            from deepinfer.musa_ops.kernels import fp4_dequant_musa
            return fp4_dequant_musa.dequant_fp8_2d(q, sf, gr, gc, dtype, out=out)

    if want_fp4:
        q = q.view(torch.uint8)
        lut = _fp4_lut(q.device, dtype)
        qf = out if (out is not None and out.shape == (*q.shape[:-1], q.shape[-1] * 2) and out.dtype == dtype and out.device == q.device) else torch.empty((*q.shape[:-1], q.shape[-1] * 2), dtype=dtype, device=q.device)
        qf[..., 0::2] = lut[(q & 0xF).long()]
        qf[..., 1::2] = lut[((q >> 4) & 0xF).long()]
    else:
        qf = q.to(dtype)
    if sf is None:
        if out is not None and qf is not out:
            out.copy_(qf)
            return out
        return qf
    sf_f = _unpack_sf(sf)
    while sf_f.ndim < qf.ndim:
        sf_f = sf_f.unsqueeze(-1)
    R, C = qf.shape[-2], qf.shape[-1]
    gr, kr = _infer_group(R, sf_f.shape[-2], block_r)
    gc, kc = _infer_group(C, sf_f.shape[-1], block_c)
    sf_c = sf_f[..., :kr, :kc].to(dtype)
    if R % gr == 0 and C % gc == 0:
        res = (qf.view(*qf.shape[:-2], R // gr, gr, C // gc, gc) * sf_c.unsqueeze(-2).unsqueeze(-1)).reshape_as(qf)
    else:
        res = qf * sf_c.repeat_interleave(gr, dim=-2).repeat_interleave(gc, dim=-1)[..., :R, :C]
    if out is not None:
        out.copy_(res)
        return out
    return res


_BF16_STATS = None


def _bf16_stats_record(a, b, d):
    global _BF16_STATS
    if _BF16_STATS is None:
        import atexit, sys

        _BF16_STATS = {}

        def _dump():
            import os
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "notes", "bf16_stats.txt"), "w") as f:
                for k, v in sorted(_BF16_STATS.items(), key=lambda kv: -kv[1]):
                    f.write(f"{v}\t{k}\n")

        atexit.register(_dump)
    try:
        fr = sys._getframe(1)
        caller = f"{fr.f_code.co_name}:{fr.f_lineno}"
    except Exception:
        caller = "?"
    key = (caller, tuple(a.shape), tuple(b.shape), str(d.dtype), str(a.dtype), str(b.dtype))
    _BF16_STATS[key] = _BF16_STATS.get(key, 0) + 1


def bf16_gemm_nt(a: torch.Tensor, b: torch.Tensor, d: torch.Tensor, c: torch.Tensor | None = None) -> None:
    if a.shape[0] == 0 or b.shape[0] == 0:
        return
    if _BF16_STATS_ON:
        _bf16_stats_record(a, b, d)
    if c is None and d.dtype == torch.bfloat16 and a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16:
        # ``d`` may be a row slice of a grouped-GEMM output (``d[start:end]``), i.e. non-contiguous
        # in the row stride; ``out=`` rejects that layout, so copy instead of narrowing the result.
        if d.is_contiguous():
            torch.matmul(a, b.t(), out=d)
        else:
            d.copy_(torch.matmul(a, b.t()))
        return
    if (
        c is None
        and d.dtype == torch.float32
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and a.device.type == "musa"
        and int(a.shape[0]) <= 8
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        if mp31_gemm_musa.bf16_gemv_f32_musa(a, b, d):
            return
    res = torch.matmul(a.float(), b.float().t()) if d.dtype == torch.float32 else None
    if res is None:
        a_bf = a if a.dtype == torch.bfloat16 else a.to(torch.bfloat16)
        b_bf = b if b.dtype == torch.bfloat16 else b.to(torch.bfloat16)
        if c is None and d.dtype == torch.bfloat16 and a_bf.ndim == 2 and b_bf.ndim == 2 and d.is_contiguous():
            torch.mm(a_bf, b_bf.t(), out=d)
            return
        res = torch.matmul(a_bf, b_bf.t())
    d.copy_((res + c.float() if c is not None else res).to(d.dtype))


cublaslt_gemm_nt = bf16_gemm_nt


_TL_ENTRY_HIST: dict[tuple, int] = {}


def fp8_fp4_gemm_nt(a: Any, b: Any, d: torch.Tensor, c: torch.Tensor | None = None, recipe: tuple[int, int, int] = (1, 1, 32), **kwargs: Any) -> None:
    aq, bq = (a[0] if isinstance(a, tuple) else a), (b[0] if isinstance(b, tuple) else b)
    if aq.shape[0] == 0 or bq.shape[0] == 0:
        return
    gm, gn, gk = recipe
    dt = torch.float32 if d.dtype == torch.float32 else torch.bfloat16
    if (
        c is None
        and dt == torch.bfloat16
        and aq.shape[0] <= 8
        and isinstance(b, tuple)
        and bq.device.type == "musa"
        and bq.ndim == 2
        and bq.dtype == torch.float8_e4m3fn
        and b[1] is not None
        and b[1].ndim == 2
        and b[1].dtype in (torch.int32, torch.uint8)
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        if mp31_gemm_musa.is_available():
            sf_b = b[1]
            sf_c = int(sf_b.shape[1]) * (4 if sf_b.dtype == torch.int32 else 1)
            gn_eff, _ = _infer_group(int(bq.shape[0]), int(sf_b.shape[0]), gn)
            gk_eff, _ = _infer_group(int(bq.shape[1]), sf_c, gk)
            if (
                _DIRECT_FP8_GEMV_ON
                and isinstance(a, tuple)
                and aq.device.type == "musa"
                and aq.ndim == 2
                and aq.dtype == torch.float8_e4m3fn
                and a[1] is not None
                and a[1].ndim == 2
                and a[1].dtype in (torch.int32, torch.uint8)
                and gm == 1
            ):
                sf_a = a[1]
                sf_c_a = int(sf_a.shape[1]) * (4 if sf_a.dtype == torch.int32 else 1)
                gk_a, _ = _infer_group(int(aq.shape[1]), sf_c_a, gk)
                if mp31_gemm_musa.fp8_fp8_block_gemv_musa(aq, sf_a, bq, sf_b, d, gn_eff, gk_a, gk_eff):
                    return
            a_bf16 = _dequant(a, gm, gk, torch.bfloat16) if isinstance(a, tuple) else (a if a.dtype == torch.bfloat16 else a.to(torch.bfloat16))
            if mp31_gemm_musa.fp8_block_gemv_musa(a_bf16, bq, sf_b, d, gn_eff, gk_eff):
                return
    if (
        gm == 1
        and gn == 1
        and gk == 32
        and dt == torch.bfloat16
        and isinstance(a, tuple)
        and isinstance(b, tuple)
        and aq.device.type == "musa"
        and _TILELANG_FP8_ON
    ):
        from deepinfer.musa_ops.kernels import fp8_gemm_tilelang_musa

        if _TILELANG_FP8_STATS:
            _k = (int(aq.shape[0]), int(bq.shape[0]), int(aq.shape[1]))
            _TL_ENTRY_HIST[_k] = _TL_ENTRY_HIST.get(_k, 0) + 1
            if _TL_ENTRY_HIST[_k] == 1:
                import atexit

                def _dump_tl():
                    if _TL_ENTRY_HIST:
                        print("[TL_ENTRY]", sorted(_TL_ENTRY_HIST.items(), key=lambda kv: -kv[1])[:20], flush=True)

                atexit.register(_dump_tl)
        if fp8_gemm_tilelang_musa.fp8_gemm_nt_tilelang(a, b, d, c):
            return
    bf16_gemm_nt(_dequant(a, gm, gk, dt), _dequant(b, gn, gk, dt), d, c)


def transform_sf_into_required_layout(
    sf: torch.Tensor, mn: int, k: int, recipe: tuple[int, int, int] = (1, 32, 32),
    num_groups: int | None = None, is_sfa: bool = False, disable_ue8m0_cast: bool = False,
) -> torch.Tensor:
    sf = sf.contiguous()
    if disable_ue8m0_cast:
        return sf.to(torch.float32)
    if sf.dtype == torch.int32:
        return sf
    is_u8 = sf.dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8))
    if sf.size(-1) % 4 != 0:
        pad = 4 - (sf.size(-1) % 4)
        sf = torch.cat([sf, torch.full((*sf.shape[:-1], pad), 127 if is_u8 else 1.0, dtype=sf.dtype, device=sf.device)], dim=-1)
    u8 = sf.view(torch.uint8) if is_u8 else (torch.ceil(torch.log2(sf.float().clamp(min=2.0**-126))).to(torch.int32).clamp(-127, 127) + 127).to(torch.uint8)
    return u8.contiguous().view(torch.int32)


def tf32_hc_prenorm_gemm(a: torch.Tensor, b: torch.Tensor, out_mul: torch.Tensor, sqr_sum: torch.Tensor, n_splits: int = 1) -> None:
    from deepinfer.musa_ops.kernels.mhc_triton_musa import tf32_hc_prenorm_gemm_musa

    tf32_hc_prenorm_gemm_musa(a, b, out_mul, sqr_sum, n_splits=n_splits)


_W_BUF_CACHE: dict[tuple, torch.Tensor] = {}
_W_BUF_PINNED: set[tuple] = set()


def _get_w_buf(rows: int, cols: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    capturing = (device.type == "musa" and hasattr(torch, "musa") and torch.musa.is_current_stream_capturing())
    dev_idx = -1 if device.index is None else int(device.index)
    key = (rows, cols, dtype, dev_idx)
    buf = _W_BUF_CACHE.get(key)
    if buf is not None and buf.device == device:
        if capturing:
            _W_BUF_PINNED.add(key)
        return buf
    if len(_W_BUF_CACHE) >= 32:
        for k in [k for k in _W_BUF_CACHE if k not in _W_BUF_PINNED]:
            _W_BUF_CACHE.pop(k, None)
    buf = torch.empty((rows, cols), dtype=dtype, device=device)
    _W_BUF_CACHE[key] = buf
    if capturing:
        _W_BUF_PINNED.add(key)
    return buf


_TL_LAYER_LIST: list = []
# hot-path switches read once at import (avoid per-call os.environ lookups / cold branches)
_TC_MIN_M = int(os.environ.get("DEEPINFER_MUSA_GROUPED_TC_MIN_M", "33"))
_TC_GRAPH_ON = os.environ.get("DEEPINFER_MUSA_GROUPED_TC_GRAPH", "1") != "0"
_BIG_M_ON = os.environ.get("DEEPINFER_MUSA_GROUPED_TC_BIG_M", "1") == "1"
_BIG_M_MAX = int(os.environ.get("DEEPINFER_MUSA_GROUPED_TC_BIG_M_MAX", "4096"))
_TL_GROUPED_ON = os.environ.get("DEEPINFER_MUSA_TL_GROUPED", "0") == "1"
_TL_GROUPED_MAX = int(os.environ.get("DEEPINFER_MUSA_TL_GROUPED_MAX", "32768"))
_SWAR_DEBUG = os.environ.get("DEEPINFER_MUSA_SWAR_DEBUG") == "1"
_TL_LAYER_TRACE = os.environ.get("DEEPINFER_MUSA_TL_LAYER_TRACE", "0") == "1"
_SMALL_M = 256
_BF16_STATS_ON = os.environ.get("DEEPINFER_MUSA_BF16_STATS") == "1"
_DIRECT_FP8_GEMV_ON = os.environ.get("DEEPINFER_MUSA_DIRECT_FP8_GEMV", "0") == "1"
_DIRECT_GROUPED_FP8_ON = os.environ.get("DEEPINFER_MUSA_DIRECT_FP8_GROUPED_GEMV", "1" if _DIRECT_FP8_GEMV_ON else "0") == "1"
_TILELANG_FP8_ON = os.environ.get("DEEPINFER_MUSA_TILELANG_FP8_GEMM", "1") != "0"
_TILELANG_FP8_STATS = os.environ.get("DEEPINFER_MUSA_TILELANG_FP8_STATS") == "1"
_TRITON_GROUPED_FP4_ON = os.environ.get("DEEPINFER_MUSA_TRITON_GROUPED_FP4", "0") == "1"
_PREFILL_GROUPED_MM_ON = os.environ.get("DEEPINFER_MUSA_PREFILL_GROUPED_MM", "0") != "0"
_FAST_EINSUM_ON = os.environ.get("DEEPINFER_MUSA_FAST_EINSUM", "1") != "0"
_FAST_EINSUM_DEC_ON = os.environ.get("DEEPINFER_MUSA_FAST_EINSUM_DEC", "1") != "0"
_FAST_EINSUM_V2_ON = os.environ.get("DEEPINFER_MUSA_FAST_EINSUM_V2", "1") != "0"
_FAST_GATE_ON = os.environ.get("DEEPINFER_MUSA_FAST_GATE", "1") != "0"
_FAST_GATE_BF16_MM_ON = os.environ.get("DEEPINFER_MUSA_FAST_GATE_BF16_MM", "1") != "0"
_MEGA_MHC_ON = os.environ.get("DEEPINFER_MUSA_MEGA_MHC", "1") != "0"
_MEGA_MOE_ON = os.environ.get("DEEPINFER_MUSA_MEGA_MOE", "1") != "0"
_MQA_FORCE_CPU = os.environ.get("DEEPINFER_MQA_FORCE_CPU", "0") == "1"


def _grouped_gemm_impl(a: Any, bq: torch.Tensor, b_sf: torch.Tensor | None, d: torch.Tensor, m_indices: torch.Tensor,
                       use_psum_layout: bool, recipe_b: tuple[int, int], dt: torch.dtype,
                       recipe_a: tuple[int, int] = (1, 32)) -> None:
    aq_dev = a[0].device if isinstance(a, tuple) else a.device
    aq_rows = int((a[0] if isinstance(a, tuple) else a).shape[0])
    if aq_rows == 0:
        return
    is_seq = isinstance(bq, (list, tuple))
    capturing = (aq_dev.type == "musa" and hasattr(torch, "musa") and torch.musa.is_current_stream_capturing())
    use_tc_graph = _TC_GRAPH_ON and aq_rows >= _TC_MIN_M
    is_mxfp4_b = (
        use_psum_layout
        and dt == torch.bfloat16
        and aq_dev.type == "musa"
        and (
            aq_rows <= 256
            or (capturing and aq_rows <= 4096)
            or (aq_rows <= _BIG_M_MAX and _BIG_M_ON)
            or (aq_rows <= _TL_GROUPED_MAX and _TL_GROUPED_ON)
        )
        and b_sf is not None
        and not is_seq
        and bq.ndim == 3
        and b_sf.ndim == 3
        and recipe_b == (1, 32)
        and b_sf.dtype in (torch.int32, torch.uint8)
        and (_is_fp4(bq[0], b_sf[0]) or bq.dtype == torch.uint8)
    )
    if _SWAR_DEBUG:
        print(f"[GROUPED] aq_rows={aq_rows} use_tc_graph={use_tc_graph} is_mxfp4_b={is_mxfp4_b}", flush=True)
    # Keep non-capturing cutoff at <= 256 so BS=4 prefill uses muBLAS GEMM and preserves 8/8 first-token accuracy.
    if not use_tc_graph and is_mxfp4_b:
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        direct_grouped_fp8 = _DIRECT_GROUPED_FP8_ON
        if direct_grouped_fp8 and isinstance(a, tuple):
            aq, asf = a[0], a[1]
            if (
                recipe_a == (1, 32)
                and aq.dtype == torch.float8_e4m3fn
                and aq.ndim == 2
                and asf is not None
                and asf.ndim == 2
                and asf.dtype in (torch.int32, torch.uint8)
                and mp31_gemm_musa.m_grouped_fp8_mxfp4_gemv_musa(aq, asf, bq, b_sf, m_indices, d, allow_large=capturing)
            ):
                return
        elif not isinstance(a, tuple) and a.dtype == torch.bfloat16 and mp31_gemm_musa.m_grouped_mxfp4_gemv_musa(a, bq, b_sf, m_indices, d, allow_large=capturing):
            return
    if use_tc_graph and is_mxfp4_b and isinstance(a, tuple) and recipe_a == (1, 32):
        from deepinfer.musa_ops.kernels import mxfp4_grouped_triton_musa

        if mxfp4_grouped_triton_musa.m_grouped_fp8_mxfp4_swar_tc_graph_musa(
            a[0], a[1], bq, b_sf, m_indices, d, _TL_LAYER_LIST if _TL_LAYER_TRACE else None
        ):
            if _TL_LAYER_TRACE and len(_TL_LAYER_LIST) < 200:
                _TL_LAYER_LIST.append(("ok", int(a[0].shape[0]), int(bq.shape[1]), int(bq.shape[2]) * 2, int(d.shape[1])))
            return
        if _TL_LAYER_TRACE and len(_TL_LAYER_LIST) < 200:
            _TL_LAYER_LIST.append(("fallback", int(a[0].shape[0]), int(bq.shape[1]), int(bq.shape[2]) * 2))
    # `a` may be an fp8 activation with its block scales (deep_ep dispatch payload); dequantize the
    # whole matrix once so every expert slice is bf16 like the weight slice.
    if isinstance(a, tuple):
        a = _dequant(a, recipe_a[0], recipe_a[1], dt)
    if a.shape[0] == 0:
        return
    if (
        use_psum_layout
        and dt == torch.bfloat16
        and a.dtype == torch.bfloat16
        and a.device.type == "musa"
        and (int(a.shape[0]) <= 256 or (capturing and int(a.shape[0]) <= 4096))
        and b_sf is not None
        and not is_seq
        and bq.ndim == 3
        and b_sf.ndim == 3
        and recipe_b == (1, 32)
        and b_sf.dtype in (torch.int32, torch.uint8)
        and (_is_fp4(bq[0], b_sf[0]) or bq.dtype == torch.uint8)
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        if use_tc_graph:
            from deepinfer.musa_ops.kernels import mxfp4_grouped_triton_musa

            if mxfp4_grouped_triton_musa.m_grouped_mxfp4_tc_graph_musa(a, bq, b_sf, m_indices, d):
                return

        if mp31_gemm_musa.m_grouped_mxfp4_gemv_musa(a, bq, b_sf, m_indices, d, allow_large=capturing):
            return
    if (
        _TRITON_GROUPED_FP4_ON
        and use_psum_layout
        and dt == torch.bfloat16
        and a.dtype == torch.bfloat16
        and a.device.type == "musa"
        and int(a.shape[0]) > 64
        and b_sf is not None
        and not is_seq
        and bq.ndim == 3
        and b_sf.ndim == 3
        and recipe_b == (1, 32)
        and b_sf.dtype == torch.int32
        and (_is_fp4(bq[0], b_sf[0]) or bq.dtype == torch.uint8)
    ):
        from deepinfer.musa_ops.kernels.mxfp4_grouped_triton_musa import m_grouped_mxfp4_gemm_triton

        if m_grouped_mxfp4_gemm_triton(a, bq, b_sf, m_indices, d):
            return
    if (
        not capturing
        and use_psum_layout
        and dt == torch.bfloat16
        and a.dtype == torch.bfloat16
        and a.device.type == "musa"
        and int(a.shape[0]) > 256
        and b_sf is not None
        and not is_seq
        and bq.ndim == 3
        and b_sf.ndim == 3
        and recipe_b == (1, 32)
        and b_sf.dtype in (torch.int32, torch.uint8)
        and (_is_fp4(bq[0], b_sf[0]) or bq.dtype == torch.uint8)
        and _PREFILL_GROUPED_MM_ON
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa, mxfp4_grouped_triton_musa

        w_bf16 = mxfp4_grouped_triton_musa._get_grouped_w_bf16_scratch(
            int(bq.shape[0]), int(d.shape[1]), int(a.shape[1]), a.device
        )
        if mp31_gemm_musa.dequant_mxfp4_active_bf16_musa(bq, b_sf, m_indices, w_bf16, int(a.shape[0])):
            offs = m_indices.to(torch.int32).contiguous()
            a_c = a.contiguous()
            res = torch._grouped_mm(a_c, w_bf16.transpose(1, 2), offs=offs, out_dtype=torch.bfloat16)
            d.copy_(res)
            return
    bq_dev = bq[0].device if is_seq else bq.device
    if b_sf is not None and not is_seq and bq.ndim == 3:
        is_fp4_b = _is_fp4(bq[0], b_sf[0]) or (bq.dtype == torch.uint8)
        w_cols = int(bq.shape[2]) * (2 if is_fp4_b else 1)
        w_buf = _get_w_buf(int(bq.shape[1]), w_cols, dt, bq_dev)
        get_bg = lambda g: _dequant((bq[g], b_sf[g]), recipe_b[0], recipe_b[1], dt, out=w_buf)
    else:
        get_bg = lambda g: bq[g] if b_sf is None else _dequant((bq[g], b_sf[g]), recipe_b[0], recipe_b[1], dt)
    E = len(bq) if is_seq else int(bq.shape[0])
    if use_psum_layout:
        start = 0
        for g, end in enumerate(m_indices.tolist()):
            if end > start and g < E:
                bf16_gemm_nt(a[start:end], get_bg(g), d[start:end], None)
            start = end
        return
    groups: dict[int, list[int]] = {}
    for row_i, g in enumerate(m_indices.tolist()):
        if 0 <= g < E:
            groups.setdefault(g, []).append(row_i)
    for g, rows in groups.items():
        idx = torch.tensor(rows, dtype=torch.long, device=a.device)
        tmp = torch.empty((len(rows), d.shape[1]), dtype=d.dtype, device=d.device)
        bf16_gemm_nt(a.index_select(0, idx), get_bg(g), tmp, None)
        d.index_copy_(0, idx, tmp)


def m_grouped_bf16_gemm_nt_contiguous(a: torch.Tensor, b: torch.Tensor, d: torch.Tensor, m_indices: torch.Tensor,
                                      use_psum_layout: bool = False, expected_m_for_psum_layout: int | None = None, **kwargs: Any) -> None:
    _grouped_gemm_impl(a, b, None, d, m_indices, use_psum_layout, (1, 32), d.dtype)


def m_grouped_fp8_fp4_gemm_nt_contiguous(a: Any, b: Any, d: torch.Tensor, m_indices: torch.Tensor, recipe_a: tuple[int, int] = (1, 32),
                                         recipe_b: tuple[int, int] = (1, 32), use_psum_layout: bool = False, expected_m_for_psum_layout: int | None = None, **kwargs: Any) -> None:
    dt = torch.float32 if d.dtype == torch.float32 else torch.bfloat16
    bq, b_sf = b if isinstance(b, tuple) else (b, None)
    _grouped_gemm_impl(a, bq, b_sf, d, m_indices, use_psum_layout, recipe_b, dt, recipe_a)


def transform_weights_for_mega_moe(src_l1: Any, src_l2: Any) -> tuple[Any, Any]:
    return src_l1, src_l2


def fp8_einsum(expr: str, a: Any, b: Any, d: Any, recipe: tuple[int, int, int] = (1, 1, 32), **kwargs: Any) -> None:
    gm, gn, gk = recipe
    dev = (a[0] if isinstance(a, tuple) else a).device
    if (
        expr in ("bhr,hdr->bhd", "bhd,hdr->bhr")
        and dev.type == "musa"
        and _FAST_EINSUM_ON
    ):
        dt = (d[0].dtype if isinstance(d, tuple) else d.dtype)
        calc_dt = torch.float32 if dt == torch.float32 else torch.bfloat16
        res: torch.Tensor | None = None
        if (
            expr == "bhr,hdr->bhd"
            and _FAST_EINSUM_DEC_ON
            and calc_dt == torch.bfloat16
            and gm == 1
            and gn == 1
            and gk == 32
            and isinstance(a, tuple)
            and isinstance(b, tuple)
            and isinstance(d, tuple)
            and len(a) == 2
            and len(b) == 2
            and len(d) == 2
            and isinstance(a[0], torch.Tensor)
            and a[0].ndim == 3
            and 0 < int(a[0].shape[0]) <= 8
            and int(a[0].shape[2]) == 512
        ):
            from deepinfer.musa_ops.kernels import mp31_gemm_musa

            if mp31_gemm_musa.fp8_einsum_decode_musa(a[0], a[1], b[0], b[1], d[0], d[1], amax_min=1e-12):
                return
        if (
            _FAST_EINSUM_V2_ON
            and calc_dt == torch.bfloat16
            and gm == 1
            and gk == 32
            and isinstance(a, tuple)
            and len(a) == 2
            and isinstance(a[0], torch.Tensor)
            and isinstance(a[1], torch.Tensor)
            and a[0].ndim == 3
            and a[0].shape[0] > 0
        ):
            from deepinfer.musa_ops.kernels import mp31_gemm_musa

            t_a, h_a, k_in = int(a[0].shape[0]), int(a[0].shape[1]), int(a[0].shape[2])
            ab_t = torch.empty((h_a, t_a, k_in), dtype=torch.bfloat16, device=dev)
            if mp31_gemm_musa.dequant_fp8_transpose01_bf16_musa(a[0], a[1], ab_t):
                bb = _dequant(b, gn, gk, calc_dt)
                rhs_ok = bb.ndim == 3 and bb.dtype == torch.bfloat16 and int(bb.shape[0]) == h_a and (
                    (expr == "bhr,hdr->bhd" and int(bb.shape[2]) == k_in)
                    or (expr == "bhd,hdr->bhr" and int(bb.shape[1]) == k_in)
                )
                if rhs_ok:
                    rhs = bb.transpose(1, 2) if expr == "bhr,hdr->bhd" else bb
                    res_t = torch.empty((h_a, t_a, int(rhs.shape[2])), dtype=torch.bfloat16, device=dev)
                    torch.bmm(ab_t, rhs, out=res_t)
                    if isinstance(d, tuple):
                        out_q, out_sf = d
                        if mp31_gemm_musa.transpose01_cast_fp8_ue8m0_musa(res_t, out_q, out_sf, amax_min=1e-12):
                            return
                        res = res_t.transpose(0, 1)
                    else:
                        out_view = res_t.transpose(0, 1)
                        d.copy_(out_view if d.dtype == torch.bfloat16 else out_view.to(d.dtype))
                        return
        if res is None:
            ab = _dequant(a, gm, gk, calc_dt)
            bb = _dequant(b, gn, gk, calc_dt)
            if ab.ndim == 3 and bb.ndim == 3 and ab.dtype == calc_dt and bb.dtype == calc_dt:
                res = (
                    torch.bmm(ab.transpose(0, 1), bb.transpose(1, 2)).transpose(0, 1)
                    if expr == "bhr,hdr->bhd"
                    else torch.bmm(ab.transpose(0, 1), bb).transpose(0, 1)
                )
        if res is not None:
            if isinstance(d, tuple):
                out_q, out_sf = d
                if gk == 32 and out_sf.dtype == torch.int32 and out_q.dtype == torch.float8_e4m3fn and (res.shape[-1] & 31) == 0 and res.numel() > 0:
                    from deepinfer.musa_ops.kernels import mp31_gemm_musa

                    fast = mp31_gemm_musa.per_token_cast_fp8_ue8m0_musa(
                        res.reshape(-1, int(res.shape[-1])),
                        use_tma_aligned_col_major_sf=False,
                        use_packed_ue8m0=True,
                        pad_zero=False,
                        amax_min=1e-12,
                    )
                    if fast is not None:
                        fq, fsf = fast
                        if tuple(fq.reshape(*out_q.shape).shape) == tuple(out_q.shape) and tuple(fsf.reshape(*out_sf.shape).shape) == tuple(out_sf.shape):
                            out_q.copy_(fq.reshape(*out_q.shape))
                            out_sf.copy_(fsf.reshape(*out_sf.shape))
                            return
                res = res.float()
                blk = res.view(*res.shape[:-1], res.shape[-1] // gk, gk)
                exp = torch.ceil(torch.log2(blk.abs().amax(dim=-1).clamp(min=1e-12) / 448.0)).to(torch.int32).clamp(-126, 127)
                sf_p2 = ue8m0_lut(res.device)[(exp + 127).long()]
                out_q.copy_((blk / sf_p2.unsqueeze(-1)).reshape_as(res).to(out_q.dtype))
                mn = int(res.numel() // res.shape[-1])
                out_sf.copy_(transform_sf_into_required_layout(sf_p2.reshape(mn, -1), mn, int(res.shape[-1]), recipe=recipe)
                             .reshape(*out_sf.shape))
                return
            d.copy_(res if res.dtype == d.dtype else res.to(d.dtype))
            return

    res = torch.einsum(expr, _dequant(a, gm, gk, torch.float32), _dequant(b, gn, gk, torch.float32))
    if isinstance(d, tuple):
        out_q, out_sf = d
        blk = res.view(*res.shape[:-1], res.shape[-1] // gk, gk)
        exp = torch.ceil(torch.log2(blk.abs().amax(dim=-1).clamp(min=1e-12) / 448.0)).to(torch.int32).clamp(-126, 127)
        sf_p2 = ue8m0_lut(res.device)[(exp + 127).long()]
        out_q.copy_((blk / sf_p2.unsqueeze(-1)).reshape_as(res).to(out_q.dtype))
        # `res` may be 3-D ("bhr,hdr->bhd"); the sf layout helper keys on (mn, k), so fold the
        # leading dims into mn and un-flatten afterwards.
        mn = int(res.numel() // res.shape[-1])
        out_sf.copy_(transform_sf_into_required_layout(sf_p2.reshape(mn, -1), mn, int(res.shape[-1]), recipe=recipe)
                     .reshape(*out_sf.shape))
    else:
        d.copy_(res.to(d.dtype))


def bf16_mega_gate(
    hidden_states: torch.Tensor, weight: torch.Tensor, *, num_topk: int = 8, use_shared_as_routed: bool = False,
    num_shared_experts: int = 0, routed_scaling_factor: float = 1.0, ep_rank: int = 0, mask: torch.Tensor | None = None,
    bias: torch.Tensor | None = None, image_bias: torch.Tensor | None = None, image_token_mask: torch.Tensor | None = None,
    force_random: bool = False, to_physical_map: torch.Tensor | None = None, logical_count: torch.Tensor | None = None,
    scoring_func: str = "sqrtsoftplus", out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    del use_shared_as_routed, num_shared_experts
    t_full, n_routed = int(hidden_states.shape[0]), int(weight.shape[0])
    dev = hidden_states.device
    if t_full == 0:
        idx = torch.empty((0, num_topk), dtype=torch.int32, device=dev)
        w = torch.empty((0, num_topk), dtype=torch.float32, device=dev)
        if out is not None:
            out[0].copy_(idx); out[1].copy_(w); return out
        return idx, w
    if (
        hidden_states.device.type == "musa"
        and _FAST_GATE_ON
        # mp31 gate_topk_post's kernel faults on prefill graph replay (pfg94..97); the prefill capture runs
        # the torch fallback instead. Decode captures keep the fast path (flag is set only while capturing
        # prefill graphs), eager steps are unaffected.
        and os.environ.get("DEEPINFER_MUSA_PPF_FALLBACK_GATE", "0") == "0"
        and num_topk <= n_routed
        and num_topk <= 16
        and n_routed <= 512
        and scoring_func in ("sqrtsoftplus", "sigmoid")
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        if mp31_gemm_musa.is_available():
            logits_in: torch.Tensor | None = None
            if t_full <= 64 and hidden_states.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16:
                l_buf = _get_w_buf(t_full, n_routed, torch.float32, dev)
                if mp31_gemm_musa.bf16_gemv_f32_musa(hidden_states, weight, l_buf):
                    logits_in = l_buf
            elif (
                t_full > 64
                and hidden_states.dtype == torch.bfloat16
                and weight.dtype == torch.bfloat16
                and _FAST_GATE_BF16_MM_ON
            ):
                hs_2d = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
                logits_in = torch.mm(hs_2d, weight.t())
            if logits_in is None:
                logits_in = torch.matmul(hidden_states.float(), weight.float().t())
            idx_t = out[0] if (out is not None and out[0].dtype in (torch.int32, torch.int64) and tuple(out[0].shape) == (t_full, num_topk)) else torch.empty((t_full, num_topk), dtype=torch.int32, device=dev)
            w_t = out[1] if (out is not None and out[1].dtype in (torch.float32, torch.bfloat16) and tuple(out[1].shape) == (t_full, num_topk)) else torch.empty((t_full, num_topk), dtype=torch.float32, device=dev)
            fr_t = force_random if isinstance(force_random, torch.Tensor) else None
            if mp31_gemm_musa.gate_topk_post_musa(
                logits_in, num_topk, scoring_func, float(routed_scaling_factor), int(ep_rank),
                bias, image_bias, image_token_mask, mask, fr_t,
                to_physical_map, logical_count, idx_t, w_t,
            ):
                if out is not None:
                    if idx_t is not out[0]:
                        out[0].copy_(idx_t.to(out[0].dtype))
                    if w_t is not out[1]:
                        out[1].copy_(w_t.to(out[1].dtype))
                    return out
                return idx_t, w_t
    logits = torch.matmul(hidden_states.float(), weight.float().t())
    scores = torch.sqrt(F.softplus(logits)) if scoring_func == "sqrtsoftplus" else torch.sigmoid(logits)
    sel = scores + bias.float() if bias is not None else scores
    if image_bias is not None and image_token_mask is not None:
        sel = torch.where(image_token_mask.bool().unsqueeze(-1), scores + image_bias.float(), sel)
    if num_topk <= n_routed:
        idx = torch.topk(sel, num_topk, dim=-1, largest=True, sorted=True).indices
    else:
        idx = torch.sort(sel, dim=-1, descending=True, stable=True).indices[:, :num_topk]
    w_raw = scores.gather(-1, idx)
    if isinstance(force_random, torch.Tensor) and force_random.numel() > 0:
        rm = force_random.bool().unsqueeze(-1)
        tok_r = torch.arange(t_full, device=dev, dtype=torch.int64).unsqueeze(1)
        lane_r = torch.arange(num_topk, device=dev, dtype=torch.int64).unsqueeze(0)
        rand_idx = (tok_r * 7 + lane_r + int(ep_rank) * 13) % max(n_routed, 1)
        idx = torch.where(rm, rand_idx, idx)
        w_raw = torch.where(rm, torch.ones_like(w_raw), w_raw)
    w = (w_raw / (w_raw.sum(dim=-1, keepdim=True) + 1e-20)) * routed_scaling_factor
    if mask is not None:
        m_b = mask.bool().unsqueeze(-1)
        idx = torch.where(m_b, idx, -1)
        w = torch.where(m_b, w, 0.0)
    if to_physical_map is not None and logical_count is not None:
        tok_ids = torch.arange(t_full, device=dev, dtype=torch.int64).unsqueeze(1)
        lg_safe = idx.clamp(min=0)
        cnt = logical_count[lg_safe].to(torch.int64).clamp(min=1)
        dup = (int(ep_rank) + tok_ids * 23333) % cnt
        mapped = to_physical_map[lg_safe, dup].to(idx.dtype)
        idx = torch.where(idx >= 0, mapped, idx)
    if out is not None:
        out[0].copy_(idx.to(out[0].dtype))
        out[1].copy_(w.to(out[1].dtype))
        return out
    return idx.to(torch.int32), w.to(torch.float32)


def _mega_moe(out, gate_up_weights, down_weights, sym_buffer, shared_l1_weights=None, shared_l2_weights=None,
              cumulative_local_expert_recv_stats=None, activation="swiglu", activation_clamp=None, fast_math=True, is_fp8=False):
    if sym_buffer.group is not None and hasattr(sym_buffer.group, "size") and sym_buffer.group.size() > 1:
        raise NotImplementedError("deep_gemm mega_moe multi-rank requires P5 EP path")
    T = out.shape[0]; x = sym_buffer.x[:T].float()
    idx, w = sym_buffer.topk_idx[:T].long(), sym_buffer.topk_weights[:T].float()
    w1 = _dequant(gate_up_weights, 32, 32, torch.float32) if is_fp8 else gate_up_weights.float()
    w2 = _dequant(down_weights, 32, 32, torch.float32) if is_fp8 else down_weights.float()
    acc = torch.zeros_like(x)
    for k_slot in range(idx.shape[1]):
        for t in range(T):
            e = int(idx[t, k_slot].item())
            if e >= 0:
                g, u = (x[t] @ w1[e].t()).chunk(2, dim=-1)
                act = F.silu(g) * u
                if activation_clamp is not None: act = act.clamp(max=activation_clamp)
                acc[t] += w[t, k_slot] * (act @ w2[e].t())
    if shared_l1_weights is not None and shared_l2_weights is not None:
        sw1 = _dequant(shared_l1_weights, 32, 32, torch.float32) if is_fp8 else shared_l1_weights.float()
        sw2 = _dequant(shared_l2_weights, 32, 32, torch.float32) if is_fp8 else shared_l2_weights.float()
        g, u = (x @ sw1.t()).chunk(2, dim=-1); acc += (F.silu(g) * u) @ sw2.t()
    out.copy_(acc.to(out.dtype))


def _run_shared_expert_for_mega_moe(
    x_in: Any,
    shared_l1_weights: Any,
    shared_l2_weights: Any,
    activation_clamp: float | None,
    num_tokens: int,
    device: torch.device,
) -> torch.Tensor | None:
    if num_tokens <= 0 or shared_l1_weights is None or shared_l2_weights is None:
        return None
    from deepinfer.musa_ops.shims import tile_kernels_shim as tk_s

    sl1_w = shared_l1_weights[0] if isinstance(shared_l1_weights, tuple) else shared_l1_weights
    sl2_w = shared_l2_weights[0] if isinstance(shared_l2_weights, tuple) else shared_l2_weights
    h_inter = torch.empty((num_tokens, int(sl1_w.shape[0])), dtype=torch.bfloat16, device=device)
    # Keep c=None so fp8_fp4_gemm_nt dispatches the fast fp8_block_gemv_musa kernel during Decode.
    if isinstance(shared_l1_weights, tuple):
        fp8_fp4_gemm_nt(x_in, shared_l1_weights, h_inter, c=None, recipe=(1, 1, 32))
    else:
        x_bf16 = _dequant(x_in, 1, 32, torch.bfloat16) if isinstance(x_in, tuple) else x_in
        bf16_gemm_nt(x_bf16, shared_l1_weights, h_inter, c=None)

    down_in = tk_s.swiglu_forward_and_per_token_cast(
        h_inter,
        fmt="e4m3",
        num_per_channels=32,
        use_tma_aligned_col_major_sf=True,
        round_sf=True,
        use_packed_ue8m0=True,
        clamp_value=activation_clamp,
    )
    shared_out = torch.empty((num_tokens, int(sl2_w.shape[0])), dtype=torch.bfloat16, device=device)
    if isinstance(shared_l2_weights, tuple):
        fp8_fp4_gemm_nt(down_in, shared_l2_weights, shared_out, c=None, recipe=(1, 1, 32))
    else:
        d_bf16 = _dequant(down_in, 1, 32, torch.bfloat16) if isinstance(down_in, tuple) else down_in
        bf16_gemm_nt(d_bf16, shared_l2_weights, shared_out, c=None)
    return shared_out


def bf16_mega_moe(out, gate_up_weights, down_weights, sym_buffer, *, shared_l1_weights=None, shared_l2_weights=None, cumulative_local_expert_recv_stats=None, activation="swiglu", activation_clamp=None, fast_math=True) -> None: _mega_moe(out, gate_up_weights, down_weights, sym_buffer, shared_l1_weights, shared_l2_weights, cumulative_local_expert_recv_stats, activation, activation_clamp, fast_math, False)


def fp8_fp4_mega_moe(out, gate_up_weights, down_weights, sym_buffer, *, shared_l1_weights=None, shared_l2_weights=None, cumulative_local_expert_recv_stats=None, activation="swiglu", activation_clamp=None, fast_math=True) -> None:
    from deepinfer.musa_ops.kernels import mp31_mega_moe_musa

    is_mega_buf = isinstance(sym_buffer, mp31_mega_moe_musa.MusaMegaMoESymmBuffer)
    is_multi_rank_fallback = getattr(sym_buffer, "world", 1) > 1 and hasattr(sym_buffer, "get_fallback_ep_buffer")
    if (
        (is_mega_buf or is_multi_rank_fallback)
        and activation == "swiglu"
        and isinstance(gate_up_weights, tuple)
        and isinstance(down_weights, tuple)
    ):
        T = int(out.shape[0])
        l1_w, l1_sf = gate_up_weights
        l2_w, l2_sf = down_weights
        x_fp8 = sym_buffer.x[:T]
        x_sf = sym_buffer.x_sf[:T]
        topk_idx = sym_buffer.topk_idx[:T]
        topk_weights = sym_buffer.topk_weights[:T]

        if is_mega_buf:
            capturing = out.device.type == "musa" and hasattr(torch, "musa") and torch.musa.is_current_stream_capturing()
            use_decode = sym_buffer.resolve_use_decode(
                T, l1_w, l1_sf, l2_w, l2_sf, x_fp8, x_sf, capturing
            )
        else:
            use_decode = False

        if use_decode:
            ok = mp31_mega_moe_musa.mxfp4_mega_moe_decode(
                out,
                l1_w,
                l1_sf,
                l2_w,
                l2_sf,
                sym_buffer,
                x_fp8=x_fp8,
                x_sf=x_sf,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                activation_clamp=activation_clamp,
            )
            if ok:
                shared_out = _run_shared_expert_for_mega_moe(
                    (x_fp8, x_sf),
                    shared_l1_weights,
                    shared_l2_weights,
                    activation_clamp,
                    T,
                    out.device,
                )
                if shared_out is not None:
                    out.add_(shared_out)
                return

        # Prefill (T > 128) or fallback: route through cached EPBuffer matching mlp.py's forward flow.
        from deepinfer.musa_ops.shims import tile_kernels_shim as tk_s

        ep_buf = sym_buffer.get_fallback_ep_buffer()
        evt = ep_buf.dispatch(
            x=(x_fp8, x_sf),
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
            num_experts=sym_buffer.num_experts,
            num_max_tokens_per_rank=sym_buffer.num_max_tokens_per_rank,
            expert_alignment=get_mk_alignment_for_contiguous_layout(),
            do_cpu_sync=False,
            do_expand=True,
            use_tma_aligned_col_major_sf=True,
            defer_epilogue=True,
        )
        moe_in, _d_idx, d_w, handle = evt.current_stream_wait()
        num_expanded = int(moe_in[0].shape[0] if isinstance(moe_in, tuple) else moe_in.shape[0])
        gate_up_out = torch.empty((num_expanded, int(l1_w.shape[1])), dtype=torch.bfloat16, device=out.device)
        m_grouped_fp8_fp4_gemm_nt_contiguous(
            moe_in,
            gate_up_weights,
            gate_up_out,
            handle.psum_num_recv_tokens_per_expert,
            recipe_a=(1, 32),
            recipe_b=(1, 32),
            use_psum_layout=True,
        )
        down_in = tk_s.swiglu_forward_and_per_token_cast(
            gate_up_out,
            fmt="e4m3",
            num_per_channels=32,
            use_tma_aligned_col_major_sf=True,
            round_sf=True,
            use_packed_ue8m0=True,
            psum_num_tokens_per_expert=handle.psum_num_recv_tokens_per_expert,
            topk_weights=d_w,
            clamp_value=activation_clamp,
        )
        moe_out = torch.empty((num_expanded, int(l2_w.shape[1])), dtype=torch.bfloat16, device=out.device)
        m_grouped_fp8_fp4_gemm_nt_contiguous(
            down_in,
            down_weights,
            moe_out,
            handle.psum_num_recv_tokens_per_expert,
            recipe_a=(1, 32),
            recipe_b=(1, 32),
            use_psum_layout=True,
        )
        shared_out = _run_shared_expert_for_mega_moe(
            (x_fp8, x_sf),
            shared_l1_weights,
            shared_l2_weights,
            activation_clamp,
            T,
            out.device,
        )
        comb_evt = ep_buf.combine(
            x=moe_out,
            handle=handle,
            bias=shared_out,
            defer_epilogue=True,
        )
        combined, _ = comb_evt.current_stream_wait()
        if T > 0:
            out.copy_(combined)
        return

    _mega_moe(out, gate_up_weights, down_weights, sym_buffer, shared_l1_weights, shared_l2_weights, cumulative_local_expert_recv_stats, activation, activation_clamp, fast_math, True)
def mega_mhc(
    x, residual, prev_pre_mix, post_mix, comb_res_mix, *, fn, mix_scales, mix_bases,
    hc_mult, hc_norm_eps, hc_pre_eps, hc_post_scale, sinkhorn_eps, num_sinkhorn_iters,
    rmsnorm_weight, rmsnorm_eps, rmsnorm_scale, new_residual, new_prev_mix, new_post_mix,
    new_comb_res_mix, y_bf16, y_fp8=None, y_gemm_sf=None, y_routed_sf=None,
    y_shared_sf=None, shared_sf_block_m=0,
) -> None:
    T, D = int(x.shape[0]), int(x.shape[1])
    if T == 0:
        return
    eff_sf = y_gemm_sf if y_gemm_sf is not None else y_routed_sf
    if (
        x.device.type == "musa"
        and _MEGA_MHC_ON
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        if mp31_gemm_musa.mega_mhc_musa(
            x, residual, prev_pre_mix, post_mix, comb_res_mix,
            fn, mix_scales, mix_bases,
            hc_mult, hc_norm_eps, hc_pre_eps, hc_post_scale, sinkhorn_eps, num_sinkhorn_iters,
            rmsnorm_weight, rmsnorm_eps, rmsnorm_scale,
            new_residual, new_prev_mix, new_post_mix, new_comb_res_mix,
            y_bf16, y_fp8=y_fp8, y_gemm_sf=eff_sf,
        ):
            return

    from deepinfer.musa_ops.shims import tile_kernels_mhc_shim as mhc_s
    from deepinfer.musa_ops.shims import tile_kernels_shim as tk_s

    mhc_s.mhc_post_fwd(x, residual, post_mix, comb_res_mix, out=new_residual)
    nr_2d = new_residual.reshape(T, hc_mult * D)
    n_splits = 16
    out_mul_spl = torch.empty((n_splits, T, fn.shape[0]), dtype=torch.float32, device=x.device)
    sq_spl = torch.empty((n_splits, T), dtype=torch.float32, device=x.device)
    tf32_hc_prenorm_gemm(nr_2d, fn, out_mul_spl, sq_spl, n_splits=n_splits)
    om = torch.empty((T, fn.shape[0]), dtype=torch.float32, device=x.device)
    osq = torch.empty((T,), dtype=torch.float32, device=x.device)
    mixes = torch.empty((T, fn.shape[0]), dtype=torch.float32, device=x.device)
    mhc_s.mhc_reduce_partials_and_rmsnorm_fwd(out_mul_spl, sq_spl, om, osq, mixes, hc_mult * D, hc_norm_eps, n_splits)
    pre_tmp = new_prev_mix.squeeze(-1) if (new_prev_mix is not None and new_prev_mix.ndim == 3) else (
        new_prev_mix if new_prev_mix is not None else torch.empty((T, hc_mult), dtype=torch.float32, device=x.device)
    )
    po_tmp = new_post_mix.squeeze(-1) if new_post_mix.ndim == 3 else new_post_mix
    comb_in = torch.empty((T, hc_mult * hc_mult), dtype=torch.float32, device=x.device)
    mhc_s.mhc_pre_split_mixes_fwd(mixes, mix_scales, mix_bases, pre_tmp, po_tmp, comb_in, hc_post_scale, hc_pre_eps)
    mhc_s.mhc_sinkhorn_fwd(comb_in.view(T, hc_mult, hc_mult), new_comb_res_mix, num_sinkhorn_iters, sinkhorn_eps)
    pre_to_apply = prev_pre_mix if prev_pre_mix is not None else pre_tmp
    layer_in = torch.empty((T, D), dtype=x.dtype, device=x.device)
    mhc_s.mhc_pre_apply_mix_fwd(new_residual, pre_to_apply, layer_in)

    if y_fp8 is None:
        if x.device.type == "musa":
            from deepinfer.musa_ops.kernels import mp31_gemm_musa

            dum = torch.empty(0, device=x.device)
            if mp31_gemm_musa.rmsnorm_fp8_musa(
                layer_in.unsqueeze(0), rmsnorm_weight, float(rmsnorm_eps), float(rmsnorm_scale),
                False, dum, dum, y_bf16, False, False, False, dum, False, dum, 0, dum, 0,
            ):
                return
        li_f = layer_in.float()
        rstd = torch.rsqrt(li_f.pow(2).mean(dim=-1, keepdim=True) + float(rmsnorm_eps))
        y_bf16.copy_((li_f * rstd * (rmsnorm_weight.float() * float(rmsnorm_scale))).to(y_bf16.dtype))
        return

    from deepinfer.musa_ops.kernels import mp31_gemm_musa

    norm_b = y_bf16 if y_bf16 is not None else torch.empty((T, D), dtype=torch.bfloat16, device=x.device)
    dum = torch.empty(0, device=x.device)
    ok_norm = (
        x.device.type == "musa"
        and mp31_gemm_musa.rmsnorm_fp8_musa(
            layer_in.unsqueeze(0), rmsnorm_weight, float(rmsnorm_eps), float(rmsnorm_scale),
            False, dum, dum, norm_b, False, False, False, dum, False, dum, 0, dum, 0,
        )
    )
    if not ok_norm:
        li_f = layer_in.float()
        rstd = torch.rsqrt(li_f.pow(2).mean(dim=-1, keepdim=True) + float(rmsnorm_eps))
        norm_b.copy_((li_f * rstd * (rmsnorm_weight.float() * float(rmsnorm_scale))).to(torch.bfloat16))
    use_col_major = eff_sf is not None and eff_sf.stride(0) == 1 and eff_sf.stride(1) != 1
    q_res = tk_s.per_token_cast(
        norm_b, "e4m3", 32,
        use_tma_aligned_col_major_sf=use_col_major,
        round_sf=True,
        use_packed_ue8m0=True,
    )
    y_fp8.copy_(q_res[0])
    if y_gemm_sf is not None:
        y_gemm_sf.copy_(q_res[1].view(y_gemm_sf.dtype).reshape_as(y_gemm_sf))
    if y_routed_sf is not None:
        y_routed_sf.copy_(q_res[1].view(y_routed_sf.dtype).reshape_as(y_routed_sf))
# ---------------------------------------------------------------------------------------------
# T13k3: the four ``*_mqa_logits`` entries + their three schedule-metadata producers.
#
# Route: CPU/NumPy reference + H2D. The packed payload (e2m1 nibbles, e4m3 bytes, ue8m0 codes) is
# read on the host, the whole score runs in numpy fp64, and only the bf16 result is copied back.
# Reason (AGENTS.md §2.15, measured during T13k2): on this torch_musa build a device-side
# ``view(float8)`` mis-reads codes 0xBB-0xF7, ``to(int32)`` on a float8 tensor *reinterprets by
# value*, tensors assembled with element-wise ``reshape``/``index_select`` keep stale contents, and
# ``expand``+``reshape`` does not broadcast. Every one of those steps is gone from this path; the
# host precedent is ``HostEngramBuffer`` (CPU gather + H2D, green since T9b). ``to-be-GPU-ized``,
# see ``docs/musa/SLOW_OPS_BACKLOG.md``.
#
# Contract read from the only caller (upstream 8b16149 ``models/v4_modules/index_attn.py``; the
# upstream CUDA kernel is not in the tree, so nothing below is reconstructed from kernel memory):
#   kv      (k_q[K,D] (e4m3 | packed e2m1 int8), k_sf[K,D/32] ue8m0 codes). The row index is the
#           *global* key index that ks/ke address (prefill K is the gathered compressed index-K,
#           index_attn.py:_load_prefill_kv).
#   q       (q_q[T,H,D], q_sf[T,H,D/32]); decode passes q.unsqueeze(1) -> [T,1,H,D]. Row i is query
#           row i of the chunk; a row scores *all* keys of its own sequence (MQA: no KV split).
#   kv_cache uint8[n_blocks, block_size, 1, bytes_per_token], FP4_INDEX_KV_FORMAT (cache_common.py:
#           token_interleaved=False and e2m1/scales 128/32: D/2 payload bytes then D/32 ue8m0 bytes
#           per token record, block-aligned block stride). Slot numbering is
#           slot = block_tables[b] * block_size + offset; a -1 table entry is an absent page
#           (flash_mla_utils.convert_kv_index encodes the topk indices exactly this way).
#   weights bf16[T,H]. index_attn.py:56 states the logits are ``relu(q@k) * weights``; relu applies
#           per head before the weighted sum (symmetric weights cancel the seeded-bias reading in
#           which ``0.5*(s+|s|)`` is an identity wrt the topk; a post-relu on the weighted sum
#           degenerates for the same reason).
#   ks/ke   int32[T]: the row's key window is [ks, ke) and klen = ke - ks (input_metadata.py:369).
#   out     bf16[T, klen_max] dense, or bf16[T, width] with candidate blocks, where block
#           b >= floor(klen / candidate_block_size) of the row is invalid (index_attn.py:279-281,
#           candidate_block_max). Columns outside a row's valid window are *unspecified* for the
#           caller (topk receives ``end=``); they are filled with ``_MQA_NEG``.
# ---------------------------------------------------------------------------------------------
_MQA_NEG = -1.0e30
_MQA_WORD = 32          # payload values covered by one ue8m0 code
# T13k5b: the score is evaluated over key blocks of at most this many keys. Pass 1 keeps only
# ``[T, topk]`` of indices and sums, pass 2 re-forms each block's keys and gathers those rows, so
# the peak host array is one block of keys (b*best) instead of ``[T, N, D]`` for the whole call.
# Key order, block boundaries and the reduction order over ``h`` are unchanged.
_MQA_KEY_BLOCK = 512
_MQA_TOPK = 64
# T13k7: key columns per score block. The score peak is one block of ``[T, H, block]`` fp32
# (4096*8*512*4 = 64 MiB at T=4096), so the kernel-size blocking of T13k5b is kept.
_MQA_SCORE_BLOCK = 512
# Query rows per matmul in the prefill score: the (row, head) pairs of 512 rows already leave BLAS a
# 4096x128 operand, and a larger block only grows the per-row key gather.
_MQA_ROW_BLOCK = 512
# Host CPU threads for the score matmuls (torch CPU = multi-threaded BLAS). Measured T13k7 on the
# EPYC 9T34 of worker32093, T13k3 sizing: the bare ([T*H, D] x [D, K]) product is 415 ms on one
# thread and 115 ms on 16, and the whole dense block score 3658 ms / 1 thread, 2829 / 4, 2677 / 8,
# 2572 / 16, 2529 / 32, 2537 / 64 — so 32 is the knee. Eight ranks share the 256-thread box (8 x 32
# = 256); DEEPINFER_MQA_THREADS overrides it. `_MQA_THREADS_PREV` remembers the setting this shim
# applied, so a caller that configured torch itself is restored on the way out.
_MQA_THREADS = max(1, int(os.environ.get("DEEPINFER_MQA_THREADS", "32")))
_MQA_THREADS_PREV: list = [None]

# Per-call arguments the upstream kernel reads from its schedule metadata, which the empty
# replacement schedule does not carry. ``index_attn.py`` stashes the candidate ids right before
# every call that consumes them; block tables and the index head dim are only produced by the
# decode path, so they are recorded by ``MQA`` itself (and by the decode call as a fallback).
_MQA_BT: list = [None]     # block_tables [int32, T x max_blocks] of the current decode call
_MQA_CAND: list = [None]   # candidate block ids [int32, T x n_candidate_blocks] of the current call
_MQA_DIM: list = [None]    # index head dim of the current call (MQA.head_dim), else None
# T13P: the same ids archived under the schedule they were produced for. The caller hands the
# schedule object back to the sparse entries, so those entries read the ids of *that* schedule
# rather than the last call's, which a cross-layer candidate rewrite can turn stale. The schedule is
# its own key: the producers return an empty tensor and the caller's cache holds that very object.
# An empty schedule (a caller outside ``index_attn.py``) falls back to ``_MQA_CAND``. The archive
# stays bounded because a key repeats instead of accumulating; ``index_attn.py`` drops a stale entry
# when the candidate source clears the schedule cache.
_MQA_CAND_BY_KEY: dict = {}
_MQA_PAGED_SPARSE_META: dict = {}
_MQA_SPARSE_LAST: list = [None]


def _mqa_cand(schedule_metadata: Any = None) -> Any:
    """Candidate ids archived for ``schedule_metadata``, else the last ids recorded by the caller."""
    if isinstance(schedule_metadata, torch.Tensor) and schedule_metadata.numel() == 0:
        archived = _MQA_CAND_BY_KEY.get(schedule_metadata)
        if archived is not None:
            return archived
    return _MQA_CAND[0]


_MQA_E4M3_EXP = (2.0 ** -7, 2.0 ** -6, 2.0 ** -5, 2.0 ** -4, 2.0 ** -3, 2.0 ** -2, 2.0 ** -1, 2.0 ** 0,
                 2.0 ** 1, 2.0 ** 2, 2.0 ** 3, 2.0 ** 4, 2.0 ** 5, 2.0 ** 6, 2.0 ** 7, 2.0 ** 8)
_MQA_E4M3_MIN_SUB = 2.0 ** -9


def _mqa_e4m3_lut() -> tuple:
    """e4m3fn byte -> value: sign, 4-bit exponent (bias 7), 3-bit mantissa; 0x7F/0xFF are NaN.
    Every step is parenthesised: an unparenthesised ``* 2.0 ** -6`` binds as ``*(2.0 ** (-6 if ...))``."""
    out = []
    for c in range(256):
        sign = -1.0 if c & 0x80 else 1.0
        e, m = (c >> 3) & 0xF, c & 7
        if (c & 0x7F) == 0x7F:
            out.append(float("nan"))
        elif e == 0:
            out.append(sign * m * _MQA_E4M3_MIN_SUB)                  # subnormal, m * 2**-9 = (m/8) * 2**-6
        else:
            out.append(sign * (1.0 + m / 8.0) * _MQA_E4M3_EXP[e])    # normal, 2**(e-7) from a table
    return tuple(out)


_MQA_E4M3_LUT = _mqa_e4m3_lut()
_MQA_FP4_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
# value -> e4m3 code, for a float8 payload handed over as values (``_mqa_code_byte``). The nearest
# code within half a grid step wins; -0 kept its own code but folds onto +0 here, which is exact.
_MQA_CODE_OF: dict = {}
for _c, _v in enumerate(_MQA_E4M3_LUT):
    if _v == _v:
        _MQA_CODE_OF.setdefault(float(_v), _c)


_MQA_F32 = np.float32
_MQA_CODE_KEYS = np.array(sorted(_MQA_CODE_OF), dtype=np.float32)
_MQA_CODE_VALS = np.array([_MQA_CODE_OF[k] for k in sorted(_MQA_CODE_OF)], dtype=np.int64)


def _MQA_POW2(code: int) -> np.float32:      # noqa: N802  (module-level table helper)
    """ue8m0 code -> 2**(code-127) as fp32: inf above the fp32 range, a bit pattern otherwise.

    ``float(2) ** (code - 127)`` (the scalar power the T13k3 reference uses) overflows to +inf on
    this build's host Python *and* on libm for code 255, so both edges are handled explicitly: the
    payload term that meets an inf would be a NaN, whereas the ue8m0 semantic for an out-of-range
    exponent is a saturated scale."""
    e = int(code) - 127
    if e > 127:
        return np.float32(np.inf)
    if e < -126:                       # below the normal range the value is 0 or a subnormal
        return np.float32(2.0 ** e)
    return np.array([((e + 127) << 23)], dtype=np.int32).view(np.float32)[0]


def _mqa_code_of(v: float) -> int:
    """Nearest e4m3 code to a payload value, exact whenever the value is on the grid."""
    i = int(np.searchsorted(_MQA_CODE_KEYS, v))
    near = [j for j in (i - 1, i) if 0 <= j < len(_MQA_CODE_KEYS)]
    return int(_MQA_CODE_VALS[min(near, key=lambda j: abs(_MQA_CODE_KEYS[j] - v))])


def _mqa_u8(x: torch.Tensor) -> torch.Tensor:
    """1-byte payload as a CPU uint8 tensor of the same shape (the value is the byte on this build's
    mapped dtypes; a ``.cpu()`` copy is exact, a *fused* ``detach().reshape().to`` is not)."""
    return _mqa_cpu(x).reshape(-1).to(torch.int64).to(torch.uint8).reshape(x.shape)


def _mqa_code_byte(x: torch.Tensor) -> np.ndarray:
    """Raw byte per element of a 1-byte payload.

    ``Tensor.view(torch.uint8)`` is not byte-faithful on this build (AGENTS.md §2.15) and numpy has
    no float8 dtype, so each element's *value* is read on the host: an ``int8``/``uint8`` container
    holds the packed code as its value, an ``e4m3`` container the value the code stands for, which
    is mapped back to its code with the decode table."""
    host = _mqa_cpu(x).reshape(-1)
    if host.dtype in (torch.uint8, torch.int8):
        # T13k7: one vectorised narrow() instead of a 4-million-element Python list (measured: the
        # list was 310 ms of a 347 ms query decode). Same bytes, same shape.
        if host.dtype is torch.uint8:
            return host.numpy().astype(np.int64, copy=True).reshape(x.shape)
        return host.to(torch.int16).numpy().astype(np.int64).reshape(x.shape)
    vals = [float(v) for v in host.to(torch.float64).tolist()]
    codes = [0x7F if v != v else _mqa_code_of(v) for v in vals]
    return np.array(codes, dtype=np.int64).reshape(x.shape)


def _mqa_decode(pay: torch.Tensor, sf: torch.Tensor | None, rows: int, dim: int, fp4: bool | None = None) -> np.ndarray:
    """Packed payload -> fp64 [rows, dim]: e4m3 bytes or e2m1 nibbles (low first) times ue8m0 code.

    ``fp4`` is stated by the caller when the payload dtype already says it (both e2m1 and e4m3 ride in
    a 1-byte container), otherwise it is inferred from the byte width against ``dim``."""
    stored = int(pay.numel()) // max(1, rows)
    if fp4 is None:
        fp4 = stored * 2 == int(dim)
    raw = _mqa_code_byte(pay).reshape(rows, stored)
    if fp4:
        vals = np.stack([raw & 0x0F, (raw >> 4) & 0x0F], axis=-1).reshape(rows, stored * 2)
        vals = np.asarray(_MQA_FP4_LUT, dtype=_MQA_F32)[vals]
    else:
        vals = np.asarray(_MQA_E4M3_LUT, dtype=_MQA_F32)[raw]
    if sf is not None:
        g = int(dim) // _MQA_WORD
        # one code row per stored row (an fp4 query passes one row per head, which repeats), and the
        # scale is built element by element: an array exponent under ``np.ldexp``/``**`` is wrong here
        raw_codes = _mqa_code_byte(sf)
        per_row = int(raw_codes.size) // max(1, rows)          # head-major rows repeat the position row
        codes = raw_codes.reshape(rows, per_row)[:, :g]
        scale = np.ones(codes.shape, dtype=_MQA_F32)
        for e in np.unique(codes):
            scale[codes == e] = float(2) ** (int(e) - 127)
        # ``g`` groups *per row*: the row's first g*32 values are already the g groups in order
        vals = vals.reshape(rows, -1, _MQA_WORD)[:, :g] * scale[:, :, None]
        vals = vals.reshape(rows, -1)
    return vals[:, : int(dim)]


def _mqa_cpu(x: torch.Tensor) -> torch.Tensor:
    """Host copy of ``x`` (blocking). ``x.detach().reshape(-1).to("cpu", non_blocking=True)`` returns
    zeros on this build; ``.to("cpu")`` over the whole tensor is exact (measured, T13k3)."""
    return x.detach().to("cpu")


def _mqa_host(x: torch.Tensor) -> np.ndarray:
    """Host float32 array of a small per-call tensor (bf16 has no numpy dtype on this build)."""
    return _mqa_cpu(x).reshape(-1).to(torch.float32).numpy()


def _mqa_kv_fp4(kv: Any) -> bool:
    """Keys are e2m1 exactly when one stored byte holds two values of the head dim (D a multiple of
    32); the payload dtype alone cannot say it, a 1-byte e4m3 payload is just as common."""
    kq, ksf = _mqa_split(kv)
    dim = _mqa_dim(None, kv)
    return _mqa_payload_dtype(kq) and (int(kq.numel()) // max(1, _mqa_rows(kq))) * 2 == dim


def _mqa_rows(x: torch.Tensor) -> int:
    """Key rows of a payload/scale pair (the payload is ``[K, D/2]`` fp4 or ``[K, D]`` e4m3)."""
    return int(x.shape[0]) if x.dim() >= 2 else int(x.numel())


def _mqa_split(x: Any) -> tuple[Any, Any]:
    return (x[0], x[1]) if isinstance(x, tuple) else (x, None)


def _mqa_payload_dtype(t: torch.Tensor) -> bool:
    """A 1-byte container carries packed fp4 (the code path in ``_mqa_decode``). ``element_size`` is
    the storage width and does not move with a dtype conversion on this build, so both are read."""
    return t.dtype in (torch.uint8, torch.int8) and t.element_size() == 1


def _mqa_q(q: Any, dim: int) -> np.ndarray:
    """Query heads [T, H, dim] fp32 from ``(q_q[T, H, D], q_sf[T, H, D/32])``.

    Every shape fact of a call is read from the scale grid, not from the payload width: an e4m3
    payload of width ``D`` and a packed e2m1 payload of width ``D/2`` both store one byte per
    ``D/32`` values, and a 1-byte container does not tell them apart.  A position owns
    ``D/32`` codes per head, so ``q_sf`` gives H, and ``q_q.numel() / (T * H)`` gives the stored
    width: ``D`` for e4m3, ``D/2`` for packed e2m1."""
    qq, qsf = _mqa_split(q)
    T = int(qq.shape[0]) if qq.dim() >= 2 else 1
    groups = max(1, int(dim) // _MQA_WORD)
    H = max(1, int(qsf.numel()) // max(1, T * groups)) if qsf is not None else 1
    stored = int(qq.numel()) // max(1, T * H)
    fp4 = stored * 2 == int(dim) and stored != int(dim)
    return _mqa_decode(qq, qsf, T * H, dim, fp4 and _mqa_payload_dtype(qq)).reshape(T, H, int(dim))


def _mqa_dim(q: Any, kv: Any, rec_bytes: int = 0) -> int:
    """D in *values*: the index head dim of the call, else the key row width, else the cache record
    width of a paged call (``rec = D/2 + D/32`` bytes for FP4_INDEX_KV_FORMAT)."""
    hd = _MQA_DIM[0]
    if hd:
        return int(hd)
    if kv is None:
        return _mqa_dim_from_rec(rec_bytes)
    kq, ksf = _mqa_split(kv)
    if ksf is not None:
        return int(ksf.numel()) // max(1, int(ksf.shape[0])) * _MQA_WORD
    stored = int(kq.numel()) // max(1, int(kq.shape[0]))
    return stored * 2 if _mqa_payload_dtype(kq) else stored


def _mqa_dim_from_rec(rec: int) -> int:
    """``rec = D/2 + D/32`` solved for D; a valid record is exact, a padded one rounds down to a
    multiple of 32. Only a fallback: ``MQA.head_dim`` is normally published by ``index_attn.Key``."""
    return max(_MQA_WORD, (int(rec) * 32 // 33) // 2 * 64)


def _mqa_threads(on: bool = True) -> None:
    """Apply (``on``) or restore (``not on``) ``_MQA_THREADS`` as the torch CPU thread count.

    Nested calls do not nest (a decode step never runs inside a prefill one), so a single slot is
    enough: the first entry records the caller's value, the last exit puts it back."""
    if on:
        if _MQA_THREADS_PREV[0] is None:
            _MQA_THREADS_PREV[0] = int(torch.get_num_threads())
        torch.set_num_threads(_MQA_THREADS)
        return
    prev, _MQA_THREADS_PREV[0] = _MQA_THREADS_PREV[0], None
    if prev is not None and int(torch.get_num_threads()) == _MQA_THREADS:
        torch.set_num_threads(prev)


def _mqa_dec(pay: torch.Tensor, sf: torch.Tensor | None, rows: int, dim: int, fp4: bool | None = None) -> torch.Tensor:
    """``_mqa_decode`` as a host torch float32 ``[rows, dim]`` tensor.

    Step 1 (payload -> e2m1 / e4m3 values) is torch. Step 2 (ue8m0 code -> 2**(code-127)) is the
    T13k5b table: a per-code numpy lookup filled through ``dict`` + a bit-pattern power, because
    ``np.unique`` on an int64 that spans a byte is wrong here and fp32 ``2.0 ** e`` overflows at the
    top of the ue8m0 range (both measured T13k7). Codes are only ``rows * dim/32`` values, so the
    per-code work costs nothing beside the payload path; the table is float64 and narrowed at the
    product, which keeps a payload value times an extreme scale from overflowing to inf."""
    stored = int(pay.numel()) // max(1, rows)
    if fp4 is None:
        fp4 = stored * 2 == int(dim)
    raw = torch.from_numpy(_mqa_code_byte(pay).reshape(rows, stored))
    raw = raw.contiguous().to(torch.int16)          # copies: no non-contiguous view is read
    if fp4:
        lut = torch.tensor(_MQA_FP4_LUT, dtype=torch.float32)
        lo = lut[(raw & 0x0F).to(torch.int64)].unsqueeze(-1)
        hi = lut[((raw >> 4) & 0x0F).to(torch.int64)].unsqueeze(-1)
        # byte i holds payload values 2i (low nibble) and 2i+1 (high): the flat interleave is the
        # record's value order, a per-byte [lo, hi] pair appended to the row is not.
        vals = torch.stack((lo, hi), dim=-1).reshape(rows, stored * 2)
    else:
        lut = torch.from_numpy(np.asarray(_MQA_E4M3_LUT, dtype=np.float32))
        vals = lut[raw.to(torch.int64)]
    if sf is None:
        return vals[:, : int(dim)].contiguous()
    g = int(dim) // _MQA_WORD
    # ``np.unique`` of an int64 that spans the whole byte range misbehaves on this build (verified:
    # it returned a single value 188 = mean(codes) for [160, 217, 122, 215]), so the code set is
    # walked with ``dict``; the scale itself is numpy's per-element power, as in ``_mqa_decode``
    # (it agrees with libm bit for bit, checked on the extreme codes 122/215/217 in T13k7).
    codes = _mqa_code_byte(sf).reshape(rows, -1)[:, :g]
    hist: dict = {}
    for c in codes.reshape(-1).tolist():
        hist[int(c)] = hist.get(int(c), 0) + 1
    # float64, exactly the T13k5b table: with fp32 a payload value times an extreme ue8m0 scale can
    # overflow to inf while the fp64 product is a perfectly good number (verified: 3.0 * 2**128).
    scale_np = np.ones(codes.shape, dtype=np.float64)
    for e in hist:
        scale_np[codes == e] = _MQA_POW2(int(e))   # bit pattern / 255 -> inf, verified for 0..255
    scale = torch.from_numpy(scale_np)
    # ``g`` groups per row: the row's first g*32 values are the g groups in order.
    # Column-wise product with ``repeat_interleave``: the 3-D broadcast form
    # ``vals.reshape(r, -1, 32)[:, :g] * scale[:, :, None]`` writes the wrong group's scale for a
    # multi-row table on this build (row 1 of the suite got group 3's factor, T13k7).
    # shape from *integers*: ``g * _MQA_WORD`` yields a tensor element on this build, which
    # multiplies the result's dimension instead of slicing the payload (out came back [rows]
    # wide, T13k7)
    gw = int(g) * int(_MQA_WORD)
    out = vals[:, :gw] * scale.repeat_interleave(_MQA_WORD, dim=1).to(torch.float32)
    if int(out.shape[1]) < int(dim):
        out = torch.cat((out, torch.zeros((rows, int(dim) - int(out.shape[1])), dtype=out.dtype)), dim=1)
    return out[:, : int(dim)].clone()                  # a narrow record reads as zero-padded values


def _mqa_np(x: "torch.Tensor | np.ndarray") -> np.ndarray:
    """Host array of a torch tensor or a numpy array (the score accepts either, so the decode path can
    hand over what its own decode produced)."""
    return x if isinstance(x, np.ndarray) else x.numpy()


def _mqa_rows_block(qb: torch.Tensor, kb: torch.Tensor, wb: torch.Tensor) -> torch.Tensor:
    """``sum_h relu(qb[t,h,:] @ kb[t,:,:]) * wb[t,h]`` -> [T, b] fp32.

    ``qb`` [T, H, D], ``kb`` [T, b, D] (a per-row key block) and ``wb`` [T, H] float32.

    Accepted shape: the batched ``q @ k^T`` with the H reduction in numpy. A faster shape exists on
    paper — fold the H heads into BLAS's M dimension, 62 ms against 171 ms per T13k3-sized block —
    but every host route that reaches it on this build corrupts data (numpy ``reshape`` after a torch
    op fails or silently reorders; torch ``reshape``/``cat``/``stack`` on a decode-shaped tensor
    returns stale or mis-sized buffers; a numpy fancy index filled from a torch tensor keeps the
    source's shape). Those were measured one by one in T13k7 and none is safe to ship here.

    Build note (T13k7): the decode-shaped path needs numpy for every index-level step, so the numeral
    work is numpy and the product is torch BLAS."""
    qn = _mqa_np(qb)
    kn = _mqa_np(kb)
    wn = _mqa_np(wb)
    T, H = int(qn.shape[0]), int(qn.shape[1])
    b, d = int(kn.shape[1]), int(qn.shape[2])
    if T == 0 or b == 0:
        return torch.empty((T, b), dtype=torch.float32)
    kt = np.ascontiguousarray(kn.transpose(0, 2, 1))          # (T, D, b), one owner
    hd = np.asarray(torch.from_numpy(qn) @ torch.from_numpy(kt))
    out = np.empty((T, b), dtype=np.float32)
    for t in range(T):
        out[t] = (np.maximum(np.array(hd[t], copy=True), 0.0) * wn[t][:, None]).sum(axis=0)
    return torch.from_numpy(out)


def _mqa_score_rows(qh: torch.Tensor, keys: torch.Tensor, w: torch.Tensor,
                    block: int = _MQA_SCORE_BLOCK) -> torch.Tensor:
    """[T, N] fp32 dense: ``keys`` is [T, N, D] (one key set per query row, the prefill dense
    shape). Key columns are visited in blocks; every row keeps its own key order."""
    T, N = int(keys.shape[0]), int(keys.shape[1])
    out = torch.empty((T, N), dtype=torch.float32)
    for b0 in range(0, N, int(block)):
        b1 = min(b0 + int(block), N)
        out[:, b0:b1] = _mqa_rows_block(qh, keys[:, b0:b1], w)
    return out


def _mqa_out(score: torch.Tensor, valid: torch.Tensor | None, device: torch.device) -> torch.Tensor:
    """bf16 logits with the invalid columns filled with ``_MQA_NEG``, then one H2D."""
    if valid is not None:
        score = torch.where(valid, score, torch.tensor(_MQA_NEG, dtype=torch.float32))
    host = score.to(torch.bfloat16).contiguous()
    return host.to(device, non_blocking=True)


def get_sparse_mqa_logits_metadata(ks, ke, num_kv_tokens, absolute_candidate_blocks, q_dtype, candidate_block_size, use_unaligned_ks=False) -> torch.Tensor:
    """Schedule hint only: the caller caches the result and never indexes it (the sparse kernel
    walks the candidate grid itself), so an empty int32 tensor is the whole contract."""
    return torch.empty(0, dtype=torch.int32, device=ks.device)


def get_paged_mqa_logits_metadata(context_lens, block_size, num_sms=None, *, indices=None) -> torch.Tensor:
    return torch.empty(0, dtype=torch.int32, device=context_lens.device)


def get_paged_sparse_mqa_logits_metadata(context_lens, block_tables, query_indices, block_size, candidate_blocks, q_dtype, candidate_block_size) -> torch.Tensor:
    sched = torch.empty(0, dtype=torch.int32, device=context_lens.device)
    meta = (
        block_tables.contiguous(),
        context_lens.contiguous(),
        None if query_indices is None else query_indices.contiguous(),
    )
    if len(_MQA_PAGED_SPARSE_META) > 256:
        _MQA_PAGED_SPARSE_META.clear()
    _MQA_PAGED_SPARSE_META[sched] = meta
    _MQA_BT[0:1] = [meta[0]]
    _MQA_SPARSE_LAST[0:1] = [meta]
    return sched


def _mqa_use_gpu(qq: torch.Tensor) -> bool:
    return qq.device.type == "musa" and not _MQA_FORCE_CPU


def _mqa_dim_hint(qq: torch.Tensor, qsf: torch.Tensor | None) -> int | None:
    hd = _MQA_DIM[0]
    if hd is not None and (qsf is None or int(qq.shape[-1]) in (int(hd), int(hd) // 2)):
        return int(hd)
    return None


def _mqa_resolve_width(req_len: int | None, klen_max: int, name: str) -> int:
    if req_len is None or int(req_len) == 0:
        return max(0, klen_max)
    w = int(req_len)
    if w < 0 or w < klen_max:
        raise ValueError(f"{name} ({w}) < max valid key length ({klen_max})")
    return w


def _mqa_pad_width(out: torch.Tensor, width: int) -> torch.Tensor:
    if out.shape[1] == width:
        return out
    res = torch.full((out.shape[0], width), float("-inf"), dtype=out.dtype, device=out.device)
    if out.shape[1] > 0:
        res[:, : out.shape[1]] = out
    return res


def fp8_fp4_mqa_logits(q, kv, weights, ks, ke, max_seqlen_k: int = 0) -> torch.Tensor:
    """Prefill, dense: key ``j`` of a row is the global key ``ks[t] + j``."""
    qq, qsf = _mqa_split(q)
    if _mqa_use_gpu(qq):
        from deepinfer.musa_ops.kernels import mqa_logits_musa
        return mqa_logits_musa.fp8_fp4_mqa_logits(q, kv, weights, ks, ke, max_seqlen_k=max_seqlen_k, dim=_mqa_dim_hint(qq, qsf))
    dim = _mqa_dim(q, kv)
    qh = _mqa_q(q, dim)                     # numpy: key-set placement, unchanged (T13k5b)
    kq, ksf = _mqa_split(kv)
    T = min(int(qh.shape[0]), int(ks.shape[0]))
    ks_n, ke_n = _mqa_cpu(ks[:T]).numpy().astype(np.int64), _mqa_cpu(ke[:T]).numpy().astype(np.int64)
    klen = ke_n - ks_n
    n = int(klen.max()) if T else 0
    w_out = _mqa_resolve_width(max_seqlen_k, max(0, n), "max_seqlen_k")
    if T == 0 or n <= 0:
        return torch.full((T, w_out), float("-inf"), dtype=torch.bfloat16, device=qq.device)
    keys_t = _mqa_dec(kq, ksf, _mqa_rows(kq), dim, _mqa_kv_fp4(kv))
    keys_t = keys_t.contiguous().clone() if isinstance(keys_t, torch.Tensor) else \
        torch.from_numpy(np.ascontiguousarray(_mqa_np(keys_t)))
    nk_t = int(keys_t.shape[0])
    w = torch.from_numpy(_mqa_host(weights[:T]).astype(_MQA_F32).reshape(T, -1))[:, :int(qh.shape[1])]
    qh_t = torch.from_numpy(np.ascontiguousarray(qh[:T], dtype=_MQA_F32))
    _mqa_threads(True)
    try:
        # one key block per row, so the gather ``keys[rows]`` [T, N, D] is never materialised; the
        # batched product keeps every row on its own key window (ragged klen stays exact).
        score = torch.empty((T, n), dtype=torch.float32)
        rows_idx = torch.from_numpy(np.clip(ks_n[:, None] + np.arange(n)[None, :], 0, nk_t - 1))
        for b0i in range(0, n, _MQA_SCORE_BLOCK):
            b1i = min(b0i + _MQA_SCORE_BLOCK, n)
            score[:, b0i:b1i] = _mqa_rows_block(qh_t, keys_t[rows_idx[:, b0i:b1i]], w)
    finally:
        _mqa_threads(False)
    valid = torch.from_numpy(np.arange(n)[None, :] < klen[:, None])
    return _mqa_pad_width(_mqa_out(score, valid, qq.device), w_out)


def _mqa_restore(cand: torch.Tensor, klen: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    """Candidate grid -> [T, nb * block] logical positions and the valid mask."""
    c = _mqa_cpu(cand).numpy().astype(np.int64)
    T, nb = c.shape
    slot = np.arange(nb * block)
    pos = c[:, slot // int(block)] * int(block) + slot % int(block)
    return pos, (pos >= 0) & (pos < klen[:, None])


def fp8_fp4_sparse_mqa_logits(q, kv, weights, schedule_metadata, num_candidate_blocks, candidate_block_size, use_unaligned_ks: bool = False) -> torch.Tensor:
    """Prefill, candidate blocks: one column per (candidate block slot, offset) of the row."""
    qq, qsf = _mqa_split(q)
    cand = _mqa_cand(schedule_metadata)
    assert cand is not None, "fp8_fp4_sparse_mqa_logits: no candidate blocks recorded by the caller"
    if _mqa_use_gpu(qq):
        from deepinfer.musa_ops.kernels import mqa_logits_musa
        return mqa_logits_musa.fp8_fp4_sparse_mqa_logits(
            q, kv, weights, schedule_metadata, num_candidate_blocks, candidate_block_size,
            use_unaligned_ks=use_unaligned_ks, candidate_blocks=cand, dim=_mqa_dim_hint(qq, qsf),
        )
    dim = _mqa_dim(q, kv)
    qh = _mqa_q(q, dim)
    kq, ksf = _mqa_split(kv)
    T = int(qh.shape[0])
    nk = _mqa_rows(kq)
    keys = _mqa_dec(kq, ksf, nk, dim, _mqa_kv_fp4(kv))
    klen = np.full((T,), nk, dtype=np.int64)
    pos, valid = _mqa_restore(cand, klen, int(candidate_block_size))
    w = torch.from_numpy(_mqa_host(weights[:T]).astype(_MQA_F32).reshape(T, -1))[:, :int(qh.shape[1])]
    qh_t = torch.from_numpy(np.ascontiguousarray(qh[:T], dtype=_MQA_F32))
    _mqa_threads(True)
    try:
        keys = keys[torch.from_numpy(np.clip(pos, 0, nk - 1))]
        score = _mqa_score_rows(qh_t, keys, w)
    finally:
        _mqa_threads(False)
    return _mqa_out(score, torch.from_numpy(valid), qq.device)


def fp8_fp4_paged_mqa_logits(q, kv_cache, weights, context_lens, block_tables, schedule_metadata, max_context_len, *, indices=None, use_ascend_kv_layout: bool = False) -> torch.Tensor:
    """Decode, dense: row t scores logical keys [0, klen[t]) through its own block table."""
    _MQA_BT[0:1] = [block_tables.contiguous()]
    qq, qsf = _mqa_split(q)
    if _mqa_use_gpu(qq):
        from deepinfer.musa_ops.kernels import mqa_logits_musa
        return mqa_logits_musa.fp8_fp4_paged_mqa_logits(
            q, kv_cache, weights, context_lens, block_tables, schedule_metadata, max_context_len,
            indices=indices, use_ascend_kv_layout=use_ascend_kv_layout, dim=_mqa_dim_hint(qq, qsf),
        )
    klen = _mqa_cpu(context_lens).reshape(-1).numpy().astype(np.int64)
    n = int(klen.max()) if klen.size else 0
    w_out = _mqa_resolve_width(max_context_len, max(0, n), "max_context_len")
    if int(klen.size) == 0 or n <= 0:
        return torch.full((int(klen.size), w_out), float("-inf"), dtype=torch.bfloat16, device=qq.device)
    sel = np.repeat(np.arange(n)[None, :], int(klen.size), axis=0)
    return _mqa_pad_width(_mqa_paged(q, kv_cache, weights, sel, np.arange(n)[None, :] < klen[:, None], qidx=indices), w_out)


def fp8_fp4_paged_sparse_mqa_logits(q, kv_cache, weights, schedule_metadata, num_candidate_blocks, candidate_block_size) -> torch.Tensor:
    """Decode, candidate blocks: maps logical candidate blocks through cached block_tables, or direct physical slots."""
    cand = _mqa_cand(schedule_metadata)
    assert cand is not None, "fp8_fp4_paged_sparse_mqa_logits: no candidate blocks recorded by the caller"
    meta = _MQA_PAGED_SPARSE_META.get(schedule_metadata)
    bt, klen_t, qidx_t = meta if meta is not None else (None, None, None)
    qq, qsf = _mqa_split(q)
    if _mqa_use_gpu(qq):
        from deepinfer.musa_ops.kernels import mqa_logits_musa
        return mqa_logits_musa.fp8_fp4_paged_sparse_mqa_logits(
            q, kv_cache, weights, schedule_metadata, num_candidate_blocks, candidate_block_size,
            candidate_blocks=cand, block_tables=bt, context_lens=klen_t, query_indices=qidx_t,
            dim=_mqa_dim_hint(qq, qsf),
        )
    B = int(candidate_block_size)
    c = _mqa_cpu(cand).numpy().astype(np.int64)
    cols = np.arange(c.shape[1] * B)
    bids = c[:, cols // B]
    if bt is not None:
        _MQA_BT[0:1] = [bt]
        pos = bids * B + cols % B
        valid = (bids >= 0) & (pos >= 0)
        if klen_t is not None:
            klen_np = _mqa_cpu(klen_t).reshape(-1).numpy().astype(np.int64)[:, None]
            valid = valid & (pos < klen_np)
        return _mqa_paged(q, kv_cache, weights, np.where(valid, pos, 0), valid, by_slot=False, qidx=qidx_t)
    slot = bids + cols % B     # legacy direct physical slot fallback
    valid = (bids >= 0) & (slot >= 0) & (slot < int(kv_cache.shape[0]) * int(kv_cache.shape[1]))
    return _mqa_paged(q, kv_cache, weights, np.where(valid, slot, 0), valid, by_slot=True)


def _mqa_paged(q, kv_cache, weights, sel: np.ndarray, valid: np.ndarray, by_slot: bool = False, qidx: torch.Tensor | None = None) -> torch.Tensor:
    """``sel[t, w]`` are logical compressed-key positions (mapped through the row's block table) or,
    with ``by_slot``, the physical slot itself; an absent page reads as zeros."""
    qq, _ = _mqa_split(q)
    dim = _mqa_dim(q, None, int(kv_cache.shape[-1]))
    qh = _mqa_q(q, dim)
    T, n = int(sel.shape[0]), int(sel.shape[1])
    n_blk, per_blk, _, rec_w = kv_cache.shape
    g = int(dim) // _MQA_WORD
    pay_n = min(int(dim) // 2, int(rec_w) - g)
    if by_slot:
        slot = sel
    else:
        bt = _MQA_BT[0]
        assert bt is not None, "_mqa_paged: no block table recorded for this decode call"
        bt = _mqa_cpu(bt).numpy().astype(np.int64)
        row_ids = (
            np.clip(_mqa_cpu(qidx).reshape(-1).numpy().astype(np.int64)[:T], 0, bt.shape[0] - 1)
            if qidx is not None
            else np.minimum(np.arange(T), bt.shape[0] - 1)
        )
        blk = np.clip(sel // per_blk, 0, max(bt.shape[1] - 1, 0))
        page = bt[row_ids[:, None], blk] if bt.shape[1] > 0 else np.full_like(blk, -1)
        page = np.where((sel // per_blk) < bt.shape[1], page, -1)
        slot = np.where(page >= 0, page * per_blk + sel % per_blk, -1)
    slot = np.where(valid & (slot >= 0) & (slot < n_blk * per_blk), slot, -1)
    raw_blks = _mqa_u8(kv_cache).numpy().reshape(n_blk, per_blk * int(rec_w))
    pay_flat = raw_blks[:, : per_blk * pay_n].reshape(n_blk * per_blk, pay_n)
    sf_flat = raw_blks[:, per_blk * pay_n : per_blk * (pay_n + g)].reshape(n_blk * per_blk, g)
    flat_slot = slot.reshape(-1)
    safe_s = np.clip(flat_slot, 0, max(n_blk * per_blk - 1, 0))
    valid_s = (flat_slot >= 0).reshape(T, n, 1)
    nb = np.where(valid_s, pay_flat[safe_s].reshape(T, n, pay_n), 0).astype(np.int64)
    vals = np.stack([nb & 0x0F, (nb >> 4) & 0x0F], axis=-1).reshape(T, n, pay_n * 2)
    vals = np.asarray(_MQA_FP4_LUT, dtype=_MQA_F32)[vals]
    scale = np.ones((T, n, g), dtype=_MQA_F32)                  # 2**(code-127), a power of two: exact in fp32
    codes = np.where(valid_s, sf_flat[safe_s].reshape(T, n, g), 127).astype(np.int64)
    for e in np.unique(codes):
        scale[codes == e] = float(2) ** (int(e) - 127)
    if g * _MQA_WORD != pay_n * 2:
        pad = np.zeros((T, n, g * _MQA_WORD - pay_n * 2), dtype=vals.dtype)
        vals = np.concatenate((vals, pad), axis=-1)
    keys = (vals.reshape(T, n, g, _MQA_WORD) * scale[..., None]).reshape(T, n, -1)
    keys = np.where(valid_s, keys, 0.0)
    w = _mqa_host(weights[:T]).astype(_MQA_F32).reshape(T, -1)
    w = w[:, :int(qh.shape[1])]
    return _mqa_out(_mqa_score_rows(qh[:T], keys, w), torch.from_numpy(valid), qq.device)


class SymmBuffer:
    def __new__(
        cls,
        group: Any = None,
        num_experts: int = 1,
        num_max_tokens_per_rank: int = 1,
        num_topk: int = 1,
        hidden: int = 1,
        intermediate_hidden: int = 1,
        num_shared_experts: int = 0,
        mma_type: str = "bf16xbf16",
        activation: str = "swiglu",
        base: Any = None,
        **kwargs: Any,
    ) -> Any:
        world = int(group.size()) if group is not None and hasattr(group, "size") else 1
        if (
            _MEGA_MOE_ON
            and str(mma_type) == "fp8xfp4"
            and (world, int(num_experts), int(num_topk), int(hidden), int(intermediate_hidden))
            in (
                (8, 384, 6, 5120, 2304),
                (8, 416, 6, 5120, 2304),
                (8, 128, 3, 5120, 2304),
                (8, 160, 3, 5120, 2304),
                (1, 48, 6, 5120, 2304),
            )
        ):
            from deepinfer.musa_ops.kernels import mp31_mega_moe_musa

            if mp31_mega_moe_musa.is_available():
                return mp31_mega_moe_musa.MusaMegaMoESymmBuffer(
                    group=group,
                    num_experts=num_experts,
                    num_max_tokens_per_rank=num_max_tokens_per_rank,
                    num_topk=num_topk,
                    hidden=hidden,
                    intermediate_hidden=intermediate_hidden,
                    num_shared_experts=num_shared_experts,
                    mma_type=mma_type,
                    activation=activation,
                    base=base,
                )
        return super().__new__(cls)

    def __init__(self, group: Any = None, num_experts: int = 1, num_max_tokens_per_rank: int = 1, num_topk: int = 1,
                 hidden: int = 1, intermediate_hidden: int = 1, num_shared_experts: int = 0, mma_type: str = "bf16xbf16",
                 activation: str = "swiglu", base: Any = None, **kwargs: Any) -> None:
        self.group = group
        self.world = int(group.size()) if group is not None and hasattr(group, "size") else 1
        self.num_experts = int(num_experts)
        self.num_max_tokens_per_rank = int(num_max_tokens_per_rank)
        self.num_topk = int(num_topk)
        self.hidden = int(hidden)
        self.intermediate_hidden = int(intermediate_hidden)
        self._fallback_ep = None
        dev = torch.device("musa", torch.musa.current_device()) if hasattr(torch, "musa") and torch.musa.is_available() else torch.device("cpu")
        x_dt = torch.float8_e4m3fn if str(mma_type).startswith("fp8") else torch.bfloat16
        sf_cols = max(1, self.hidden // 128)
        if (
            base is not None
            and getattr(base, "num_max_tokens_per_rank", 0) >= self.num_max_tokens_per_rank
            and getattr(base, "hidden", self.hidden) == self.hidden
            and getattr(base, "num_topk", self.num_topk) == self.num_topk
            and getattr(base, "x", None) is not None
            and base.x.dtype == x_dt
        ):
            self.x = base.x[: self.num_max_tokens_per_rank]
            self.x_sf = base.x_sf[: self.num_max_tokens_per_rank]
            self.topk_idx = base.topk_idx[: self.num_max_tokens_per_rank]
            self.topk_weights = base.topk_weights[: self.num_max_tokens_per_rank]
            self.shared_l1_acts_sf = base.shared_l1_acts_sf[: self.num_max_tokens_per_rank]
            self.buffer = SimpleNamespace(nbytes=0)
            return
        self.x = torch.empty((self.num_max_tokens_per_rank, self.hidden), dtype=x_dt, device=dev)
        self.x_sf = torch.empty((self.num_max_tokens_per_rank, sf_cols), dtype=torch.int32, device=dev)
        self.topk_idx = torch.empty((self.num_max_tokens_per_rank, self.num_topk), dtype=torch.int32, device=dev)
        self.topk_weights = torch.empty((self.num_max_tokens_per_rank, self.num_topk), dtype=torch.float32, device=dev)
        shared_rows = ((self.num_max_tokens_per_rank + 127) // 128) * 128
        self.shared_l1_acts_sf = torch.empty((sf_cols, shared_rows), dtype=torch.int32, device=dev).mT[: self.num_max_tokens_per_rank]
        self.buffer = SimpleNamespace(nbytes=sum(t.numel() * t.element_size() for t in (self.x, self.x_sf, self.topk_idx, self.topk_weights, self.shared_l1_acts_sf)))

    def get_fallback_ep_buffer(self) -> Any:
        if self._fallback_ep is None:
            from deepinfer.musa_ops.shims.deep_ep_shim import EPBuffer

            self._fallback_ep = EPBuffer(
                group=self.group,
                num_max_tokens_per_rank=self.num_max_tokens_per_rank,
                hidden=self.hidden,
                num_topk=self.num_topk,
                use_fp8_dispatch=True,
                allow_hybrid_mode=True,
                explicitly_destroy=True,
            )
        return self._fallback_ep

    def destroy(self) -> None:
        if getattr(self, "_fallback_ep", None) is not None:
            try:
                self._fallback_ep.destroy()
            except Exception:
                pass
            self._fallback_ep = None
        if getattr(self, "buffer", None) is not None:
            self.buffer.nbytes = 0
        self.x = None
        self.x_sf = None
        self.topk_idx = None
        self.topk_weights = None
        self.shared_l1_acts_sf = None
        self.group = None


def get_theoretical_mk_alignment_for_contiguous_layout() -> int: return 128
def set_mk_alignment_for_contiguous_layout(alignment: int) -> None: global _MK_ALIGNMENT; _MK_ALIGNMENT = int(alignment)
def get_mk_alignment_for_contiguous_layout() -> int: return _MK_ALIGNMENT
def get_block_m_for_mega_moe(ep_size: int, num_physical_experts: int, num_max_tokens_per_rank: int, num_tokens: int, num_physical_topk: int, mma_type: str) -> int: return 128
def get_tma_aligned_size(n: int, itemsize: int) -> int: a = max(1, 16 // max(1, int(itemsize))); return ((int(n) + a - 1) // a) * a
def get_num_sms() -> int: return _NUM_SMS if _NUM_SMS is not None else (int(torch.musa.get_device_properties(torch.musa.current_device()).multi_processor_count) if hasattr(torch, "musa") and torch.musa.is_available() else 60)
def set_num_sms(num_sms: int) -> None: global _NUM_SMS; _NUM_SMS = int(num_sms)
locality_domain = SimpleNamespace(get_balanced_sm_locality_domains=lambda: None)
def set_pdl(enabled: bool) -> None: global _PDL; _PDL = bool(enabled)
def use_deterministic_algorithms(enabled: bool) -> None: global _DETERMINISTIC; _DETERMINISTIC = bool(enabled)


def register(registry: Any) -> Any:
    mod = sys.modules[__name__]
    if hasattr(registry, "register") and callable(registry.register):
        try: registry.register("deep_gemm", __name__)
        except TypeError: registry.register("deep_gemm", mod)
    elif callable(registry): registry("deep_gemm", mod)
    else: registry["deep_gemm"] = mod
    return mod


def _dump_tl_layer_list() -> None:
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "notes", "tl_layers.txt"), "w") as f:
            for row in _TL_LAYER_LIST:
                f.write("\t".join(str(x) for x in row) + "\n")
    except Exception:
        pass


atexit.register(_dump_tl_layer_list)
