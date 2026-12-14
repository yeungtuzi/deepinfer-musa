# SPDX-License-Identifier: Apache-2.0
"""MUSA-side Triton GPU kernels for FP4 (e2m1) and FP8 (e4m3fn) 2D dequantization.

to-be-GPU-ized: NOT WIRED IN as of T14D. ``deep_gemm_shim._TRITON_DEQUANT_ENABLED`` is False, so nothing
imports these kernels on a hot path. Before enabling, settle the scale-byte contract: the kernels index
``sf`` as one ue8m0 byte per scale column, while the shipped layout is int32 word packing
(``deep_gemm_shim._unpack_sf``: 4 bytes per word), and ``dequant_fp4_2d`` overrides the caller's ``out``
width instead of honouring ``2 * C_stored``. See docs/musa/T14D_MOE_DEQUANT.md.
"""
from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

_LUT_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _build_host_luts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e4m3 = np.empty(256, dtype=np.float32)
    for c in range(256):
        s = -1.0 if (c & 0x80) else 1.0
        e, m = (c >> 3) & 0xF, c & 7
        if (c & 0x7F) == 0x7F:
            e4m3[c] = np.nan
        elif e == 0:
            e4m3[c] = s * (m / 8.0) * (2.0 ** -9)
        else:
            e4m3[c] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
    e2m1 = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )
    # Exact IEEE fp32 bits (e << 23) for codes 0..255 (matches deep_gemm_shim.ue8m0_lut bit-for-bit).
    ue8m0 = (np.arange(256, dtype=np.int64) << 23).astype(np.int32).view(np.float32)
    return e2m1, e4m3, ue8m0


_HOST_E2M1, _HOST_E4M3, _HOST_UE8M0 = _build_host_luts()


def _get_luts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = 0 if device.index is None else int(device.index)
    luts = _LUT_CACHE.get(idx)
    if luts is None:
        luts = tuple(torch.from_numpy(a).to(device) for a in (_HOST_E2M1, _HOST_E4M3, _HOST_UE8M0))
        _LUT_CACHE[idx] = luts
    return luts


@triton.jit
def _dequant_fp4_2d_k(
    q_ptr, sf_ptr, out_ptr, val_lut, sf_lut,
    R, C_stored, C_out, q_sr, q_sc, sf_sr, sf_sc, out_sr, out_sc,
    GR: tl.constexpr, GC: tl.constexpr, SF_KIND: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_C: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    if r >= R:
        return
    c = (tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    m = c < C_stored
    raw = tl.load(tl.cast(q_ptr, tl.pointer_type(tl.uint8)) + r * q_sr + c * q_sc, mask=m, other=0).to(tl.int32)
    v0 = tl.load(val_lut + (raw & 0x0F), mask=m, other=0.0)
    v1 = tl.load(val_lut + ((raw >> 4) & 0x0F), mask=m, other=0.0)
    if SF_KIND != 0:
        r_sf = r // GR
        sb = (c * 2) // GC
        if SF_KIND == 1:
            sw = sb // 4
            shift = ((sb & 3) * 8).to(tl.int32)
            word = tl.load(tl.cast(sf_ptr, tl.pointer_type(tl.int32)) + r_sf * sf_sr + sw * sf_sc, mask=m, other=0x7F7F7F7F)
            s = tl.load(sf_lut + ((word >> shift) & 0xFF), mask=m, other=1.0)
        elif SF_KIND == 2:
            code = tl.load(tl.cast(sf_ptr, tl.pointer_type(tl.uint8)) + r_sf * sf_sr + sb * sf_sc, mask=m, other=127).to(tl.int32)
            s = tl.load(sf_lut + code, mask=m, other=1.0)
        else:
            s = tl.load(tl.cast(sf_ptr, tl.pointer_type(tl.float32)) + r_sf * sf_sr + sb * sf_sc, mask=m, other=1.0)
        v0 = v0 * s
        v1 = v1 * s
    out_base = out_ptr + r * out_sr
    c0 = c * 2
    c1 = c0 + 1
    if OUT_BF16:
        tl.store(out_base + c0 * out_sc, v0.to(tl.bfloat16), mask=c0 < C_out)
        tl.store(out_base + c1 * out_sc, v1.to(tl.bfloat16), mask=c1 < C_out)
    else:
        tl.store(out_base + c0 * out_sc, v0, mask=c0 < C_out)
        tl.store(out_base + c1 * out_sc, v1, mask=c1 < C_out)


@triton.jit
def _dequant_fp8_2d_k(
    q_ptr, sf_ptr, out_ptr, val_lut, sf_lut,
    R, C_out, q_sr, q_sc, sf_sr, sf_sc, out_sr, out_sc,
    GR: tl.constexpr, GC: tl.constexpr, SF_KIND: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_C: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    if r >= R:
        return
    c = (tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    m = c < C_out
    raw = tl.load(tl.cast(q_ptr, tl.pointer_type(tl.uint8)) + r * q_sr + c * q_sc, mask=m, other=0).to(tl.int32)
    v = tl.load(val_lut + raw, mask=m, other=0.0)
    if SF_KIND != 0:
        r_sf = r // GR
        sb = c // GC
        if SF_KIND == 1:
            sw = sb // 4
            shift = ((sb & 3) * 8).to(tl.int32)
            word = tl.load(tl.cast(sf_ptr, tl.pointer_type(tl.int32)) + r_sf * sf_sr + sw * sf_sc, mask=m, other=0x7F7F7F7F)
            s = tl.load(sf_lut + ((word >> shift) & 0xFF), mask=m, other=1.0)
        elif SF_KIND == 2:
            code = tl.load(tl.cast(sf_ptr, tl.pointer_type(tl.uint8)) + r_sf * sf_sr + sb * sf_sc, mask=m, other=127).to(tl.int32)
            s = tl.load(sf_lut + code, mask=m, other=1.0)
        else:
            s = tl.load(tl.cast(sf_ptr, tl.pointer_type(tl.float32)) + r_sf * sf_sr + sb * sf_sc, mask=m, other=1.0)
        v = v * s
    out_val = v.to(tl.bfloat16) if OUT_BF16 else v
    tl.store(out_ptr + r * out_sr + c * out_sc, out_val, mask=m)


def _sf_kind_and_strides(sf: torch.Tensor | None, q: torch.Tensor) -> tuple[int, torch.Tensor, int, int]:
    if sf is None:
        return 0, q, 0, 0
    if sf.dtype == torch.int32:
        kind = 1
    elif sf.dtype == torch.uint8:
        kind = 2
    elif str(sf.dtype) == "torch.float8_e8m0fnu":
        kind = 2
        sf = sf.view(torch.uint8) if sf.stride(-1) == 1 else sf.contiguous().view(torch.uint8)
    elif sf.dtype == torch.float32:
        kind = 3
    else:
        raise TypeError(f"Unsupported scale dtype for Triton dequant: {sf.dtype}")
    return kind, sf, int(sf.stride(0)), int(sf.stride(1))


def dequant_fp4_2d(
    q: torch.Tensor,
    sf: torch.Tensor | None,
    gr: int,
    gc: int,
    dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    assert q.device.type == "musa" and q.ndim == 2 and dtype in (torch.bfloat16, torch.float32)
    R, C_stored = int(q.shape[0]), int(q.shape[1])
    C_out = C_stored * 2
    if out is None or out.shape != (R, C_out) or out.dtype != dtype or out.device != q.device:
        out = torch.empty((R, C_out), dtype=dtype, device=q.device)
    if R == 0 or C_out == 0:
        return out
    e2m1_lut, _, sf_lut = _get_luts(q.device)
    sf_kind, sf_t, sf_sr, sf_sc = _sf_kind_and_strides(sf, q)
    BLOCK_C = 256
    grid = (R, triton.cdiv(C_stored, BLOCK_C))
    _dequant_fp4_2d_k[grid](
        q, sf_t, out, e2m1_lut, sf_lut,
        R, C_stored, C_out, int(q.stride(0)), int(q.stride(1)), sf_sr, sf_sc,
        int(out.stride(0)), int(out.stride(1)),
        GR=max(1, int(gr)), GC=max(2, int(gc)), SF_KIND=sf_kind,
        OUT_BF16=(dtype == torch.bfloat16), BLOCK_C=BLOCK_C, num_warps=4, num_stages=2,
    )
    return out


def dequant_fp8_2d(
    q: torch.Tensor,
    sf: torch.Tensor | None,
    gr: int,
    gc: int,
    dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    assert q.device.type == "musa" and q.ndim == 2 and dtype in (torch.bfloat16, torch.float32)
    R, C_out = int(q.shape[0]), int(q.shape[1])
    if out is None or out.shape != (R, C_out) or out.dtype != dtype or out.device != q.device:
        out = torch.empty((R, C_out), dtype=dtype, device=q.device)
    if R == 0 or C_out == 0:
        return out
    _, e4m3_lut, sf_lut = _get_luts(q.device)
    sf_kind, sf_t, sf_sr, sf_sc = _sf_kind_and_strides(sf, q)
    BLOCK_C = 256
    grid = (R, triton.cdiv(C_out, BLOCK_C))
    _dequant_fp8_2d_k[grid](
        q, sf_t, out, e4m3_lut, sf_lut,
        R, C_out, int(q.stride(0)), int(q.stride(1)), sf_sr, sf_sc,
        int(out.stride(0)), int(out.stride(1)),
        GR=max(1, int(gr)), GC=max(1, int(gc)), SF_KIND=sf_kind,
        OUT_BF16=(dtype == torch.bfloat16), BLOCK_C=BLOCK_C, num_warps=4, num_stages=2,
    )
    return out
