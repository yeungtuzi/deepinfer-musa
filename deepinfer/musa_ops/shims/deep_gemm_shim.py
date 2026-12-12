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

import sys
import numpy as np
from types import SimpleNamespace
from typing import Any
import torch
import torch.nn.functional as F

_MK_ALIGNMENT, _NUM_SMS, _PDL, _DETERMINISTIC = 128, None, False, False
_FP4_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


_UE8M0_LUT: dict[tuple, torch.Tensor] = {}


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
    if sf.stride(-1) != 1:
        # Column-major (TMA-aligned) scale grids: a uint8 view of a non-unit last stride is a hard
        # error here ("must be 1 to view Int as Byte", T13g gate), so materialize first.
        sf = sf.contiguous()
    if sf.dtype == torch.int32:
        u8 = sf.view(torch.uint8).reshape(*sf.shape[:-1], sf.shape[-1] * 4)  # 4 ue8m0 bytes per int32, LE
    else:
        u8 = sf.view(torch.uint8)
    return ue8m0_lut(sf.device)[u8.long()]


def _infer_group(dim: int, sdim: int, blk: int | None) -> tuple[int, int]:
    if blk and sdim >= (dim + blk - 1) // blk:
        return blk, (dim + blk - 1) // blk
    return (dim // sdim, sdim) if dim % sdim == 0 else (max(1, (dim + sdim - 1) // sdim), sdim)


def _dequant(x: Any, block_r: int | None, block_c: int | None, dtype: torch.dtype) -> torch.Tensor:
    if not isinstance(x, tuple):
        return x.to(dtype)
    q, sf = x
    # FP4 e2m1 pairs arrive as int8 (T12b packs them bit-exactly as int8) or uint8; two 4-bit values
    # share a byte, so the dequantized width is twice the stored width. Distinguished from an FP8
    # payload by the scale grid: an FP4 weight keeps cols/32 scales while FP8 keeps cols/128.
    # Measured layout (T13): q is int8 (52, 4608, 2560) with scales (52, 4608, 40). 2560 stored
    # bytes = 5120 logical fp4 columns; 40 int32 scales = 160 ue8m0 bytes = 5120/32 groups. So the
    # fp4 test is `stored_cols * 2 == scale_bytes * 32`, with scale bytes = sf_cols * 4.
    is_fp4 = (
        q.element_size() == 1
        and q.dtype in (torch.uint8, torch.int8)
        and sf is not None
        and int(q.shape[-1]) * 2 == int(sf.shape[-1]) * 4 * 32
    )
    if q.dtype == torch.uint8 or is_fp4:
        q = q.view(torch.uint8)
        lut = torch.tensor(_FP4_LUT, dtype=dtype, device=q.device)
        qf = lut[torch.stack([q & 0xF, (q >> 4) & 0xF], dim=-1).reshape(*q.shape[:-1], q.shape[-1] * 2).long()]
    else:
        qf = q.to(dtype)
    if sf is None:
        return qf
    sf_f = _unpack_sf(sf)
    while sf_f.ndim < qf.ndim:
        sf_f = sf_f.unsqueeze(-1)
    R, C = qf.shape[-2], qf.shape[-1]
    gr, kr = _infer_group(R, sf_f.shape[-2], block_r)
    gc, kc = _infer_group(C, sf_f.shape[-1], block_c)
    sf_c = sf_f[..., :kr, :kc].to(dtype)
    if R % gr == 0 and C % gc == 0:
        return (qf.view(*qf.shape[:-2], R // gr, gr, C // gc, gc) * sf_c.unsqueeze(-2).unsqueeze(-1)).reshape_as(qf)
    return qf * sf_c.repeat_interleave(gr, dim=-2).repeat_interleave(gc, dim=-1)[..., :R, :C]


def bf16_gemm_nt(a: torch.Tensor, b: torch.Tensor, d: torch.Tensor, c: torch.Tensor | None = None) -> None:
    if a.shape[0] == 0 or b.shape[0] == 0:
        return
    if c is None and d.dtype == torch.bfloat16 and a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16:
        res = torch.matmul(a, b.t())
        # ``d`` may be a row slice of a grouped-GEMM output (``d[start:end]``), i.e. non-contiguous
        # in the row stride; ``out=`` rejects that layout, so copy instead of narrowing the result.
        if d.is_contiguous():
            torch.matmul(a, b.t(), out=d)
        else:
            d.copy_(res)
        return
    res = torch.matmul(a.float(), b.float().t()) if d.dtype == torch.float32 else torch.matmul(a.to(torch.bfloat16), b.to(torch.bfloat16).t()).float()
    d.copy_((res + c.float() if c is not None else res).to(d.dtype))


cublaslt_gemm_nt = bf16_gemm_nt


def fp8_fp4_gemm_nt(a: Any, b: Any, d: torch.Tensor, c: torch.Tensor | None = None, recipe: tuple[int, int, int] = (1, 1, 32), **kwargs: Any) -> None:
    aq, bq = (a[0] if isinstance(a, tuple) else a), (b[0] if isinstance(b, tuple) else b)
    if aq.shape[0] == 0 or bq.shape[0] == 0:
        return
    gm, gn, gk = recipe
    dt = torch.float32 if d.dtype == torch.float32 else torch.bfloat16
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
    af, bf = a.float(), b.float()
    if n_splits == 1:
        out_mul.copy_(torch.matmul(af, bf.t())); sqr_sum.copy_((af * af).sum(dim=-1)); return
    for s, (ac, bc) in enumerate(zip(torch.tensor_split(af, n_splits, dim=-1), torch.tensor_split(bf, n_splits, dim=-1))):
        out_mul[s].copy_(torch.matmul(ac, bc.t())); sqr_sum[s].copy_((ac * ac).sum(dim=-1))


def _grouped_gemm_impl(a: Any, bq: torch.Tensor, b_sf: torch.Tensor | None, d: torch.Tensor, m_indices: torch.Tensor,
                       use_psum_layout: bool, recipe_b: tuple[int, int], dt: torch.dtype,
                       recipe_a: tuple[int, int] = (1, 32)) -> None:
    # `a` may be an fp8 activation with its block scales (deep_ep dispatch payload); dequantize the
    # whole matrix once so every expert slice is bf16 like the weight slice.
    if isinstance(a, tuple):
        a = _dequant(a, recipe_a[0], recipe_a[1], dt)
    if a.shape[0] == 0:
        return
    get_bg = lambda g: bq[g] if b_sf is None else _dequant((bq[g], b_sf[g]), recipe_b[0], recipe_b[1], dt)
    if use_psum_layout:
        start = 0
        for g, end in enumerate(m_indices.tolist()):
            if end > start:
                bf16_gemm_nt(a[start:end], get_bg(g), d[start:end], None)
            start = end
        return
    for g in range(bq.shape[0]):
        idx = (m_indices == g).nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() > 0:
            tmp = torch.empty((idx.numel(), d.shape[1]), dtype=d.dtype, device=d.device)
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
    _c = lambda x: (x[0].contiguous(), x[1].contiguous()) if isinstance(x, tuple) else x.contiguous()
    return _c(src_l1), _c(src_l2)


def fp8_einsum(expr: str, a: Any, b: Any, d: Any, recipe: tuple[int, int, int] = (1, 1, 32), **kwargs: Any) -> None:
    gm, gn, gk = recipe
    res = torch.einsum(expr, _dequant(a, gm, gk, torch.float32), _dequant(b, gn, gk, torch.float32))
    if isinstance(d, tuple):
        out_q, out_sf = d
        blk = res.view(*res.shape[:-1], res.shape[-1] // gk, gk)
        sf_p2 = torch.exp2(torch.ceil(torch.log2(blk.abs().amax(dim=-1).clamp(min=1e-12) / 448.0)))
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
    logits = torch.matmul(hidden_states.float(), weight.float().t())
    scores = torch.sqrt(F.softplus(logits)) if scoring_func == "sqrtsoftplus" else torch.sigmoid(logits)
    sel = scores + bias.float() if bias is not None else scores
    if image_bias is not None and image_token_mask is not None:
        sel = torch.where(image_token_mask.bool().unsqueeze(-1), scores + image_bias.float(), sel)
    _, idx = torch.topk(sel, k=num_topk, dim=-1, sorted=False)
    w = scores.gather(-1, idx); w = (w / w.sum(dim=-1, keepdim=True).clamp(min=1e-12)) * routed_scaling_factor
    if mask is not None: w = w * mask.float().unsqueeze(-1)
    res = (idx.to(torch.int32), w.to(torch.float32))
    if out is not None: out[0].copy_(res[0]); out[1].copy_(res[1]); return out
    return res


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


def bf16_mega_moe(out, gate_up_weights, down_weights, sym_buffer, *, shared_l1_weights=None, shared_l2_weights=None, cumulative_local_expert_recv_stats=None, activation="swiglu", activation_clamp=None, fast_math=True) -> None: _mega_moe(out, gate_up_weights, down_weights, sym_buffer, shared_l1_weights, shared_l2_weights, cumulative_local_expert_recv_stats, activation, activation_clamp, fast_math, False)
def fp8_fp4_mega_moe(out, gate_up_weights, down_weights, sym_buffer, *, shared_l1_weights=None, shared_l2_weights=None, cumulative_local_expert_recv_stats=None, activation="swiglu", activation_clamp=None, fast_math=True) -> None: _mega_moe(out, gate_up_weights, down_weights, sym_buffer, shared_l1_weights, shared_l2_weights, cumulative_local_expert_recv_stats, activation, activation_clamp, fast_math, True)
def mega_mhc(x, residual, prev_pre_mix, post_mix, comb_res_mix, *, fn, mix_scales, mix_bases, hc_mult, hc_norm_eps, hc_pre_eps, hc_post_scale, sinkhorn_eps, num_sinkhorn_iters, rmsnorm_weight, rmsnorm_eps, rmsnorm_scale, new_residual, new_prev_mix, new_post_mix, new_comb_res_mix, y_bf16, y_fp8=None, y_gemm_sf=None, y_routed_sf=None, y_shared_sf=None, shared_sf_block_m=0) -> None: raise NotImplementedError("deep_gemm.mega_mhc is a placeholder pending P5 calibration")
# ---------------------------------------------------------------------------------------------
# T13k: the four ``*_mqa_logits`` entries + their three schedule-metadata producers.
#
# Contract read from the only caller (upstream 8b16149 ``models/v4_modules/index_attn.py``; the
# upstream CUDA kernel is not in the tree, so nothing below is reconstructed from kernel memory):
#   kv      (k_q[K,D] (e4m3 | packed e2m1 int8), k_sf[K,D/32] ue8m0 codes). The row index is the
#           *global* key index that ks/ke address (prefill K is the gathered compressed index-K,
#           index_attn.py:_load_prefill_kv).
#   q       (q_q[T,H,D], q_sf[T,H,D/32]); decode passes q.unsqueeze(1) -> [T,1,H,D]. Row i is query
#           row i of the chunk; a row scores *all* keys of its own sequence (MQA: no KV split).
#   kv_cache uint8[n_blocks, block_size, 1, bytes_per_token], FP4_INDEX_KV_FORMAT (cache_common.py:
#           block-wide sections, e2m1 D/2 bytes then ue8m0 D/32 bytes, no cast). Slot numbering is
#           slot = block_tables[b] * block_size + offset, and a -1 table entry is an absent page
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
#
# Build quirks this code works around (torch_musa 2.9.1, measured during T13k):
#   * ``Tensor.view(dtype)`` is not byte-faithful (it upcasts to the container width), so scale
#     bytes are read through numpy on the host -- the grids are D/32-wide and small;
#   * a uint8 scale grids aliasing int32 storage ties one *int32 word* (four ue8m0 codes) to 32
#     payload elements, so one payload row carries four codes, not 32;
#   * a broadcast through a non-contiguous operand can reshape to a zero-size leading dim.
# ---------------------------------------------------------------------------------------------
_MQA_NEG = -1.0e30
_MQA_WORD = 32          # payload elements covered by one int32 scale word (four ue8m0 codes)

# Per-call arguments the upstream kernel reads from its schedule metadata, which the replacement
# schedule does not carry: the caller stashes them right before each call.
_MQA_BT: list = [None]     # block_tables [int32, T x max_blocks] of the current decode call
_MQA_CAND: list = [None]   # candidate block ids [int32, T x n_candidate_blocks] of the current call


def stored_dim(q: torch.Tensor) -> int:
    """Values stored per row of a 1-byte payload: two per byte for a packed e2m1 word."""
    return int(q.shape[-1]) * 2 if q.dtype in (torch.uint8, torch.int8) else int(q.shape[-1])


def _mqa_bytes(x: torch.Tensor) -> torch.Tensor:
    """uint8 view of a 1-byte payload (int8 / uint8) as ``[rows, stored]``."""
    flat = x.reshape(-1, int(x.shape[-1]))
    return flat.view(torch.uint8)


def _mqa_fp4_vals(raw: torch.Tensor) -> torch.Tensor:
    """Packed e2m1 bytes [rows, stored] -> fp32 [rows, 2 * stored], low nibble first (``_FP4_LUT``)."""
    lut = torch.tensor(_FP4_LUT, dtype=torch.float32, device=raw.device)
    nib = torch.stack([raw & 0xF, (raw >> 4) & 0xF], dim=-1).reshape(int(raw.shape[0]), int(raw.shape[-1]) * 2)
    return lut[nib.long()]


def _mqa_codes(sf: torch.Tensor, words: int, device: torch.device) -> torch.Tensor:
    """First ``words`` ue8m0 codes of every scale row, as fp32 powers of two lookups on ``device``.

    Every code byte is read numerically (``to(int64)``), one row at a time: on this torch_musa build
    ``Tensor.view(torch.uint8)`` is not byte-faithful and a host round-trip of a *derived* tensor can
    lose its device, so neither is used. The grid is tiny (D/32 codes per row)."""
    table = ue8m0_lut(device)
    rows = sf.reshape(-1, int(sf.shape[-1]))
    out = [table[rows[i].to(torch.int64)[:words].to(device)] for i in range(int(rows.shape[0]))]
    if not out:
        return torch.empty(0, words, dtype=torch.float32, device=table.device)
    return torch.stack(out).float()                                       # [scale rows, words]


def _mqa_dequant(x: Any, dim: int) -> torch.Tensor:
    """Index Q/K -> fp32 [rows, dim] (``dim`` counts *values*; a packed e2m1 byte holds two).

    Element by element in the caller's grid order, so no layout assumption survives: this build's
    ``Tensor.view(torch.uint8)`` upcasts ``int8`` to a 4-byte slot, ``reshape`` rejects a trailing
    32-wide split, and ``uint8`` grids report an alias width. Each 32-value group takes the next
    ue8m0 code of its governing scale row (fp4: the nibble halves and the second packing part share
    it). Cost is fine for a reference (a 40-key grid is 2.5 k elements)."""
    q, sf = (x[0], x[1]) if isinstance(x, tuple) else (x, None)
    if sf is not None and q.dtype in (torch.uint8, torch.int8) and int(sf.shape[-1]) == 4 * int(q.shape[0]):
        q, sf = sf, q                                                      # (payload, sf) passed swapped
    fp4 = q.dtype in (torch.uint8, torch.int8)
    stored = int(q.shape[-1])
    n_rows = int(q.numel()) // max(1, stored)
    rows = q.reshape(n_rows, stored).to(torch.int64).cpu()
    grid = sf.reshape(-1, int(sf.shape[-1])).to(torch.int64).cpu() if sf is not None else None
    words = int(grid.shape[-1]) if grid is not None else 0
    table = ue8m0_lut(q.device)
    out = torch.empty((n_rows, int(dim)), dtype=torch.float32, device=q.device)
    per = 2 if fp4 else 1
    # one governing scale row per stored row; fp4 packs two values per stored element
    row_src = [min(int(grid.shape[0]) - 1, (r * int(grid.shape[0])) // max(1, n_rows)) if grid is not None else 0
               for r in range(n_rows)]
    vals: list = []
    for r in range(n_rows):
        for c in range(int(stored)):
            b = int(rows[r, c])
            if fp4:
                vals.append((_FP4_LUT[b & 0xF], _FP4_LUT[(b >> 4) & 0xF]))
            else:
                vals.append(b)
        # fp4 rows hold 2 * stored values; e4m3 holds one value per stored element
        flat = torch.tensor([v for pair in vals for v in (pair if fp4 else (pair,))], dtype=torch.float32)
        take = flat[: int(dim)]
        if grid is not None:
            codes = grid[row_src[r], : min(words, take.numel() // _MQA_WORD)]
            if codes.numel():
                for g in range(int(codes.numel())):
                    take[g * _MQA_WORD:(g + 1) * _MQA_WORD] *= table[int(codes[g])].item()
        out[r, : take.numel()] = take.to(q.device)
        vals = []
    return out


def _mqa_gather(x: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Rows of ``x[N, D]`` at ``offset[T, n]`` -> [T, n, D]; out-of-range indices read as zeros."""
    n = int(x.shape[0])
    flat = offset.to(device=x.device, dtype=torch.int64).reshape(-1)
    ok = (flat >= 0) & (flat < n)
    rows = x.reshape(n, -1).index_select(0, torch.where(ok, flat, torch.zeros_like(flat)))
    return rows.reshape(*offset.shape, x.shape[-1]) * ok.reshape(*offset.shape, 1).to(rows.dtype)


def _mqa_score(qh: torch.Tensor, kf: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """[T, N] bf16: sum_h relu(q[t,h,:] @ k[t,n,:]) * w[t,h], fp32 accumulation; ``kf`` is [T, N, D]."""
    T = int(qh.shape[0])
    kt = kf.contiguous().transpose(1, 2).contiguous()                     # [T, D, N], materialized
    hd = torch.bmm(qh.contiguous(), kt).relu()                            # [T, H, N]
    return torch.bmm(w.to(qh.device).float().reshape(T, 1, -1), hd).squeeze(1).to(torch.bfloat16)


def _mqa_pad(score: torch.Tensor, klen: torch.Tensor, block: int | None) -> torch.Tensor:
    """Fill the columns a row must not select: past klen, or past the last block holding klen."""
    klen = klen.to(device=score.device, dtype=torch.int64).reshape(-1, 1)
    cols = torch.arange(int(score.shape[1]), device=score.device).reshape(1, -1)
    valid = cols < klen
    if block:
        valid = valid | (torch.div(cols, int(block), rounding_mode="floor")
                         >= torch.div((klen - 1).clamp_min(0), int(block), rounding_mode="floor"))
    return score.masked_fill(~valid, _MQA_NEG)


def _mqa_value_dim(q, kv) -> int:
    """D in *values* (a packed e2m1 byte holds two): the key row states it, and the query must agree."""
    kq = kv[0]
    stored = int(kq.numel() // kq.shape[0])                               # stored values per key row
    fp4 = kq.dtype in (torch.uint8, torch.int8)
    return stored * 2 if fp4 else stored


def _mqa_qh(q, dim: int) -> torch.Tensor:
    """Query heads [T, H, dim] in fp32; one scale row per query position is shared by all heads."""
    qq, sf = (q[0], q[1]) if isinstance(q, tuple) else (q, None)
    T = int(q[0].shape[0]) if isinstance(q, tuple) and q[0].dim() >= 2 else (
        int(q[0].numel() // q[1].shape[-1]) if isinstance(q, tuple) else int(qq.shape[0]))
    if sf is not None and int(sf.shape[-1]) == 4 * T:                     # (payload, sf) passed swapped
        qq, sf = sf, qq
    res = _mqa_dequant((qq, sf) if sf is not None else qq, dim)           # [stored rows, stored values]
    return res


def _mqa_qk(q, kv) -> tuple[torch.Tensor, torch.Tensor]:
    """Query heads [T, H, D] and keys [K, D] in fp32 (D from the packed byte width, never from a scale
    word, whose alias width is unreliable on this build)."""
    dim = _mqa_value_dim(q, kv)
    kf = _mqa_dequant(kv, dim).reshape(-1, dim)                           # keys: one row per key
    qf = _mqa_qh(q, dim)                                                  # [stored rows, stored values]
    qd = (q[1] if isinstance(q, tuple) else q)                            # the (T, ...) side of the pair
    T = int(qd.shape[0]) if qd.dim() >= 2 else (int(qd.numel() // dim) if qd.numel() % dim == 0 else 1)
    H = int(qf.numel()) // T // dim                                       # values per position / D
    return qf.reshape(T, H, dim), kf


def _mqa_candidates(cand: torch.Tensor, kv_len: int, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Column -> logical key position for the candidate-block grid.

    ``candidate_blocks`` rows hold sequence-local block ids (negative = absent) and the kernel scores
    the grid in the *row's own slot order*: ``restore_candidate_indices_inplace`` maps slot ``s`` back
    with ``candidate_blocks[t, s // block] * block + s % block`` (candidate_blocks.py:180-182). A
    slot whose position is not below the row's key count is invalid (``_MQA_NEG`` fill)."""
    T, nb = int(cand.shape[0]), int(cand.shape[1])
    slots = torch.arange(nb * block, device=cand.device)
    pos = cand.long().gather(1, (slots // block).reshape(1, -1).expand(T, -1)) * block + slots % block
    valid = (pos >= 0) & (pos < int(kv_len))
    return pos.masked_fill(~valid, 0), valid


def get_sparse_mqa_logits_metadata(ks, ke, num_kv_tokens, absolute_candidate_blocks, q_dtype, candidate_block_size, use_unaligned_ks=False) -> torch.Tensor:
    """Schedule hint only: the caller caches the result and never indexes it (the sparse kernel
    walks the candidate grid itself), so an empty int32 tensor is the whole contract."""
    return torch.empty(0, dtype=torch.int32, device=ks.device)


def get_paged_mqa_logits_metadata(context_lens, block_size, num_sms=None, *, indices=None) -> torch.Tensor:
    return torch.empty(0, dtype=torch.int32, device=context_lens.device)


def get_paged_sparse_mqa_logits_metadata(context_lens, block_tables, query_indices, block_size, candidate_blocks, q_dtype, candidate_block_size) -> torch.Tensor:
    return torch.empty(0, dtype=torch.int32, device=context_lens.device)


def fp8_fp4_mqa_logits(q, kv, weights, ks, ke, max_seqlen_k: int = 0) -> torch.Tensor:
    """Prefill, dense: keys live in the global coordinates of ``kv``, row t reads [ks[t], ke[t])."""
    qh, kf = _mqa_qk(q, kv)                                               # [T, H, D], [K, D]
    T = min(int(qh.shape[0]), int(ks.shape[0]))                           # chunk rows (ks may be a prefix)
    klen = (ke[:T] - ks[:T]).long().to(kf.device)
    n = int(klen.max()) if T else 0
    off = ks[:T].long().to(kf.device).reshape(T, 1) + torch.arange(n, device=kf.device).reshape(1, -1)
    qh, weights = qh[:T], weights[:T]
    off = off.reshape(T, n) if off.numel() == T * n else off              # [T, n] window of every row
    return _mqa_pad(_mqa_score(qh, _mqa_gather(kf, off), weights), klen, None)


def fp8_fp4_sparse_mqa_logits(q, kv, weights, schedule_metadata, num_candidate_blocks, candidate_block_size, use_unaligned_ks: bool = False) -> torch.Tensor:
    """Prefill, candidate blocks: one column per (candidate block slot, offset) of the row."""
    T, b = int(weights.shape[0]), int(candidate_block_size)
    qh, kf = _mqa_qk(q, kv)
    pos, valid = _mqa_candidates(_MQA_CAND[0], int(kf.shape[0]), b)
    return _mqa_score(qh, _mqa_gather(kf, pos), weights).masked_fill(~valid, _MQA_NEG)


def fp8_fp4_paged_mqa_logits(q, kv_cache, weights, context_lens, block_tables, schedule_metadata, max_context_len, *, indices=None, use_ascend_kv_layout: bool = False) -> torch.Tensor:
    """Decode, dense: row t scores the first klen[t] compressed keys of its own sequence."""
    _MQA_BT[:] = [block_tables.contiguous()]
    klen = context_lens.reshape(-1).long()
    T, n = int(klen.shape[0]), (int(klen.max()) if klen.numel() else 0)
    sel = torch.arange(n, device=klen.device).reshape(1, -1).expand(T, -1)
    return _mqa_paged(q, kv_cache, weights, sel)


def fp8_fp4_paged_sparse_mqa_logits(q, kv_cache, weights, schedule_metadata, num_candidate_blocks, candidate_block_size) -> torch.Tensor:
    """Decode, candidate blocks: keys come from the candidate grid, paged through the block table."""
    b = int(candidate_block_size)
    pos, valid = _mqa_candidates(_MQA_CAND[0], int(kv_cache.shape[0]) * int(kv_cache.shape[1]), b)
    return _mqa_paged(q, kv_cache, weights, pos).masked_fill(~valid, _MQA_NEG)


def _mqa_paged(q, kv_cache, weights, sel: torch.Tensor) -> torch.Tensor:
    """``sel[t, w]`` are logical compressed-key positions; each maps through the row's block table
    (``_MQA_BT[0]``) to a kv_cache slot, and a -1 page reads as zero."""
    T, n = int(sel.shape[0]), int(sel.shape[1])
    per_blk = int(kv_cache.shape[1])
    rec = int(kv_cache.shape[-1])                       # bytes per compressed token (block-wide sections)
    dim = next((d for d in range(32, 4097, 32) if d // 2 + d // 32 == rec), None)   # e2m1: D/2 + D/32
    dim = dim or next((d for d in range(128, 4097, 128) if d + d // 32 == rec), 0)   # e4m3: D + D/32
    dim = dim or 2 * (rec * 32 // 33)
    qh = _mqa_qh(q, dim)                                                 # [positions, values]
    qh = qh.reshape(T, int(qh.numel()) // max(1, T) // dim, dim)          # [T, H, D]
    raw = kv_cache.reshape(-1, rec).view(torch.uint8).reshape(-1, rec)   # [blocks * per_blk, rec bytes]
    pages = _MQA_BT[0].to(kv_cache.device).long()
    block = per_blk if n >= per_blk else max(1, n)
    page = pages.gather(1, torch.div(sel.long(), block, rounding_mode="floor").clamp(0, int(pages.shape[1]) - 1))
    slot = page * block + sel.long() % block                             # [T, n] physical rows
    rows = _mqa_gather(raw, slot)                                        # [T, n, rec] fp32 (cast)
    v = rows[:, :, : dim // 2].reshape(-1, dim // 2).to(torch.uint8)
    v = _mqa_fp4_vals(v).reshape(T, -1, dim)                              # fp32 keys of every row
    codes = rows[:, :, dim // 2:].long().to(rows.device)                   # ue8m0 codes, [T, n, D/32]
    scales = ue8m0_lut(rows.device)[codes]                                # fp32 powers of two
    return _mqa_score(qh, _mqa_scale_rows(v, scales), weights)


def _mqa_scale_rows(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Apply one scale per 32 values, group by group (no 3-D reshape: see the build quirks)."""
    T, n = int(values.shape[0]), int(values.shape[1])
    out = values.clone()
    for g in range(int(scales.shape[-1])):
        out[:, :, g * _MQA_WORD:(g + 1) * _MQA_WORD] *= scales[:, :, g].reshape(T, n, 1)
    return out

class SymmBuffer:
    def __init__(self, group: Any = None, num_experts: int = 1, num_max_tokens_per_rank: int = 1, num_topk: int = 1,
                 hidden: int = 1, intermediate_hidden: int = 1, num_shared_experts: int = 0, mma_type: str = "bf16xbf16",
                 activation: str = "swiglu", base: Any = None, **kwargs: Any) -> None:
        self.group, self.num_max_tokens_per_rank = group, int(num_max_tokens_per_rank)
        dev = torch.device("musa", torch.musa.current_device()) if hasattr(torch, "musa") and torch.musa.is_available() else torch.device("cpu")
        x_dt = torch.float8_e4m3fn if str(mma_type).startswith("fp8") else torch.bfloat16
        self.x = torch.empty((self.num_max_tokens_per_rank, int(hidden)), dtype=x_dt, device=dev)
        self.x_sf = torch.empty((self.num_max_tokens_per_rank, max(1, int(hidden) // 128)), dtype=torch.int32, device=dev)
        self.topk_idx = torch.empty((self.num_max_tokens_per_rank, int(num_topk)), dtype=torch.int32, device=dev)
        self.topk_weights = torch.empty((self.num_max_tokens_per_rank, int(num_topk)), dtype=torch.float32, device=dev)
        self.shared_l1_acts_sf = torch.empty((self.num_max_tokens_per_rank, max(1, int(intermediate_hidden) // 128)), dtype=torch.int32, device=dev)
        self.buffer = SimpleNamespace(nbytes=sum(t.numel() * t.element_size() for t in (self.x, self.x_sf, self.topk_idx, self.topk_weights, self.shared_l1_acts_sf)))
    def destroy(self) -> None: self.buffer.nbytes = 0


def get_theoretical_mk_alignment_for_contiguous_layout() -> int: return 128
def set_mk_alignment_for_contiguous_layout(alignment: int) -> None: global _MK_ALIGNMENT; _MK_ALIGNMENT = int(alignment)
def get_mk_alignment_for_contiguous_layout() -> int: return _MK_ALIGNMENT
def get_block_m_for_mega_moe(ep_size: int, num_physical_experts: int, num_max_tokens_per_rank: int, num_tokens: int, num_physical_topk: int, mma_type: str) -> int: return 64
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
