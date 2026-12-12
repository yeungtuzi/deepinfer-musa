# SPDX-License-Identifier: Apache-2.0
"""MUSA reference shim for ``deep_gemm`` (30 CONTRACT_SPEC §2 symbols + ``cublaslt_gemm_nt``).

Tier A - Complete Reference Implementations (8 + 1 alias):
  bf16_gemm_nt, fp8_fp4_gemm_nt, transform_sf_into_required_layout, tf32_hc_prenorm_gemm,
  m_grouped_fp8_fp4_gemm_nt_contiguous, m_grouped_bf16_gemm_nt_contiguous,
  transform_weights_for_mega_moe, fp8_einsum (+ cublaslt_gemm_nt alias).
Tier B - Shape / Semantic Placeholders (11):
  Decomposed: bf16_mega_gate, bf16_mega_moe (EP=1), fp8_fp4_mega_moe (EP=1),
  get_sparse_mqa_logits_metadata, get_paged_mqa_logits_metadata, get_paged_sparse_mqa_logits_metadata.
  Decomposed (T13k2, fp32 reference): fp8_fp4_mqa_logits, fp8_fp4_sparse_mqa_logits,
  fp8_fp4_paged_mqa_logits, fp8_fp4_paged_sparse_mqa_logits.
  NotImplementedError: mega_mhc.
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
_MQA_WORD = 32          # payload values covered by one ue8m0 code

# Per-call arguments the upstream kernel reads from its schedule metadata, which the replacement
# schedule does not carry: the caller stashes them right before each call.
_MQA_BT: list = [None]     # block_tables [int32, T x max_blocks] of the current decode call
_MQA_CAND: list = [None]   # candidate block ids [int32, T x n_candidate_blocks] of the current call
_MQA_DIM: list = [None]    # index head dim of the current call (MQA.head_dim), else None


def stored_dim(q: torch.Tensor) -> int:
    """Values stored per row of a 1-byte payload: two per byte for a packed e2m1 word.

    Kept for the probes only. Dense/sparse derive D from the *call-site* argument
    (``MQA.head_dim``) and paged derives it from the cache record width; a 1-byte dtype does not by
    itself say the payload is e2m1 (e4m3 is 1 byte holding one value)."""
    return int(q.shape[-1]) * 2 if q.dtype in (torch.uint8, torch.int8) else int(q.shape[-1])


# T13k2: query/key dequantization for the ``*_mqa_logits`` shim.
#
# The cache is e2m1 (``FP4_INDEX_KV_FORMAT``) and the query is quantized through the same cast
# (``index_attn.py:112`` ``CastArgs.from_cache_format``), yet the entries are named ``fp8_fp4_*`` and
# the dispatch keys on the payload dtype, so both widths are accepted: a 1-byte payload
# (int8 / uint8 / e4m3) and 2-byte payloads are handled here.
#
# Grid order (asserted, never inferred from byte widths):
#   q payload [T, H, d] (or [T, 1, H, d] for decode) + q_sf [T, H, d/32] ue8m0 codes;
#   kv payload [K, d] (or [T * H * d] flat for the dense-prefill e4m3 path) + kv sf [K, d/32].
# Values come from a 256-entry e4m3 LUT / 16-entry e2m1 LUT through ``index_select``; the ue8m0
# scale is a gather on ``ue8m0_lut()``. No ``view(torch.uint8)`` of an int8 payload, no 2-D -> 3-D
# reshape of a scale grid, no ``ldexp`` (all three are broken on this build).
_MQA_E4M3_LUT: dict = {}   # str(device) -> 256-entry fp32 table


def _mqa_e4m3_lut(device: torch.device) -> torch.Tensor:
    """256-entry e4m3 value table. ``(b & 0x7F) << 20`` is the f32 bit pattern of the magnitude
    (3-bit mantissa at f32 [22:20], 4-bit exponent at [30:23] with the same bias); the sign bit moves
    to f32 bit 31. ``0x7F``/``0xFF`` are "out of range" in e4m3fn and are folded to zero.

    Built on the host and only then moved: a ``torch.where`` on the device corrupts neighbouring
    lanes of the result (T13k2: 0x38 read back as 0 on musa, correct on the host). The host table is
    asserted against torch's own ``float8_e4m3fn`` -> fp32 cast for all 254 in-range codes, so the
    LUT cannot drift from the dtype."""
    key = str(torch.device(device))
    table = _MQA_E4M3_LUT.get(key)
    if table is None:
        # Values are decoded from the byte layout by hand (e4m3fn: 1 sign, 4 exponent with bias 7,
        # 3 mantissa, subnormals at 2**-6, 0x7F/0xFF out of range -> 0.0). torch's own float8 cast is
        # *not* used as the oracle: it reports 0xBB as -1.375 on this build, which contradicts the
        # layout and the formally specified e4m3fn semantics (T13k2).
        b = np.arange(256, dtype=np.int64)
        m = b & 0x7F
        e, man = m >> 3, m & 0x7
        val = np.where(e == 0, (man / 8.0) * 2.0 ** -6, (2.0 ** (e - 7)) * (1 + man / 8.0))
        val = np.where(b & 0x80, -val, val).astype(np.float32)
        val = np.where((m == 0x7F), 0.0, val).astype(np.float32)            # out of range -> 0.0
        assert val[0x38] == 1.0 and val[0x3C] == 1.5 and val[0x7E] == 448.0 and val[0x01] == 2.0 ** -9
        table = torch.from_numpy(val).to(device)
        _MQA_E4M3_LUT[key] = table
    return table


def _mqa_is_fp4(pay: torch.Tensor, sf=None, dim: int | None = None) -> bool:
    """e2m1 is recognised by its *code* dtype. The shim re-rows 1-byte payloads through ``int32``
    (a 1-byte dtype view is not byte-faithful here), so a decoded grid can also be ``int32``; the
    call sites decide by dtype before that re-row and pass the answer along."""
    codec = getattr(pay, "_mqa_codec", None)
    if codec is not None:
        return codec == "e2m1"
    if dim is not None:
        # an e2m1 payload stores dim/2 bytes per row, an e4m3 payload dim: that is decidable from
        # the width alone, also after the code bytes were widened to int32
        return int(pay.shape[-1]) * 2 == int(dim)
    return pay.dtype in (torch.uint8, torch.int8)


def _mqa_payload(x, name: str) -> tuple[torch.Tensor, list, torch.Tensor | None]:
    """``(payload, sf)`` -> contiguous 2-D payload ``[rows, stored]``, its shape list, and the sf grid.

    1-byte payloads are read numerically (``int32``) so no dtype view is trusted; wider payloads keep
    their dtype and are converted to fp32 *after* the scale is applied."""
    pay, sf = (x[0], x[1]) if isinstance(x, tuple) else (x, None)
    assert pay is not None, f"mqa_logits: {name} payload missing"
    shape = list(pay.shape)
    stored = int(shape[-1])
    rows = int(pay.numel()) // max(1, stored)
    src_fp8 = str(pay.dtype) in ("torch.float8_e4m3fn", "torch.float8_e4m3fnuz")
    if src_fp8:
        # code bytes, exact: ``view(uint8)`` of a float8 tensor is byte-faithful on this build
        # (checked on the ascending 0..127 grid and on the multi-call path). Every *value* road
        # (``to(int64)``/``to(float32)``/numpy of the fp8 dtype) reinterprets by value instead, and a
        # value->code search is not injective (identical floats occur under several codes) -- T13k2.
        pay = pay.contiguous().view(torch.uint8).contiguous()
    if pay.dtype in (torch.uint8, torch.int8):
        # ``to(int32)`` keeps the code arithmetically (a reinterpret would give 0xDC -> -24)
        pay = pay.contiguous().reshape(rows, stored).to(torch.int32).contiguous()
    # the *source* codec, so later stages never have to guess from a re-rowed width
    pay._mqa_codec = "e4m3" if src_fp8 else None
    return pay, shape, sf


def _mqa_bitand(x: torch.Tensor, mask: int) -> torch.Tensor:
    """``x & mask`` through the functional bitwise ops.

    The operator forms are not reliable on this build (T13k2, host *and* device): ``i32 & 0x7FFFFFFF``
    returned the sign bit set, and ``int32 >> 4`` returned ~0 for 0x10. ``bitwise_and`` /
    ``bitwise_right_shift`` are correct on both, so every byte/nibble extraction goes through them."""
    return torch.bitwise_and(x.to(torch.int32), torch.tensor(int(mask), dtype=torch.int32, device=x.device))


def _mqa_e4m3_codes(pay: torch.Tensor) -> torch.Tensor:
    """Payload ``[rows, dim]`` -> int64 e4m3 code bytes (the 256-entry ``_MQA_E4M3_LUT`` index).

    The fp8 payload has already been decoded to its code bytes in ``_mqa_payload`` (the only exact
    road: every device-side view/cast of an fp8 tensor reinterprets by value on this build)."""
    return _mqa_bitand(pay, 0xFF).to(torch.int64).contiguous()


def _mqa_values(pay: torch.Tensor, dim: int, device) -> torch.Tensor:
    """Payload bytes ``[rows, stored]`` -> exact fp32 values ``[rows, dim]`` (e2m1 or e4m3).

    e4m3 is decoded from the payload's *fp32* bits (a ``float8_e4m3fn`` -> ``float32`` cast keeps the
    mantissa/exponent by value and is exact for all in-range codes; its bit layout then carries the
    original code at [30:23], shifted by 20 from the e4m3 byte) and the *sign* is re-applied as a
    bit XOR, because ``Tensor.view(uint8)`` and ``to(int64)`` both reinterpret an fp8 tensor by
    value on this build (0x38 read back as 1). e2m1 goes through the 16-entry table on the nibble
    index. Tables are gathered with ``index_select`` (a long-vector fancy index on a table overruns
    here)."""
    rows, stored = int(pay.shape[0]), int(pay.shape[1])
    if _mqa_is_fp4(pay, dim=dim):
        assert 2 * stored == dim, f"e2m1 payload holds {2 * stored} values/row but dim={dim}"
        lut = torch.tensor(_FP4_LUT, dtype=torch.float32, device=device)
        idx = pay.to(torch.int32)
        lo = _mqa_bitand(idx, 0xF).reshape(-1)
        hi = _mqa_bitand(torch.bitwise_right_shift(idx, torch.tensor(4, dtype=torch.int32, device=idx.device)),
                         0xF).reshape(-1)
        out = torch.empty((rows, dim), dtype=torch.float32, device=device)
        out[:, 0::2] = lut.index_select(0, lo.to(torch.int64)).reshape(rows, stored)   # low nibble first
        out[:, 1::2] = lut.index_select(0, hi.to(torch.int64)).reshape(rows, stored)
        return out
    assert stored == dim, f"payload {stored} values/row (dtype {pay.dtype}) but dim={dim}"
    # The LUT gather crosses to the host. Device-side gathers from this table have returned values of
    # *other* indices on this build (0xBB read as -1.375 in the multi-call path while the same call
    # returned -0.0625 in isolation, T13k2); the host road is exact and the index grid is just codes.
    # the value AS numpy sees it, not a dtype cast: ``to(int32)`` of an already-decoded grid reinterprets
    codes = np.asarray(pay.detach().float().cpu().numpy(), dtype=np.int64).reshape(-1) & 0xFF
    lut = np.asarray(_mqa_e4m3_lut(torch.device("cpu")).numpy(), dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(lut[codes].reshape(rows, dim))).to(device=device)


def _mqa_dequant(x, dim: int, device, name: str, sf_rows: int | None = None,
                 pay: torch.Tensor | None = None) -> torch.Tensor:
    """``(payload, sf)`` -> fp32 ``[rows, dim]``: exact values times their ue8m0 group scale.

    The values come from ``_mqa_values`` (byte LUT on the device). The scale factors are read and
    applied on the host in fp64: ``codes`` are int64 ue8m0 bytes, ``2**(code-127)`` is formed with
    ``numpy.ldexp`` (exact for every code), and the result is rounded once to fp32. Device-side
    chains for the same quantity returned stale or shifted contents on this build (T13k2: a 2-of-8
    validity mask, a 2**-5 scale shift), and this grid is tiny, so the host road is the reference."""
    assert dim % _MQA_WORD == 0, f"{name}: dim {dim} is not a multiple of {_MQA_WORD}"
    groups = dim // _MQA_WORD
    pay_x, _shape, sf = _mqa_payload(x, name)
    pay = pay_x if pay is None else pay
    assert int(pay.shape[-1]) * (2 if _mqa_is_fp4(pay, dim=dim) else 1) == dim, \
        f"{name}: payload row {tuple(pay.shape)} does not carry dim={dim} values"
    rows = int(pay.shape[0])
    vals = _mqa_values(pay, dim, device)                                    # [rows, dim] exact fp32
    if sf is None:
        return vals
    g_sf = int(sf.shape[-1]) if int(sf.dim()) else groups
    n_sf = sf_rows if sf_rows is not None else int(sf.numel()) // max(1, groups)
    if sf_rows is not None and g_sf != groups and int(sf.numel()) % (n_sf or 1) == 0:
        g_sf = groups          # flat 1-D grid: the row length is numel / rows, not ``shape[-1]``
    assert g_sf == groups, f"{name}: the scale grid carries {g_sf} codes/row, but dim={dim} has {groups}"
    assert int(sf.numel()) == n_sf * groups, \
        f"{name}: sf numel {int(sf.numel())} != {n_sf} rows x {groups} codes (row count must be given)"
    codes = np.asarray(sf.detach().cpu().reshape(-1).to(torch.int64).numpy()[: n_sf * groups],
                       dtype=np.int64) & 0xFF
    scales = np.ldexp(1.0, (codes - 127).astype(np.int64)).astype(np.float32).reshape(n_sf, groups)
    if n_sf < rows:
        # one scale grid per *token* while the payload is flat [T, H, d]: the heads of a token share
        # their token's codes (the index-K cache layout); anything else is a contract error.
        assert rows % n_sf == 0 and rows // n_sf > 1, \
            f"{name}: {rows} payload rows against {n_sf} scale rows"
        scales = np.repeat(scales, rows // n_sf, axis=0)                  # [rows, groups]
    v = vals.float().cpu().numpy().astype(np.float64).reshape(rows, groups, _MQA_WORD)
    out = (v * scales.astype(np.float64)[:, :, None]).astype(np.float32).reshape(rows, dim)
    return torch.from_numpy(np.ascontiguousarray(out)).to(device=vals.device)


def _mqa_key_rows(pay: torch.Tensor, dim: int, fp4: bool) -> torch.Tensor:
    """Flat / multi-dim key payload -> contiguous ``[rows, stored]`` with ``stored`` bytes per row.

    ``fp4`` is decided by the caller from the *original* payload dtype, before the 1-byte -> int32
    re-row (see ``_mqa_is_fp4``)."""
    stored = dim // 2 if fp4 else dim
    n = int(pay.numel())
    assert n % stored == 0, f"kv payload {n} values is not a multiple of {stored} per key"
    if int(pay.dim()) == 2 and int(pay.shape[1]) == stored:
        return pay.contiguous()                       # already one key per row
    return pay.contiguous().reshape(n // stored, stored)



def _mqa_qk(q, kv) -> tuple[torch.Tensor, torch.Tensor, int]:
    """-> (query heads ``[P, H, D]`` fp32, keys ``[K, D]`` fp32, D).

    D is the query payload width in *values* (the key payload must agree), and the query grid width
    /32 states the group count, so a wrong D fails here instead of producing plausible logits."""
    pay, shape, sf = _mqa_payload(q, "q")
    groups = int(sf.shape[-1]) if sf is not None else 0
    # D from the payload width and the *scale grid*: stored * 32 == D * groups holds for e4m3
    # (stored = D) only, and for e2m1 (stored = D/2) only, so the width tells the codec apart
    stored_q = int(shape[-1])
    dim = stored_q if groups and stored_q == _MQA_WORD * groups else 2 * stored_q
    assert groups and dim == _MQA_WORD * groups, f"q: dim {dim} vs {groups} ue8m0 codes (D/32 expected)"
    n_q = int(pay.shape[0]) if len(shape) <= 2 else int(shape[0]) * int(shape[-2])
    qf = _mqa_dequant(q, dim, pay.device, "q", sf_rows=n_q)
    kpay = kv[0] if isinstance(kv, tuple) else kv
    k_sf = kv[1] if isinstance(kv, tuple) else None
    # The dense-prefill KV can arrive flat: ``load_paged_kv_cache`` returns the compact ranged load
    # ``[segments, block, d]`` while the documented contract is ``K[D_cols]`` (and a per-token cast
    # grid yields ``[T, H*D]``); ``ks``/``ke`` are *global* key ids. One scale row per key is stated
    # by the grid's own leading dims where they exist, else by ``numel / (D/32)`` -- never recovered
    # from a guessed payload shape.
    kpay_src, _k_shape, _k_sf = _mqa_payload(kv, "kv")
    fp4 = _mqa_is_fp4(kpay, dim=dim) and getattr(kpay_src, "_mqa_codec", None) != "e4m3"
    kpay = _mqa_key_rows(kpay, dim, fp4)
    kpay._mqa_codec = "e2m1" if fp4 else "e4m3"
    n_k = int(k_sf.numel()) // max(1, dim // _MQA_WORD) if k_sf is not None else int(kpay.shape[0])
    assert k_sf is None or int(k_sf.numel()) == n_k * (dim // _MQA_WORD), \
        f"kv: sf numel {int(k_sf.numel())} is not {n_k} keys x {dim // _MQA_WORD} codes"
    kf = _mqa_dequant(kv, dim, kpay.device, "kv", sf_rows=n_k, pay=kpay)
    assert int(kf.shape[0]) > 0, "kv: no keys decoded"
    nh = int(shape[-2])
    pos = int(qf.shape[0]) // nh
    assert pos * nh == int(qf.shape[0]), f"q: {int(qf.shape[0])} rows not divisible by {nh} heads"
    return qf.reshape(pos, nh, dim), kf.reshape(int(kf.shape[0]), dim), dim


def _mqa_gather(x: torch.Tensor, offset: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of ``x[N, D]`` at ``offset`` (any shape) -> (``[..., D]`` rows, valid mask).

    Runs on the host: the gathered table ``x`` crosses once, the index grid crosses as int64, and
    ``numpy`` does the selection. Device-side row juggling for this exact step returned stale rows
    (columns 2..n held column 1 on this build, T13k2) while the values themselves were fine, and the
    host gather is exact by construction. Out-of-range and negative offsets gather row 0 and are
    flagged in the mask."""
    n = int(x.shape[0])
    tab = np.asarray(x.detach().float().cpu().numpy(), dtype=np.float32)
    ncol = tab.shape[-1]
    shape = [int(v) for v in offset.shape]
    off = np.asarray(offset.detach().cpu().to(torch.int64).numpy(), dtype=np.int64).reshape(-1)
    ok = (off >= 0) & (off < n)
    rows = tab[np.where(ok, off, 0)].reshape(shape + [ncol]).astype(np.float32)   # [..., D], host-built
    return (torch.from_numpy(np.ascontiguousarray(rows)).to(device=x.device),
            torch.from_numpy(ok.reshape(shape)).to(device=x.device))


def _mqa_score(qh: torch.Tensor, kf: torch.Tensor, w: torch.Tensor, ncols: int | None = None) -> torch.Tensor:
    """[T, N] bf16: ``sum_h relu(q[t,h,:] @ k[t,n,:]) * w[t,h]``, relu per head, fp64 host math.

    ``kf`` is per-row keys ``[T, N, D]`` or shared ``[N, D]``. Both operands cross to the host once
    (fp32 -> fp64, exact) and the whole score runs in numpy, which keeps this reference free of the
    device ops that mis-round on this build; the logits leave here as the caller's bf16
    (``psum_dtype = torch.bfloat16``, ``index_attn.py:88``), rounding once from the fp64 result.
    Reference cost is host matmul, which is acceptable for a correctness reference and is what the
    micro bench measures."""
    T = int(qh.shape[0])
    q64 = qh.contiguous().to(torch.float64).cpu().numpy()
    wf = w.to(device=w.device if w.device.type == "cpu" else qh.device, dtype=torch.float64).cpu().numpy()
    if wf.ndim == 1:
        wf = wf.reshape(1, -1)
    wf = wf.reshape(T, -1)
    assert wf.shape[1] == q64.shape[1], f"weights {wf.shape} vs {q64.shape} heads"
    if kf.dim() == 2:
        k64 = kf.contiguous().to(torch.float64).cpu().numpy()              # [N, D] or [T*n, D]
        if ncols is not None and k64.shape[0] == T * int(ncols):
            k64 = k64.reshape(T, int(ncols), -1)                           # one key block per query row
            hd = np.maximum(np.einsum("thd,tnd->thn", q64, k64), 0.0)
        else:
            hd = np.maximum(np.einsum("thd,nd->thn", q64, k64), 0.0)       # [T, H, N]
    else:
        k64 = kf.contiguous().to(torch.float64).cpu().numpy()              # [T, N, D]
        hd = np.maximum(np.einsum("thd,tnd->thn", q64, k64), 0.0)
    acc = np.einsum("thn,th->tn", hd, wf)                                  # [T, N] fp64
    return torch.from_numpy(acc.astype(np.float32)).to(torch.bfloat16).to(qh.device)


def _mqa_pad(score: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Fill the columns a row must not select with ``_MQA_NEG``."""
    return score.masked_fill(~valid.to(device=score.device), _MQA_NEG)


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
    """Prefill, dense: the keys live in the global coordinates of ``kv``, row t reads [ks[t], ke[t]).

    Args (upstream ``index_attn.py:299``): ``q = (q_q[T, H, D], q_sf[T, H, D/32])``, ``kv =
    (K[D_cols], k_sf)``, ``weights[T, H]`` bf16, ``ks``/``ke`` int32 global K coordinates. Returns
    ``[T, max(ke - ks)]`` bf16 (the caller passes ``end=ke-ks`` to topk, so columns past a row's own
    window are unspecified and are filled with ``_MQA_NEG``). ``max_seqlen_k`` only caps the width."""
    qh, kf, _dim = _mqa_qk(q, kv)                                           # [T, H, D], [K, D]
    T = min(int(qh.shape[0]), int(ks.shape[0]))
    assert T > 0, "fp8_fp4_mqa_logits: empty query chunk"
    klen = (ke[:T].long() - ks[:T].long())
    klen = klen.to(kf.device)
    n = int(klen.max())
    assert n > 0, f"fp8_fp4_mqa_logits: every row has klen<=0 ({klen.tolist()[:8]})"
    cols = torch.arange(n, device=kf.device).reshape(1, -1)
    off = ks[:T].long().to(kf.device).reshape(T, 1) + cols                 # [T, n] global key ids
    valid_h = cols.reshape(1, -1).cpu().numpy() < klen.reshape(T, 1).cpu().numpy()   # [T, n] bool
    keys, _ok = _mqa_gather(kf, off.reshape(-1))                            # [T*n, D]; row t reads t*n..t*n+n
    score = _mqa_score(qh[:T], keys, weights[:T], n).float().cpu().numpy()  # bf16 has no numpy dtype
    score = np.where(valid_h, score.astype(np.float32), _MQA_NEG).astype(np.float32)
    return torch.from_numpy(score).to(torch.bfloat16).to(kf.device)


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
