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
def get_sparse_mqa_logits_metadata(ks, ke, num_kv_tokens, absolute_candidate_blocks, q_dtype, candidate_block_size, use_unaligned_ks=False) -> torch.Tensor: return torch.empty(0, dtype=torch.int32, device=ks.device)
def get_paged_mqa_logits_metadata(context_lens, block_size, num_sms=None, *, indices=None) -> torch.Tensor: return torch.empty(0, dtype=torch.int32, device=context_lens.device)
def get_paged_sparse_mqa_logits_metadata(context_lens, block_tables, query_indices, block_size, candidate_blocks, q_dtype, candidate_block_size) -> torch.Tensor: return torch.empty(0, dtype=torch.int32, device=context_lens.device)
def fp8_fp4_mqa_logits(q, kv, weights, ks, ke, max_seqlen_k: int = 0) -> torch.Tensor: raise NotImplementedError("deep_gemm.fp8_fp4_mqa_logits pending T10b/P5")
def fp8_fp4_sparse_mqa_logits(q, kv, weights, schedule_metadata, num_candidate_blocks, candidate_block_size, use_unaligned_ks: bool = False) -> torch.Tensor: raise NotImplementedError("deep_gemm.fp8_fp4_sparse_mqa_logits pending T10b/P5")
def fp8_fp4_paged_mqa_logits(q, kv_cache, weights, context_lens, block_tables, schedule_metadata, max_context_len, *, indices=None, use_ascend_kv_layout: bool = False) -> torch.Tensor: raise NotImplementedError("deep_gemm.fp8_fp4_paged_mqa_logits pending T10b/P5")
def fp8_fp4_paged_sparse_mqa_logits(q, kv_cache, weights, schedule_metadata, num_candidate_blocks, candidate_block_size) -> torch.Tensor: raise NotImplementedError("deep_gemm.fp8_fp4_paged_sparse_mqa_logits pending T10b/P5")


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
