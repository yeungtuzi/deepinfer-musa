# SPDX-License-Identifier: Apache-2.0
"""MUSA reference shim for ``tile_kernels`` (T11a: quant / swiglu / moe_topk_gate / apply_rotary / config)."""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from types import ModuleType
from typing import Any, Optional, Union

import torch
import torch.nn.functional as F
from deepinfer.musa_ops.shims.deep_gemm_shim import ue8m0_lut

QuantTensor = tuple[torch.Tensor, torch.Tensor]
_DEFAULT_CLAMP = {("e4m3", False): 1e-4, ("e4m3", True): 448.0 * (2.0**-9), ("e2m1", False): 6.0 * (2.0**-126), ("e2m1", True): 6.0 * (2.0**-9)}
_num_sms, _use_pdl, _deterministic, _token_alignment, _clamp_min = 0, False, False, 128, _DEFAULT_CLAMP.copy()
_PACK = 4

def is_ascend() -> bool: return False
def get_device() -> str: return "musa"

def get_device_num_sms() -> int:
    if hasattr(torch, "musa") and torch.musa.is_available():
        try: return int(torch.musa.get_device_properties(torch.musa.current_device()).multi_processor_count)
        except Exception: pass
    return 64

def set_num_sms(num_sms: int) -> None:
    global _num_sms; assert int(num_sms) >= 0; _num_sms = int(num_sms)

def get_num_sms() -> int: return get_device_num_sms() if _num_sms == 0 else _num_sms
get_num_ai_cores = get_num_cube_cores = get_num_sms
def get_num_vec_cores() -> int: return get_num_sms() * 2
def get_max_smem_per_sm() -> int: return 65536
def set_token_alignment(token_alignment: int) -> None: global _token_alignment; _token_alignment = int(token_alignment)
def get_token_alignment() -> int: return _token_alignment
def set_pdl(use_pdl: bool) -> None: global _use_pdl; _use_pdl = bool(use_pdl)
def get_pdl() -> bool: return _use_pdl
def use_deterministic_algorithms(enabled: bool) -> None: global _deterministic; _deterministic = bool(enabled)
def get_deterministic_algorithms() -> bool: return _deterministic

def set_amax_clamp_for_quant(fmt: str, use_e4m3_sf: bool, clamp_min_value: float) -> None:
    if fmt not in ("e4m3", "e2m1"): raise ValueError(f"Unsupported quant fmt {fmt}")
    _clamp_min[(fmt, use_e4m3_sf)] = float(clamp_min_value)

def get_amax_clamp_for_quant(fmt: str, use_e4m3_sf: bool) -> float:
    if fmt not in ("e4m3", "e2m1"): raise ValueError(f"Unsupported quant fmt {fmt}")
    return _clamp_min[(fmt, use_e4m3_sf)]

def reset_runtime_config() -> None:
    global _num_sms, _use_pdl, _deterministic, _token_alignment, _clamp_min
    _num_sms, _use_pdl, _deterministic, _token_alignment, _clamp_min = 0, False, False, 128, _DEFAULT_CLAMP.copy()

def _ceil_div(x: int, y: int) -> int: return (x + y - 1) // y
def _align(x: int, y: int) -> int: return _ceil_div(x, y) * y

def _unpack_e2m1_x2(x: torch.Tensor) -> torch.Tensor:
    lo, hi = (x & 0x0F).to(torch.int16), ((x >> 4) & 0x0F).to(torch.int16)
    def _dec(n: torch.Tensor) -> torch.Tensor:
        s, e, m = (n >> 3) & 1, (n >> 1) & 3, n & 1
        return torch.where(e == 0, m.float() * 0.5, (1.0 + m.float() * 0.5) * torch.pow(2.0, (e - 1).float())) * torch.where(s == 1, -1.0, 1.0)
    return torch.stack([_dec(lo), _dec(hi)], dim=-1).reshape(*x.shape[:-1], x.shape[-1] * 2)

def _unpack_sf(sf: torch.Tensor, sf_block: tuple[int, int]) -> torch.Tensor:
    if sf.dtype in (torch.float32, torch.float8_e4m3fn): return sf.float()
    r, c = sf.shape
    out = ue8m0_lut(sf.device)[sf.contiguous().view(torch.uint8).long()]  # same bit trick, shared LUT (T13g)
    return out.view(r, c, _PACK).permute(0, 2, 1).reshape(r * _PACK, c) if sf_block[1] == 1 else out

def _to_e2m1_bits(v: torch.Tensor) -> torch.Tensor:
    mag = torch.nan_to_num(v.abs(), nan=6.0, posinf=6.0).clamp(max=6.0)
    code = torch.where(mag < 2.0, (mag * 2.0).round(), torch.where(mag < 4.0, mag.round() + 2.0, (mag * 0.5).round() + 4.0)).to(torch.uint8)
    return code | (torch.signbit(v).to(torch.uint8) * 8)

def _cast_2d(x: Union[torch.Tensor, QuantTensor], fmt: str, block_size: tuple[int, int], *,
             sf: Optional[torch.Tensor] = None, x_block_size: Optional[tuple[int, int]] = None,
             use_tma_aligned_col_major_sf: bool = False, round_sf: bool = False,
             use_packed_ue8m0: bool = False, use_e4m3_sf: bool = False) -> Union[torch.Tensor, QuantTensor]:
    has_in_sf = isinstance(x, tuple)
    if (
        not has_in_sf
        and sf is None
        and fmt == "e4m3"
        and block_size == (1, 32)
        and round_sf
        and not use_e4m3_sf
        and x.device.type == "musa"
        and x.ndim == 2
        and x.shape[0] > 0
        and (x.shape[1] & 31) == 0
        and get_amax_clamp_for_quant("e4m3", False) == 1e-4
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        fast = mp31_gemm_musa.per_token_cast_fp8_ue8m0_musa(
            x,
            use_tma_aligned_col_major_sf=use_tma_aligned_col_major_sf,
            use_packed_ue8m0=use_packed_ue8m0,
            pad_zero=True,
        )
        if fast is not None:
            return fast
    if has_in_sf:
        in_q, in_sf = x; assert x_block_size is not None and in_q.dtype in (torch.float8_e4m3fn, torch.int8)
        in_sf_f = _unpack_sf(in_sf, x_block_size).repeat_interleave(x_block_size[0], 0).repeat_interleave(x_block_size[1], 1)
        in_q_f = _unpack_e2m1_x2(in_q) if in_q.dtype == torch.int8 else in_q.float()
        in_sf_f = in_sf_f[: in_q_f.shape[0], : in_q_f.shape[1]]; src = in_q_f * in_sf_f
    else: src = x.float()
    assert (not use_packed_ue8m0 or round_sf) and not (round_sf and use_e4m3_sf)
    (h, w), (bh, bw), is_fp4, dev = src.shape, block_size, fmt == "e2m1", src.device
    out_dtype, max_val = (torch.int8 if is_fp4 else torch.float8_e4m3fn), (6.0 if is_fp4 else 448.0)
    if h == 0:
        out_w = torch.empty((0, w // 2 if is_fp4 else w), dtype=out_dtype, device=dev)
        if sf is not None: return out_w
        sf_dt = torch.int32 if use_packed_ue8m0 else (torch.float8_e4m3fn if use_e4m3_sf else torch.float32)
        sf_w = _ceil_div(_ceil_div(w, bw), _PACK) if use_packed_ue8m0 else _ceil_div(w, bw)
        return out_w, (torch.empty((sf_w, 0), dtype=sf_dt, device=dev).T if use_tma_aligned_col_major_sf else torch.empty((0, sf_w), dtype=sf_dt, device=dev))
    pad_h, pad_w = (bh - h % bh) % bh, (bw - w % bw) % bw
    padded_src = F.pad(src, (0, pad_w, 0, pad_h))
    valid_mask = F.pad(torch.ones((h, w), dtype=torch.bool, device=dev), (0, pad_w, 0, pad_h))
    (ph, pw), hb, wb = padded_src.shape, padded_src.shape[0] // bh, padded_src.shape[1] // bw
    if sf is None:
        blk = padded_src.view(hb, bh, wb, bw).permute(0, 2, 1, 3).reshape(hb, wb, -1)
        msk = valid_mask.view(hb, bh, wb, bw).permute(0, 2, 1, 3).reshape(hb, wb, -1)
        amax = torch.where(msk, blk.abs(), -1.0).max(dim=-1, keepdim=True).values.clamp(min=get_amax_clamp_for_quant(fmt, use_e4m3_sf))
        deq_sf = amax / max_val
        ds_int = deq_sf.view(torch.int32)
        if round_sf:
            ds_int = (ds_int + 0x007FFFFF) & 0x7F800000
            deq_sf_r = ds_int.view(torch.float32)
            q_sf = torch.where(deq_sf_r == 0, 0.0, 1.0 / deq_sf_r)
        elif use_e4m3_sf:
            q_sf = torch.where(ds_int == 0, 0.0, 1.0 / deq_sf.to(torch.float8_e4m3fn).float())
        else:
            q_sf = torch.where(ds_int == 0, 0.0, max_val / amax)
    else:
        assert not use_packed_ue8m0 and not use_tma_aligned_col_major_sf and tuple(sf.shape) == (hb, wb)
        q_sf = sf.float().reciprocal().unsqueeze(-1)
    if has_in_sf:
        q_sf_ext = q_sf.repeat_interleave(bh, 0).repeat_interleave(bw, 1).squeeze(-1)[:h, :w]
        q_val = src * q_sf_ext if bw == 1 else in_q_f * (in_sf_f * q_sf_ext)
    else:
        q_val = (padded_src.view(hb, bh, wb, bw) * q_sf.view(hb, 1, wb, 1)).reshape(ph, pw)[:h, :w]
    if is_fp4:
        e2m1 = _to_e2m1_bits(q_val).view(h, w // 2, 2)
        out_w = (e2m1[..., 0] | (e2m1[..., 1] * 16)).view(torch.int8)
    else:
        out_w = q_val.clamp(-max_val, max_val).to(torch.float8_e4m3fn)
    if sf is not None: return out_w
    tma_align = (16 // (1 if use_e4m3_sf else 4)) if use_tma_aligned_col_major_sf else 1
    ds_pad = F.pad(ds_int.squeeze(-1), (0, _align(wb, _PACK if use_packed_ue8m0 else 1) - wb, 0, _align(hb, tma_align) - hb))
    if use_packed_ue8m0: dq_sf = (ds_pad >> 23).to(torch.uint8).contiguous().view(torch.int32)
    elif use_e4m3_sf: dq_sf = ds_pad.view(torch.float32).to(torch.float8_e4m3fn)
    else: dq_sf = ds_pad.view(torch.float32)
    if use_tma_aligned_col_major_sf:
        dq_sf = dq_sf.T.contiguous(); dq_sf = dq_sf.as_strided(dq_sf.shape, (dq_sf.shape[1], 1)).T[:hb, :]
    else: dq_sf = dq_sf[:hb, :].contiguous()
    return out_w, dq_sf

def per_token_cast(x: Union[torch.Tensor, QuantTensor], fmt: str, num_per_channels: int,
                   x_block_size: Optional[tuple[int, int]] = None, use_tma_aligned_col_major_sf: bool = False,
                   round_sf: bool = False, use_packed_ue8m0: bool = False, use_e4m3_sf: bool = False,
                   stochastic_cast: bool = False, out: Optional[QuantTensor] = None) -> QuantTensor:
    q, sf = _cast_2d(x, fmt, (1, num_per_channels), x_block_size=x_block_size, use_tma_aligned_col_major_sf=use_tma_aligned_col_major_sf, round_sf=round_sf, use_packed_ue8m0=use_packed_ue8m0, use_e4m3_sf=use_e4m3_sf)
    if out is not None:
        ox, osf = out
        assert ox.shape == q.shape and ox.dtype == q.dtype and osf.shape == sf.shape and osf.dtype == sf.dtype
        ox.copy_(q); osf.copy_(sf); return ox, osf
    return q, sf

def per_token_cast_with_sf_only(x: torch.Tensor, fmt: str, num_per_channels: int, **kw: Any) -> torch.Tensor:
    out_sf = kw.pop("out_sf", None); _, sf = per_token_cast(x, fmt, num_per_channels, **kw)
    if out_sf is not None: out_sf.copy_(sf); return out_sf
    return sf

def per_token_cast_with_precomputed_sf(x: torch.Tensor, fmt: str, num_per_channels: int, sf: torch.Tensor, **kw: Any) -> torch.Tensor:
    out = kw.pop("out", None); q = _cast_2d(x, fmt, (1, num_per_channels), sf=sf, **kw)
    if out is not None: out.copy_(q); return out
    return q

def swiglu_forward_and_per_token_cast(
    x: torch.Tensor, fmt: str, num_per_channels: Optional[int] = None,
    psum_num_tokens_per_expert: Optional[torch.Tensor] = None, topk_weights: Optional[torch.Tensor] = None,
    routed_scaling_factor: Optional[float] = None, use_tma_aligned_col_major_sf: bool = False,
    round_sf: bool = False, use_packed_ue8m0: bool = False, clamp_value: Optional[float] = None, clamped_count: Optional[torch.Tensor] = None,
) -> Union[QuantTensor, torch.Tensor]:
    assert x.dim() == 2 and x.is_contiguous() and x.shape[1] % 2 == 0
    assert (fmt, num_per_channels) in [("e4m3", 128), ("e4m3", 32), ("bf16", None), ("fp32", None)]
    if (
        clamped_count is None
        and x.device.type == "musa"
        and x.dtype == torch.bfloat16
        and (fmt == "bf16" or (fmt == "e4m3" and num_per_channels == 32 and round_sf and get_amax_clamp_for_quant("e4m3", False) == 1e-4))
        and os.environ.get("DEEPINFER_MUSA_FAST_SWIGLU", "1") != "0"
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        fast_sw = mp31_gemm_musa.swiglu_weighted_cast_fp8_musa(
            x,
            fmt,
            num_per_channels,
            topk_weights=topk_weights,
            routed_scaling_factor=routed_scaling_factor,
            clamp_value=clamp_value,
            psum=psum_num_tokens_per_expert,
            use_tma_aligned_col_major_sf=use_tma_aligned_col_major_sf,
            round_sf=round_sf,
            use_packed_ue8m0=use_packed_ue8m0,
        )
        if fast_sw is not None:
            return fast_sw
    n_tok, hidden = x.shape[0], x.shape[1] // 2
    xf = x.float(); xl, xr = xf[:, :hidden], xf[:, hidden:]
    if clamp_value is not None:
        if clamped_count is not None:
            if psum_num_tokens_per_expert is not None:
                mask = torch.zeros(n_tok, dtype=torch.bool, device=x.device); ps = psum_num_tokens_per_expert.cpu().tolist()
                for b, e in zip([0] + ps, ps):
                    ab = _align(b, _token_alignment)
                    if e > ab: mask[ab:e] = True
                clamped_count[0] += (xl > clamp_value)[mask].sum(); clamped_count[1] += (xr > clamp_value)[mask].sum()
                clamped_count[2] += (xr < -clamp_value)[mask].sum(); clamped_count[3] += mask.sum() * hidden
            else:
                clamped_count[0] += (xl > clamp_value).sum(); clamped_count[1] += (xr > clamp_value).sum()
                clamped_count[2] += (xr < -clamp_value).sum(); clamped_count[3] += n_tok * hidden
        xl, xr = xl.clamp(max=clamp_value), xr.clamp(min=-clamp_value, max=clamp_value)
    out = (xl / (1.0 + torch.exp(-xl))) * xr
    if topk_weights is not None:
        out = out * (topk_weights * routed_scaling_factor if routed_scaling_factor is not None else topk_weights).unsqueeze(1)
    if fmt in ("bf16", "fp32"): return out.to(torch.bfloat16 if fmt == "bf16" else torch.float32)
    return per_token_cast(out, fmt, int(num_per_channels), use_tma_aligned_col_major_sf=use_tma_aligned_col_major_sf, round_sf=round_sf, use_packed_ue8m0=use_packed_ue8m0)

def swiglu_forward(x: torch.Tensor, fmt: str, *args: Any, **kwargs: Any) -> torch.Tensor:
    assert fmt in ("fp32", "bf16")
    return swiglu_forward_and_per_token_cast(x, fmt, None, *args, **kwargs)

def moe_topk_gate_forward(
    logits: torch.Tensor, num_topk: int, use_shared_as_routed: bool, num_shared_experts: int,
    routed_scaling_factor: float, ep_rank: int = 0, scoring_func: str = "sqrtsoftplus",
    mask: Optional[torch.Tensor] = None, bias: Optional[torch.Tensor] = None,
    image_bias: Optional[torch.Tensor] = None, image_token_mask: Optional[torch.Tensor] = None,
    fix_routing_mask: Optional[torch.Tensor] = None, to_physical_map: Optional[torch.Tensor] = None,
    logical_count: Optional[torch.Tensor] = None, unmapped_topk_idx: Optional[torch.Tensor] = None,
    force_random: Optional[torch.Tensor] = None, out: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    scores: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert scoring_func == "sqrtsoftplus" and logits.dim() == 2 and logits.dtype == torch.float32
    t_full, n_routed = logits.shape
    n_shared = num_shared_experts if use_shared_as_routed else 0
    n_phys, dev = num_topk + n_shared, logits.device
    idx_out, w_out = out if out is not None else (torch.empty((t_full, n_phys), dtype=torch.int64, device=dev), torch.empty((t_full, n_phys), dtype=torch.float32, device=dev))
    if t_full == 0:
        return idx_out, w_out
    if (
        logits.device.type == "musa"
        and not use_shared_as_routed
        and fix_routing_mask is None
        and unmapped_topk_idx is None
        and scores is None
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        if mp31_gemm_musa.gate_topk_post_musa(
            logits, num_topk, scoring_func, routed_scaling_factor, ep_rank,
            bias, image_bias, image_token_mask, mask, force_random,
            to_physical_map, logical_count, idx_out, w_out,
        ):
            return idx_out, w_out

    active = mask.bool() if mask is not None else torch.ones(t_full, dtype=torch.bool, device=dev)
    scores_wo = F.softplus(logits).sqrt()
    if scores is not None:
        scores.copy_(torch.where(active.unsqueeze(-1), scores_wo, 0.0))
    b0 = bias if bias is not None else torch.zeros(n_routed, dtype=torch.float32, device=dev)
    rank_b = torch.where(image_token_mask.bool().unsqueeze(-1), image_bias.unsqueeze(0), b0.unsqueeze(0)) if image_token_mask is not None else b0.unsqueeze(0)
    scores_biased = scores_wo + rank_b
    loc_idx = torch.sort(scores_biased, dim=1, descending=True, stable=True).indices[:, :num_topk]
    loc_sc = scores_wo.gather(1, loc_idx)
    rand_m = force_random.bool() if force_random is not None else None
    if fix_routing_mask is not None and unmapped_topk_idx is not None:
        fix_m = fix_routing_mask.bool() & (~rand_m if rand_m is not None else True)
        pre = unmapped_topk_idx
        fix_sc = scores_wo.gather(1, pre.clamp(min=0))
        loc_idx = torch.where(fix_m.unsqueeze(-1), pre, loc_idx)
        loc_sc = torch.where(fix_m.unsqueeze(-1), fix_sc, loc_sc)
    if rand_m is not None:
        capturing = (dev.type == "musa" and hasattr(torch, "musa") and torch.musa.is_current_stream_capturing())
        if capturing or int(rand_m.to(torch.int32).reshape(-1).max(dim=0).values.item()) != 0:
            r_idx = torch.rand((t_full, n_routed), device=dev).argsort(dim=-1)[:, :num_topk]
            r_sc = torch.rand((t_full, num_topk), device=dev) + 1e-4
            loc_idx = torch.where(rand_m.unsqueeze(-1), r_idx, loc_idx)
            loc_sc = torch.where(rand_m.unsqueeze(-1), r_sc, loc_sc)
    if unmapped_topk_idx is not None:
        um = torch.where(rand_m.unsqueeze(-1), -1, loc_idx) if rand_m is not None else loc_idx
        unmapped_topk_idx.copy_(torch.where(active.unsqueeze(-1), um, -1))
    w_routed = loc_sc / (loc_sc.sum(dim=-1, keepdim=True) + 1e-20) * routed_scaling_factor
    if n_shared > 0:
        idx_all = torch.cat([loc_idx, torch.arange(n_routed, n_routed + n_shared, dtype=torch.int64, device=dev).expand(t_full, -1)], dim=1)
        w_all = torch.cat([w_routed, torch.ones((t_full, n_shared), dtype=torch.float32, device=dev)], dim=1)
    else:
        idx_all, w_all = loc_idx, w_routed
    if to_physical_map is not None and logical_count is not None:
        lg_safe = idx_all.clamp(min=0)
        tok_ids = torch.arange(t_full, dtype=torch.int64, device=dev).unsqueeze(1)
        cnt = logical_count[lg_safe].to(torch.int64).clamp(min=1)
        dup = (int(ep_rank) + tok_ids * 23333) % cnt
        mapped = to_physical_map[lg_safe, dup].to(idx_all.dtype)
        idx_all = torch.where(idx_all >= 0, mapped, idx_all)
    idx_out.copy_(torch.where(active.unsqueeze(-1), idx_all, -1))
    w_out.copy_(torch.where(active.unsqueeze(-1), w_all, 0.0))
    return idx_out, w_out

moe_topk_gate = moe_topk_gate_forward

def apply_rotary(query: torch.Tensor, cos_sin_cache: torch.Tensor, key: Optional[torch.Tensor] = None,
                 positions: Optional[torch.Tensor] = None, interleaved: bool = False, conjugate: bool = False, seqlen_offset: int = 0) -> None:
    assert query.ndim in (3, 4) and cos_sin_cache.ndim == 2
    seqlen, rot_dim = query.shape[-3], cos_sin_cache.shape[1]
    assert query.shape[-1] == rot_dim and query.stride(-1) == 1
    if positions is not None: pos = (positions + int(seqlen_offset)).long()
    else:
        pos = torch.arange(int(seqlen_offset), int(seqlen_offset) + seqlen, device=query.device, dtype=torch.long)
        if query.ndim == 4: pos = pos.unsqueeze(0).expand(query.shape[0], seqlen)
    cs = cos_sin_cache.float().index_select(0, pos.reshape(-1)).view(*pos.shape, 1, rot_dim)
    half = rot_dim // 2; cos, sin = cs[..., :half], (-cs[..., half:] if conjugate else cs[..., half:])
    for t in (query, key):
        if t is None or t.numel() == 0: continue
        xf = t.float()
        a, b = (xf[..., 0::2], xf[..., 1::2]) if interleaved else (xf[..., :half], xf[..., half:])
        c0, c1 = a * cos - b * sin, a * sin + b * cos
        t.copy_((torch.stack((c0, c1), dim=-1).flatten(-2) if interleaved else torch.cat((c0, c1), dim=-1)).to(t.dtype))


def batched_transpose_weight_sf(sf, block_size, transpose_sf1s, outs):
    """MUSA reference for `tile_kernels.quant.batched_transpose_weight_sf` (deep_gemm UE8M0 sf).

    `set_ue8m0_sf` (hugging_face/parameters.py:63) calls this right after the weight load; the real
    kernel is CUDA/ASC-only (`batched_transpose_weight_sf_kernel.py:39 assert device.type in
    ('cuda','npu')`). fp32 power-of-two scales are converted losslessly: value 2**e -> byte e+127,
    packed 4-per-int32 along the k direction (sf0) and along n (sf1), matching the CUDA pack factor.
    """
    pack, out_dtype = 4, torch.int32  # MUSA takes the CUDA packing (quant/common.py:70-75)
    assert block_size in (32, 128) and len(sf) == len(transpose_sf1s) == len(outs)
    pairs = []
    for weight_sf, transpose_sf1, out in zip(sf, transpose_sf1s, outs):
        groups = weight_sf.shape[:-2]
        ns, ks = int(weight_sf.shape[-2]), int(weight_sf.shape[-1])
        packed0, packed1 = _ceil_div(ks, pack), _ceil_div(ns, pack)
        # weight_sf holds fp32 power-of-two scale values (e.g. from _ue8m0_to_fp32), not exponents;
        # extract exact IEEE-754 biased exponent without MUSA torch.ldexp.
        wf_i32 = weight_sf.float().contiguous().view(torch.int32)
        is_normal = (wf_i32 & 0x7F800000) != 0
        ue_raw = torch.where(
            is_normal & (wf_i32 > 0),
            ((wf_i32 + 0x007FFFFF) >> 23).clamp(0, 255),
            0,
        ).to(torch.uint8)
        pad0 = (pack - ks % pack) % pack
        ue = F.pad(ue_raw, (0, pad0), value=0) if pad0 else ue_raw
        zero_pad = ue.view(*ue.shape[:-1], -1, pack)
        sf0 = (zero_pad.to(torch.int64) << (8 * torch.arange(pack, device=ue.device))).sum(-1).to(out_dtype)
        sf0 = sf0.reshape(*groups, ns, packed0).contiguous()  # (..., n, packed_k)
        pad1 = (pack - ns % pack) % pack
        u1 = F.pad(ue_raw.transpose(-2, -1), (0, pad1), value=0) if pad1 else ue_raw.transpose(-2, -1)
        sf1 = (u1.reshape(*u1.shape[:-1], -1, pack).to(torch.int64) << (8 * torch.arange(pack, device=ue.device))).sum(-1).to(out_dtype)
        sf1 = sf1.reshape(*groups, ks, packed1)
        sf1 = sf1.transpose(-2, -1).contiguous().transpose(-2, -1)  # (..., k, packed_n)
        if not transpose_sf1:
            sf1 = sf1.contiguous()
        pairs.append((sf0, sf1))
    return pairs

_SUB_EXPORTS = {
    "quant": ("per_token_cast", "per_token_cast_with_sf_only", "per_token_cast_with_precomputed_sf", "swiglu_forward_and_per_token_cast", "swiglu_forward", "batched_transpose_weight_sf"),
    "moe": ("moe_topk_gate", "moe_topk_gate_forward"),
    "transform": ("apply_rotary",),
    "config": ("is_ascend", "get_device", "get_device_num_sms", "set_num_sms", "get_num_sms", "get_num_ai_cores", "get_num_cube_cores", "get_num_vec_cores", "get_max_smem_per_sm", "set_token_alignment", "get_token_alignment", "set_pdl", "get_pdl", "use_deterministic_algorithms", "get_deterministic_algorithms", "set_amax_clamp_for_quant", "get_amax_clamp_for_quant", "reset_runtime_config"),
}

def register(registry: Any = None, *, force: bool = True) -> Any:
    if not force and importlib.util.find_spec("tile_kernels") is not None: return None
    shim_mod = sys.modules[__name__]
    try: tk_root = importlib.import_module("tile_kernels")
    except ImportError:
        tk_root = ModuleType("tile_kernels"); tk_root.__file__, tk_root.__path__ = __file__, []; sys.modules["tile_kernels"] = tk_root
    for sub_name, fn_names in _SUB_EXPORTS.items():
        full = f"tile_kernels.{sub_name}"; sub = ModuleType(full); real_sub = sys.modules.get(full)
        if real_sub is not None:
            sub.__dict__.update({k: v for k, v in real_sub.__dict__.items() if not k.startswith("__")})
            if hasattr(real_sub, "__path__"): sub.__path__ = real_sub.__path__
        sub.__file__ = __file__
        for fn in fn_names: setattr(sub, fn, getattr(shim_mod, fn))
        sys.modules[full] = sub; setattr(tk_root, sub_name, sub); setattr(shim_mod, sub_name, sub)
    for fn in _SUB_EXPORTS["config"]:
        if fn not in ("is_ascend", "get_device", "reset_runtime_config"): setattr(tk_root, fn, getattr(shim_mod, fn))
    if isinstance(registry, dict): registry["tile_kernels"] = tk_root
    return tk_root
