# SPDX-License-Identifier: Apache-2.0
"""MUSA reference shim for ``flash_mla`` (CONTRACT_SPEC §1, 4 symbols + 4 fused methods).

Call-site contract summary (shapes/dtypes verified against upstream callers):
  - ``flash_mla_sparse_fwd(query, kv, indices, sm_scale=None, d_v=None, attn_sink=None, topk_length=None)``
    Call: ``attention_backend.py:64-74``, ``attn.py:617-626``.
    ``query`` [total_q, H_q, D] bf16, ``kv`` [total_k, H_kv, D] bf16, ``indices`` [total_q, 1, topk]|[total_q, topk] int32 (-1 invalid),
    ``attn_sink`` [H_q] fp32|None (``mla_attn.py:295``), ``topk_length`` [total_q] int32|None.
    Returns ``(output [total_q, H_q, d_v], max_logits [total_q, H_q] fp32, lse [total_q, H_q] fp32)``.
  - ``flash_mla_with_kvcache(q, k_cache, block_table=None, cache_seqlens=None, head_dim_v=None, ..., indices=None, ...)``
    Call: ``attention_backend.py:124-146``, ``attn.py:660-670,994-1007``.
    ``q`` [B, s_q, H_q, D], ``k_cache`` [num_blocks, block_size, H_kv, bytes_per_tok] uint8 (V41_FORMAT=528 B: D fp8_e4m3fn + D//32 uint8 ue8m0;
    V41_FP4_FORMAT=288 B: D//2 fp4_e2m1 + D//16 fp8_e4m3fn, ``cache_common.py:109-128,314-318``) or bf16/fp16/fp32. Supports paged (``block_table``+``cache_seqlens``) & sparse slot ``indices`` (+``extra_k_cache``).
    Returns ``(output [B, s_q, H_q, d_v], lse [B, H_q, s_q] fp32)``. ``is_causal``/``page_block_size`` absent at callers (unverified).
  - ``fused_norm_rope_attn_rope_cast.{prefill,decode,permute_q_b_proj,permute_wv_proj}``
    Call: ``attention_backend.py:51-60,108-121``, ``attn.py:114,143,177-189``.
    ``prefill`` -> ``(out_fp8, out_sf, max_logits, lse)``; ``decode`` -> ``(out_fp8, out_sf, lse)``;
    ``permute_*`` -> paired identity clone (internal hardware channel permutation unverified without NV source).
  - ``flash_mla_interface.FlashMLASchedMeta``: zero-arg metadata for ``defaultdict`` (``input_metadata.py:389``, ``dflash.py:83``).
"""
from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
import torch

from deepinfer.musa_ops.shims.deep_gemm_shim import ue8m0_lut

_KV_CHUNK = 128
_MAX_TILE_WORKSET_BYTES = 128 * 1024 * 1024


class FlashMLASchedMeta:
    """Minimal scheduling metadata placeholder required by InputMetadataV4/DFlash."""

    def __init__(self, tile_scheduler_metadata: Any = None, num_splits: Any = None) -> None:
        self.tile_scheduler_metadata, self.num_splits = tile_scheduler_metadata, num_splits
        self.cache: dict[str, Any] = {}

    def clear(self) -> None:
        self.cache.clear()


flash_mla_interface = ModuleType("flash_mla.flash_mla_interface")
flash_mla_interface.FlashMLASchedMeta = FlashMLASchedMeta


_E2M1_VALS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_FP4_PAIR_LUT: dict[str, torch.Tensor] = {}
_E4M3_LUT: dict[str, torch.Tensor] = {}


def _fp4_pair_lut(device: torch.device) -> torch.Tensor:
    key = str(device)
    tbl = _FP4_PAIR_LUT.get(key)
    if tbl is None:
        pairs = [[_E2M1_VALS[b & 0xF], _E2M1_VALS[(b >> 4) & 0xF]] for b in range(256)]
        tbl = torch.tensor(pairs, dtype=torch.float32).to(device)
        _FP4_PAIR_LUT[key] = tbl
    return tbl


def _e4m3_lut(device: torch.device) -> torch.Tensor:
    key = str(device)
    tbl = _E4M3_LUT.get(key)
    if tbl is None:
        vals: list[float] = []
        for c in range(256):
            sign = -1.0 if (c & 0x80) else 1.0
            e, m = (c >> 3) & 0xF, c & 7
            if (c & 0x7F) == 0x7F:
                vals.append(float("nan"))
            elif e == 0:
                vals.append(sign * (m / 8.0) * (2.0**-6))
            else:
                vals.append(sign * (1.0 + m / 8.0) * (2.0 ** (e - 7)))
        tbl = torch.tensor(vals, dtype=torch.float32).to(device)
        _E4M3_LUT[key] = tbl
    return tbl


def _dequant_v41_kv(raw: torch.Tensor, head_dim: int, out_dtype: torch.dtype) -> torch.Tensor:
    bpt = int(raw.shape[-1])
    fp8_bpt = head_dim + head_dim // 32
    fp4_bpt = head_dim // 2 + head_dim // 16
    if head_dim % 32 == 0 and bpt == fp8_bpt:
        q_bytes = raw[..., :head_dim].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
        u8 = raw[..., head_dim:].contiguous()
        sf = torch.where(u8 == 0, torch.zeros_like(u8, dtype=torch.float32), ue8m0_lut(u8.device)[u8.long()])
        vals = (q_bytes.view(*raw.shape[:-1], head_dim // 32, 32) * sf.unsqueeze(-1)).reshape(*raw.shape[:-1], head_dim)
        return vals.to(out_dtype) if out_dtype != torch.float32 else vals
    if head_dim % 16 == 0 and bpt == fp4_bpt:
        half_dim = head_dim // 2
        num_groups = head_dim // 16
        prefix = raw.shape[:-1]
        q_u8 = raw[..., :half_dim].contiguous().long()
        sf_u8 = raw[..., half_dim:].contiguous().long()
        q_vals = _fp4_pair_lut(raw.device)[q_u8].reshape(*prefix, num_groups, 16)
        sf_vals = _e4m3_lut(raw.device)[sf_u8].unsqueeze(-1)
        vals = (q_vals * sf_vals).reshape(*prefix, head_dim)
        return vals.to(out_dtype) if out_dtype != torch.float32 else vals
    raise NotImplementedError(
        f"Unsupported uint8 KV cache layout: bytes_per_token={bpt}, shape={tuple(raw.shape)}, dtype={raw.dtype}, "
        f"head_dim={head_dim}; expected V41_FORMAT={fp8_bpt} (FP8 E4M3 + UE8M0/32) or "
        f"V41_FP4_FORMAT={fp4_bpt} (FP4 E2M1 + E4M3/16)"
    )


def _gather_slots(cache: torch.Tensor, slots: torch.Tensor, head_dim: int, out_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    bs = cache.shape[1]
    total_slots = int(cache.shape[0]) * int(bs)
    valid = (slots >= 0) & (slots < total_slots)
    safe = slots.clamp(0, max(total_slots - 1, 0)).to(torch.int64)
    raw = cache[torch.div(safe, bs, rounding_mode="floor"), safe % bs]
    vals = _dequant_v41_kv(raw, head_dim, out_dtype) if raw.dtype == torch.uint8 else raw.to(out_dtype)
    vals = torch.where(valid.unsqueeze(-1).unsqueeze(-1), vals, torch.zeros_like(vals))
    return vals, valid


def _finalize_attn(
    m: torch.Tensor, l: torch.Tensor, acc: torch.Tensor, m_max: torch.Tensor, attn_sink: torch.Tensor | None, H_q: int, out_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if attn_sink is not None:
        sink = attn_sink.to(device=m.device, dtype=torch.float32).view(1, H_q).expand_as(m)
        m_fin = torch.maximum(m, sink)
        alpha = torch.where(torch.isinf(m), torch.zeros_like(m), torch.exp(m - m_fin))
        denom = l * alpha + torch.exp(sink - m_fin)
        return (acc * alpha.unsqueeze(-1) / denom.unsqueeze(-1)).to(out_dtype), torch.maximum(m_max, sink), m_fin + torch.log(denom)
    empty = (l <= 0) | torch.isinf(m)
    denom = torch.where(empty, torch.ones_like(l), l)
    out = torch.where(empty.unsqueeze(-1), torch.zeros_like(acc), acc / denom.unsqueeze(-1))
    lse = torch.where(empty, torch.full_like(m, float("-inf")), m + torch.log(denom))
    return out.to(out_dtype), m_max, lse


def _pick_q_tile(total_q: int, H_q: int, H_kv: int, D: int, d_v: int, kv_chunk: int) -> int:
    if total_q <= 1:
        return max(1, total_q)
    per_row = (
        H_q * (d_v + D + d_v + 3 * kv_chunk) * 4
        + H_kv * kv_chunk * (D + d_v) * 4
        + H_kv * kv_chunk * D * 2
    )
    return max(1, min(total_q, 128, _MAX_TILE_WORKSET_BYTES // max(1, per_row)))


def _run_chunked_attn(q: torch.Tensor, k_chunks: Any, d_v: int, sm_scale: float, attn_sink: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked online-softmax attention over [N, H_q, D] queries (supports MQA & GQA without KV repeat)."""
    N, H_q, D = q.shape
    dev = q.device
    m = torch.full((N, H_q), float("-inf"), dtype=torch.float32, device=dev)
    m_max = torch.full((N, H_q), float("-inf"), dtype=torch.float32, device=dev)
    l = torch.zeros((N, H_q), dtype=torch.float32, device=dev)
    acc = torch.zeros((N, H_q, d_v), dtype=torch.float32, device=dev)

    for k_blk, v_blk, valid_blk in k_chunks():
        H_kv, K = k_blk.shape[2], k_blk.shape[1]
        if H_q % H_kv != 0:
            raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
        G = H_q // H_kv
        q_g = q.view(N * H_kv, G, D).float()
        k_g = k_blk.transpose(1, 2).reshape(N * H_kv, K, D).float()
        mask = valid_blk.unsqueeze(1) if valid_blk.ndim == 2 else valid_blk
        kv_keep = (
            valid_blk.unsqueeze(1).expand(N, H_kv, K).reshape(N * H_kv, K, 1)
            if valid_blk.ndim == 2
            else valid_blk.view(N, H_kv, G, K).any(dim=2).reshape(N * H_kv, K, 1)
        )
        k_g = torch.where(kv_keep, k_g, torch.zeros_like(k_g))
        if v_blk.data_ptr() == k_blk.data_ptr() and d_v == D and v_blk.shape == k_blk.shape:
            v_g = k_g
        else:
            v_g = torch.where(kv_keep, v_blk.transpose(1, 2).reshape(N * H_kv, K, d_v).float(), 0.0)
        logits = torch.bmm(q_g, k_g.transpose(-1, -2)).view(N, H_q, K) * sm_scale
        has_val = mask.any(dim=-1)
        logits = logits.masked_fill(~mask, float("-inf"))
        blk_max = torch.where(has_val, logits.max(dim=-1).values, float("-inf"))  # MUSA max(all -inf) returns -FLT_MAX
        m_max = torch.maximum(m_max, blk_max)
        m_new = torch.maximum(m, blk_max)
        safe_m = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
        alpha = torch.where(torch.isinf(m), torch.zeros_like(m), torch.exp(m - safe_m))
        p = torch.where(torch.isinf(logits), torch.zeros_like(logits), torch.exp(logits - safe_m.unsqueeze(-1)))
        l = l * alpha + p.sum(dim=-1)
        pv = torch.bmm(p.view(N * H_kv, G, K), v_g).view(N, H_q, d_v)
        acc = acc * alpha.unsqueeze(-1) + pv
        m = m_new

    return _finalize_attn(m, l, acc, m_max, attn_sink, H_q, q.dtype)


def flash_mla_sparse_fwd(
    query: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor, sm_scale: float | None = None,
    d_v: int | None = None, attn_sink: torch.Tensor | None = None, topk_length: torch.Tensor | None = None, **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse prefill MLA attention over gathered BF16/FP16/FP32 KV."""
    total_q, H_q, head_dim = query.shape
    dv = head_dim if d_v is None else int(d_v)
    scale = (head_dim**-0.5) if sm_scale is None else float(sm_scale)
    idx = indices.squeeze(1) if indices.ndim == 3 else indices
    topk = idx.shape[-1]
    if (
        os.environ.get("DEEPINFER_MUSA_BMM_SPARSE_MLA", "1") != "0"
        and query.device.type == "musa"
        and query.dtype == torch.bfloat16
        and int(kv.shape[1]) == 1
        and total_q >= 128
        and H_q >= 16
        and topk >= 64
        and (head_dim & 7) == 0
        and dv <= head_dim
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        if mp31_gemm_musa.is_available():
            if kv.dtype == torch.uint8:
                kv_2d = _dequant_v41_kv(kv, head_dim, torch.bfloat16).squeeze(1).contiguous()
            else:
                kv_s = kv.squeeze(1)
                kv_2d = (kv_s if kv_s.dtype == torch.bfloat16 else kv_s.to(torch.bfloat16)).contiguous()
            q_c = query.contiguous()
            idx_i32 = idx.to(torch.int32).contiguous()
            lens_i32 = None if topk_length is None else topk_length.to(torch.int32).contiguous()
            sink_f32 = None if attn_sink is None else attn_sink.to(device=query.device, dtype=torch.float32).contiguous()
            out = torch.empty((total_q, H_q, dv), dtype=torch.bfloat16, device=query.device)
            max_logits = torch.empty((total_q, H_q), dtype=torch.float32, device=query.device)
            lse = torch.empty((total_q, H_q), dtype=torch.float32, device=query.device)
            q_chunk = max(16, min(total_q, 512, (340 * 1024 * 1024) // max(1, topk * head_dim * 2)))
            kv_g = torch.empty((q_chunk, topk, head_dim), dtype=torch.bfloat16, device=query.device)
            scores_bf16 = torch.empty((q_chunk, H_q, topk), dtype=torch.bfloat16, device=query.device)
            bmm_ok = True
            total_k = int(kv_2d.shape[0])
            for s in range(0, total_q, q_chunk):
                e = min(s + q_chunk, total_q)
                ct = e - s
                kv_c = kv_g[:ct]
                sc_c = scores_bf16[:ct]
                lc = None if lens_i32 is None else lens_i32[s:e]
                if not mp31_gemm_musa.gather_bf16_rows_2d_musa(kv_2d, idx_i32[s:e], kv_c, lc):
                    bmm_ok = False
                    break
                torch.bmm(q_c[s:e], kv_c.transpose(1, 2), out=sc_c)
                if not mp31_gemm_musa.sparse_mla_softmax_bf16_musa(
                    sc_c, idx_i32[s:e], total_k, scale, max_logits[s:e], lse[s:e], lc, sink_f32
                ):
                    bmm_ok = False
                    break
                v_c = kv_c if dv == head_dim else kv_c[:, :, :dv].contiguous()
                torch.bmm(sc_c, v_c, out=out[s:e])
            if bmm_ok:
                return out, max_logits, lse
    if (
        os.environ.get("DEEPINFER_MUSA_DISABLE_FAST_SPARSE_MLA") != "1"
        and query.device.type == "musa"
        and int(kv.shape[1]) == 1
        and head_dim <= 512
        and topk > 0
        and total_q > 0
    ):
        from deepinfer.musa_ops.kernels.sparse_mla_musa import flash_mla_sparse_fwd_triton

        if kv.dtype == torch.uint8:
            kv_2d = _dequant_v41_kv(kv, head_dim, torch.bfloat16).squeeze(1)
        else:
            kv_s = kv.squeeze(1)
            kv_2d = kv_s.to(torch.bfloat16) if kv_s.dtype != torch.bfloat16 else kv_s
        return flash_mla_sparse_fwd_triton(
            query,
            kv_2d,
            idx,
            scale,
            dv,
            attn_sink=attn_sink,
            topk_length=topk_length,
            finalize_fn=_finalize_attn,
        )
    ar_k = torch.arange(topk, device=idx.device, dtype=torch.int32).unsqueeze(0)
    out = torch.empty((total_q, H_q, dv), dtype=query.dtype, device=query.device)
    max_logits = torch.empty((total_q, H_q), dtype=torch.float32, device=query.device)
    lse = torch.empty((total_q, H_q), dtype=torch.float32, device=query.device)
    if total_q == 0:
        return out, max_logits, lse
    kv_chunk = min(_KV_CHUNK, max(1, topk))
    q_tile = _pick_q_tile(total_q, H_q, int(kv.shape[1]), head_dim, dv, kv_chunk)
    tlen_col = topk_length.view(total_q, 1) if topk_length is not None else None

    for qs in range(0, total_q, q_tile):
        qe = min(qs + q_tile, total_q)

        def _tile_chunks():
            for s in range(0, max(1, topk), _KV_CHUNK):
                e = min(s + _KV_CHUNK, topk)
                sub = idx[qs:qe, s:e]
                valid = (sub >= 0) & (sub < int(kv.shape[0]))
                if tlen_col is not None:
                    valid = valid & (ar_k[:, s:e] < tlen_col[qs:qe])
                kv_blk = kv[sub.clamp(0, max(int(kv.shape[0]) - 1, 0)).to(torch.int64)]
                if kv_blk.dtype == torch.uint8:
                    kv_blk = _dequant_v41_kv(kv_blk, head_dim, torch.float32)
                yield kv_blk, kv_blk[..., :dv], valid

        t_out, t_max, t_lse = _run_chunked_attn(query[qs:qe], _tile_chunks, dv, scale, attn_sink)
        out[qs:qe].copy_(t_out)
        max_logits[qs:qe].copy_(t_max)
        lse[qs:qe].copy_(t_lse)

    return out, max_logits, lse


def flash_mla_with_kvcache(
    q: torch.Tensor, k_cache: torch.Tensor, block_table: torch.Tensor | None = None, cache_seqlens: torch.Tensor | None = None,
    head_dim_v: int | None = None, tile_scheduler_metadata: FlashMLASchedMeta | None = None, num_splits: int | None = None,
    softmax_scale: float | None = None, causal: bool = False, is_fp8_kvcache: bool = False, indices: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None, extra_k_cache: torch.Tensor | None = None, extra_indices_in_kvcache: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None, extra_topk_length: torch.Tensor | None = None, enable_batch_invariant: bool = False, **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Paged/sparse MLA decode attention over V4.1 FP8/FP4 uint8 or BF16/FP32 KV cache."""
    if q.ndim != 4:
        raise ValueError(f"q must be 4D [B, s_q, H_q, D], got {tuple(q.shape)}")
    B, s_q, H_q, D = q.shape
    N = B * s_q
    dv = D if head_dim_v is None else int(head_dim_v)
    scale = (D**-0.5) if softmax_scale is None else float(softmax_scale)
    q_flat = q.reshape(N, H_q, D)
    has_quant_cache = (k_cache.dtype == torch.uint8) or (extra_k_cache is not None and extra_k_cache.dtype == torch.uint8)
    kv_dt = torch.float32 if has_quant_cache else q.dtype
    H_kv = int(k_cache.shape[2])
    out = torch.empty((N, H_q, dv), dtype=q.dtype, device=q.device)
    lse = torch.empty((N, H_q), dtype=torch.float32, device=q.device)

    if indices is not None:
        if N == 0:
            return out.view(B, s_q, H_q, dv), lse.view(B, s_q, H_q).transpose(1, 2).contiguous()
        if (
            os.environ.get("DEEPINFER_MUSA_FAST_MLA_DECODE", "1") != "0"
            and q_flat.device.type == "musa"
            and q_flat.dtype == torch.bfloat16
            and H_kv == 1
            and D == 512
            and dv == 512
        ):
            from deepinfer.musa_ops.kernels import mp31_gemm_musa

            ex_idx = None if (extra_k_cache is None or extra_indices_in_kvcache is None) else extra_indices_in_kvcache.reshape(N, -1)
            if mp31_gemm_musa.flash_mla_sparse_decode_musa(
                q_flat,
                k_cache,
                indices.reshape(N, -1),
                topk_length,
                extra_k_cache,
                ex_idx,
                extra_topk_length,
                scale,
                attn_sink,
                out,
                lse,
            ):
                return out.view(B, s_q, H_q, dv), lse.view(B, s_q, H_q).transpose(1, 2).contiguous()
        srcs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = [(k_cache, indices.reshape(N, -1), topk_length)]
        if extra_k_cache is not None and extra_indices_in_kvcache is not None:
            srcs.append((extra_k_cache, extra_indices_in_kvcache.reshape(N, -1), extra_topk_length))
        max_tk = max((int(s[1].shape[-1]) for s in srcs), default=1)
        q_tile = _pick_q_tile(N, H_q, H_kv, D, dv, min(_KV_CHUNK, max(1, max_tk)))

        for qs in range(0, N, q_tile):
            qe = min(qs + q_tile, N)

            def _sparse_tile_chunks():
                for cache_src, idx_t, tlen in srcs:
                    tk = idx_t.shape[-1]
                    ar = torch.arange(tk, device=idx_t.device, dtype=torch.int32).unsqueeze(0)
                    tlen_sub = tlen.reshape(N, 1)[qs:qe] if tlen is not None else None
                    for s in range(0, max(1, tk), _KV_CHUNK):
                        e = min(s + _KV_CHUNK, tk)
                        vals, val = _gather_slots(cache_src, idx_t[qs:qe, s:e], D, kv_dt)
                        if tlen_sub is not None:
                            val = val & (ar[:, s:e] < tlen_sub)
                        yield vals, vals[..., :dv], val

            t_out, _, t_lse = _run_chunked_attn(q_flat[qs:qe], _sparse_tile_chunks, dv, scale, attn_sink)
            out[qs:qe].copy_(t_out)
            lse[qs:qe].copy_(t_lse)
        return out.view(B, s_q, H_q, dv), lse.view(B, s_q, H_q).transpose(1, 2).contiguous()

    if block_table is None or cache_seqlens is None:
        raise NotImplementedError("flash_mla_with_kvcache requires indices or both block_table and cache_seqlens")
    if N == 0:
        return out.view(B, s_q, H_q, dv), lse.view(B, s_q, H_q).transpose(1, 2).contiguous()

    block_size = k_cache.shape[1]
    q_pos = torch.arange(s_q, device=q.device, dtype=torch.int32).view(1, s_q, 1)
    q_tile = _pick_q_tile(N, H_q, H_kv, D, dv, _KV_CHUNK)
    b_tile = max(1, q_tile // max(1, s_q))

    for b0 in range(0, B, b_tile):
        b1 = min(b0 + b_tile, B)
        bn = b1 - b0
        sl_sub = cache_seqlens[b0:b1]
        bt_sub = block_table[b0:b1]
        capturing = (q.device.type == "musa" and hasattr(torch, "musa") and torch.musa.is_current_stream_capturing())
        if capturing:
            max_seq = int(bt_sub.shape[1]) * int(block_size)
        else:
            max_seq = int(sl_sub.reshape(-1).max(dim=0).values.item()) if sl_sub.numel() > 0 else 0
        q_lim = (sl_sub.to(torch.int32).view(bn, 1, 1) - (s_q - 1 - q_pos)) if (causal and s_q > 1) else sl_sub.to(torch.int32).view(bn, 1, 1)

        def _paged_tile_chunks():
            if max_seq == 0:
                yield q_flat.new_zeros((bn * s_q, 1, H_kv, D), dtype=kv_dt), q_flat.new_zeros((bn * s_q, 1, H_kv, dv), dtype=kv_dt), torch.zeros((bn * s_q, 1), dtype=torch.bool, device=q.device)
                return
            for s in range(0, max_seq, _KV_CHUNK):
                e = min(s + _KV_CHUNK, max_seq)
                t_pos = torch.arange(s, e, device=q.device, dtype=torch.int32)
                blk_ids = bt_sub[:, torch.div(t_pos, block_size, rounding_mode="floor").clamp_max(bt_sub.shape[1] - 1).long()]
                raw = k_cache[blk_ids.clamp_min(0).long(), (t_pos % block_size).long().unsqueeze(0)]
                vals = _dequant_v41_kv(raw, D, kv_dt) if raw.dtype == torch.uint8 else raw.to(kv_dt)
                vals = vals.unsqueeze(1).expand(bn, s_q, -1, -1, -1).reshape(bn * s_q, e - s, H_kv, D)
                valid = (blk_ids.unsqueeze(1) >= 0) & (t_pos.view(1, 1, -1) < q_lim)
                valid = valid.unsqueeze(2).expand(bn, s_q, H_q, e - s).reshape(bn * s_q, H_q, e - s) if (causal and s_q > 1) else valid.reshape(bn * s_q, e - s)
                yield vals, vals[..., :dv], valid

        t_out, _, t_lse = _run_chunked_attn(q_flat[b0 * s_q : b1 * s_q], _paged_tile_chunks, dv, scale, attn_sink)
        out[b0 * s_q : b1 * s_q].copy_(t_out)
        lse[b0 * s_q : b1 * s_q].copy_(t_lse)

    return out.view(B, s_q, H_q, dv), lse.view(B, s_q, H_q).transpose(1, 2).contiguous()


def _apply_rmsnorm(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _apply_rope(x: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor, rope_dim: int, is_neox: bool, conjugate: bool) -> torch.Tensor:
    cs = cos_sin_cache[positions.long()].float()
    half = rope_dim // 2
    cos, sin = cs[:, :half].unsqueeze(1), cs[:, half : 2 * half].unsqueeze(1) * (-1.0 if conjugate else 1.0)
    xr = x[..., -rope_dim:].float()
    x0, x1 = (xr[..., :half], xr[..., half:]) if is_neox else (xr[..., 0::2], xr[..., 1::2])
    y0, y1 = x0 * cos - x1 * sin, x0 * sin + x1 * cos
    rot = torch.cat((y0, y1), dim=-1) if is_neox else torch.stack((y0, y1), dim=-1).flatten(-2)
    return torch.cat((x[..., :-rope_dim], rot.to(x.dtype)), dim=-1) if rope_dim < x.shape[-1] else rot.to(x.dtype)


def _quantize_fp8(x: torch.Tensor, n_wv_group: int, group_sz: int, round_sf: bool, use_packed_ue8m0: bool) -> tuple[torch.Tensor, torch.Tensor]:
    T, H, dv = x.shape
    wv_dim = (H // n_wv_group) * dv
    if (
        x.device.type == "musa"
        and x.dtype in (torch.bfloat16, torch.float32)
        and group_sz == 32
        and round_sf
        and use_packed_ue8m0
        and T > 0
        and (wv_dim & 31) == 0
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        fast = mp31_gemm_musa.per_token_cast_fp8_ue8m0_musa(
            x.reshape(T * n_wv_group, wv_dim),
            use_tma_aligned_col_major_sf=False,
            use_packed_ue8m0=True,
            pad_zero=False,
        )
        if fast is not None:
            fq, fsf = fast
            return fq.view(T, n_wv_group, wv_dim), fsf.view(T, n_wv_group, -1)
    xg = x.reshape(T, n_wv_group, wv_dim // group_sz, group_sz).float()
    sf = xg.abs().amax(dim=-1).clamp_min(1e-12) / 448.0
    if round_sf or use_packed_ue8m0:
        exp = torch.ceil(torch.log2(sf.clamp_min(2.0**-126))).to(torch.int32).clamp(-126, 127)
        sf_out = (exp + 127).to(torch.uint8)
        sf_q = ue8m0_lut(sf.device)[sf_out.long()]
        if use_packed_ue8m0:
            rem = sf_out.shape[-1] % 4
            if rem:
                sf_out = torch.cat([sf_out, torch.full((*sf_out.shape[:-1], 4 - rem), 127, dtype=torch.uint8, device=sf_out.device)], dim=-1)
            sf_out = sf_out.contiguous().view(torch.int32)
    else:
        sf_q, sf_out = sf, sf
    return (xg / sf_q.unsqueeze(-1)).clamp(-448.0, 448.0).reshape(T, n_wv_group, wv_dim).to(torch.float8_e4m3fn), sf_out


def _q_norm_rope_fast(
    q: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor, rope_dim: int,
    do_norm: bool, eps: float, is_neox: bool, conjugate: bool,
) -> torch.Tensor:
    if (
        q.device.type == "musa"
        and q.dtype == torch.bfloat16
        and os.environ.get("DEEPINFER_MUSA_FAST_MLA_NRARC", "1") != "0"
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        out = torch.empty_like(q)
        if mp31_gemm_musa.q_norm_rope_bf16_musa(
            q, positions, cos_sin_cache, out, rope_dim, do_norm, eps, is_neox, conjugate,
        ):
            return out
    return _apply_rope(_apply_rmsnorm(q, eps) if do_norm else q, positions, cos_sin_cache, rope_dim, is_neox, conjugate)


def _out_rope_cast_fast(
    out: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor,
    n_wv_group: int, rope_dim: int, is_neox: bool, group_sz: int, round_sf: bool, use_packed_ue8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        out.device.type == "musa"
        and out.dtype == torch.bfloat16
        and group_sz == 32
        and round_sf
        and use_packed_ue8m0
        and os.environ.get("DEEPINFER_MUSA_FAST_MLA_NRARC", "1") != "0"
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        fast = mp31_gemm_musa.out_rope_cast_fp8_ue8m0_musa(
            out, positions, cos_sin_cache, n_wv_group, rope_dim, is_neox,
        )
        if fast is not None:
            return fast
    rot = _q_norm_rope_fast(out, positions, cos_sin_cache, rope_dim, False, 1e-6, is_neox, True)
    return _quantize_fp8(rot, n_wv_group, group_sz, round_sf, use_packed_ue8m0)


def _fused_prefill(
    q: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor, sm_scale: float | None = None,
    attn_sink: torch.Tensor | None = None, topk_length: torch.Tensor | None = None, *,
    enable_q_norm: bool = False, rms_norm_eps: float = 1e-6, token_positions: torch.Tensor,
    is_rope_neox_style: bool = True, rope_dim: int = 64, cos_sin_cache: torch.Tensor,
    n_wv_group: int = 1, num_per_channels: int = 32, round_sf: bool = True, use_packed_ue8m0: bool = True, **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    qr = _q_norm_rope_fast(q, token_positions, cos_sin_cache, rope_dim, enable_q_norm, rms_norm_eps, is_rope_neox_style, False)
    out, max_logits, lse = flash_mla_sparse_fwd(qr, kv, indices, sm_scale=sm_scale, attn_sink=attn_sink, topk_length=topk_length)
    fp8, sf = _out_rope_cast_fast(out, token_positions, cos_sin_cache, n_wv_group, rope_dim, is_rope_neox_style, num_per_channels, round_sf, use_packed_ue8m0)
    return fp8, sf, max_logits, lse


def _fused_decode(
    q: torch.Tensor, k_cache: torch.Tensor, indices_in_kvcache: torch.Tensor, sm_scale: float | None = None,
    d_v: int | None = None, attn_sink: torch.Tensor | None = None, topk_length: torch.Tensor | None = None,
    extra_k_cache: torch.Tensor | None = None, extra_indices_in_kvcache: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None, *, enable_q_norm: bool = False, rms_norm_eps: float = 1e-6,
    token_positions: torch.Tensor, is_rope_neox_style: bool = True, rope_dim: int = 64, cos_sin_cache: torch.Tensor,
    n_wv_group: int = 1, num_per_channels: int = 32, round_sf: bool = True, use_packed_ue8m0: bool = True, **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    qr = _q_norm_rope_fast(q, token_positions, cos_sin_cache, rope_dim, enable_q_norm, rms_norm_eps, is_rope_neox_style, False)
    idx = indices_in_kvcache.unsqueeze(1) if indices_in_kvcache.ndim == 2 else indices_in_kvcache
    ex_idx = extra_indices_in_kvcache.unsqueeze(1) if (extra_indices_in_kvcache is not None and extra_indices_in_kvcache.ndim == 2) else extra_indices_in_kvcache
    out, lse = flash_mla_with_kvcache(
        qr.unsqueeze(1), k_cache, head_dim_v=d_v, softmax_scale=sm_scale,
        indices=idx, attn_sink=attn_sink, extra_k_cache=extra_k_cache, extra_indices_in_kvcache=ex_idx,
        topk_length=topk_length, extra_topk_length=extra_topk_length,
    )
    fp8, sf = _out_rope_cast_fast(out.squeeze(1), token_positions, cos_sin_cache, n_wv_group, rope_dim, is_rope_neox_style, num_per_channels, round_sf, use_packed_ue8m0)
    return fp8, sf, lse.squeeze(-1)


def _permute_q_b_proj(pair: tuple[torch.Tensor, torch.Tensor | None], num_heads: int, qk_head_dim: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    w, sf = pair
    assert w.shape[0] == num_heads * qk_head_dim, f"{w.shape=} vs {num_heads * qk_head_dim=}"
    return w.clone(), (sf.clone() if sf is not None else None)


def _permute_wv_proj(pair: tuple[torch.Tensor, torch.Tensor | None], wv_group_size: int, d_o: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    w, sf = pair
    assert w.ndim >= 2 and w.shape[-1] == wv_group_size * d_o, f"{w.shape=} vs {wv_group_size * d_o=}"
    return w.clone(), (sf.clone() if sf is not None else None)


fused_norm_rope_attn_rope_cast = SimpleNamespace(
    prefill=_fused_prefill, decode=_fused_decode, permute_q_b_proj=_permute_q_b_proj, permute_wv_proj=_permute_wv_proj,
)


def register(registry: Any) -> Any:
    """Register ``flash_mla`` shim (and ``flash_mla.flash_mla_interface``) on ``registry``."""
    mod = sys.modules[__name__]
    sys.modules.setdefault("flash_mla.flash_mla_interface", flash_mla_interface)
    if hasattr(registry, "register") and callable(registry.register):
        try:
            registry.register("flash_mla", __name__)
        except TypeError:
            registry.register("flash_mla", mod)
    elif callable(registry):
        registry("flash_mla", mod)
    else:
        registry["flash_mla"] = mod
    return mod
