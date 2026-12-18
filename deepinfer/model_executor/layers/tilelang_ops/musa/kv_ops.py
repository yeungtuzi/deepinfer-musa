"""MUSA pure-PyTorch and MP31 `.mu` implementations for PRB-09 #2, #3, #5."""

import os
from typing import Any

import torch
from tile_kernels import quant
from tile_kernels.torch import cast_back as torch_cast_back

from deepinfer.model_executor.layers.tilelang_ops.cache_common import (
    KVCacheFormat,
    KVCacheTensors,
    ref_cast_from_bf16,
    ref_cast_to_bf16,
)


def _scatter_slots(
    cache: torch.Tensor,
    slots: torch.Tensor,
    values: torch.Tensor,
    block_size: int,
) -> None:
    if cache.device.type == "musa":
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        if mp31_gemm_musa.scatter_slots_musa(cache, slots, values, block_size):
            return
    idx = torch.nonzero(slots >= 0, as_tuple=False).reshape(-1)
    if idx.numel() == 0:
        return
    v_slots = slots.index_select(0, idx).to(torch.int64)
    blk, off = v_slots // block_size, v_slots % block_size
    c_view = cache.view(torch.uint8) if cache.dtype == torch.float8_e4m3fn else cache
    v_view = values.view(torch.uint8) if values.dtype == torch.float8_e4m3fn else values
    c_view[blk, off] = v_view.index_select(0, idx)


def _gather_segments(
    data: torch.Tensor,
    exp_blk: torch.Tensor,
    safe_off: torch.Tensor,
    nonempty: torch.Tensor,
) -> torch.Tensor:
    blk = exp_blk.reshape(-1)
    off = safe_off.reshape(-1)
    if data.dtype == torch.float8_e4m3fn:
        g = data.view(torch.uint8)[blk, off]
        return torch.where(nonempty, g, 0).view(data.dtype)
    g = data[blk, off]
    return torch.where(nonempty, g, 0)


def _seg_lens_total(seg_lens: torch.Tensor) -> int:
    """Host total of seg_lens (replayed from the warmup pass during graph capture)."""
    from deepinfer.musa_ops.capture_cache import kv_load_replay

    return kv_load_replay.get(lambda: int(seg_lens.sum()))


def _rows_per_segment(seg_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Segment id and in-segment row of every destination row, in destination order.

    Segment ``i`` owns ``seg_lens[i]`` consecutive rows and the rows are laid out in segment order,
    so the owner of row ``k`` is the number of segment ends ``<= k``. Both outputs have length
    ``seg_lens.sum()``; nothing of size ``num_segments * block_size`` is materialised (T13h).
    """
    total = _seg_lens_total(seg_lens)
    n_seg = int(seg_lens.shape[0])
    flat = torch.arange(total, dtype=torch.int64, device=seg_lens.device)
    ends = torch.cumsum(seg_lens, 0)
    # `searchsorted(right=True)` maps a row to its owning segment. MUSA has no ranking kernel here,
    # so boolean sums (whose kernels are unexercised in this build) stay off the path.
    # NOTE: `total` is frozen at capture time (host read); clamp so a prefill-graph replay whose
    # real seg_lens sum differs from the capture's cannot index past the last segment.
    seg_id = torch.searchsorted(ends, flat, right=True).clamp_(max=max(n_seg - 1, 0))
    starts = ends - seg_lens
    return seg_id, flat - starts[seg_id]


def _segment_dst_offsets(dst_offsets: torch.Tensor, seg_lens: torch.Tensor) -> torch.Tensor:
    """Destination rows of ``load_segments`` (``[src_block_id, src_begin, src_end, dst_offset]``).

    Replaces the masked cartesian product ``(dst_offsets.unsqueeze(1) + arange(block_size))[valid]``
    and its ``nonzero`` reduction: the row count and the order are identical, the temporaries are
    ``total_tokens`` instead of ``num_segments * block_size`` (T13h, see §15 of T13_FIRST_RUN.md).
    """
    if _seg_lens_total(seg_lens) == 0:
        return dst_offsets.new_empty(0)
    seg_id, row_in_seg = _rows_per_segment(seg_lens)
    return dst_offsets[seg_id] + row_in_seg


def _segment_src_offsets(src_begins: torch.Tensor, seg_lens: torch.Tensor) -> torch.Tensor:
    """Source page offset of every destination row (same order as :func:`_segment_dst_offsets`).

    The previous code gathered ``(num_segments, block_size)`` rows out of
    ``src_begins.unsqueeze(1) + arange(block_size)``; every segment contributed the same prefix
    ``[0, seg_lens[i])``, so the flat result is ``src_begins[seg] + row_in_seg``.
    """
    if _seg_lens_total(seg_lens) == 0:
        return src_begins.new_empty(0)
    seg_id, row_in_seg = _rows_per_segment(seg_lens)
    return src_begins[seg_id] + row_in_seg


def _hadamard_transform(x: torch.Tensor, scale: float) -> torch.Tensor:
    dim = x.shape[-1]
    orig_shape, orig_dtype = x.shape, x.dtype
    y = x.reshape(-1, dim).to(torch.float32)
    h = 1
    while h < dim:
        y = y.view(-1, dim // (2 * h), 2, h)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2).view(-1, dim)
        h *= 2
    return (y * scale).reshape(orig_shape).to(orig_dtype)


def _apply_rope_inplace(
    rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    is_neox: bool,
    conjugate: bool,
) -> None:
    pos = positions.to(torch.int64)
    c = cos[pos].unsqueeze(1)
    s = sin[pos].unsqueeze(1)
    if conjugate:
        s = -s
    rf = rot.to(torch.float32)
    if is_neox:
        half = rf.shape[-1] // 2
        a, b = rf[..., :half], rf[..., half:]
        out = torch.cat((a * c - b * s, a * s + b * c), dim=-1)
    else:
        a, b = rf[..., 0::2], rf[..., 1::2]
        out = torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)
    rot.copy_(out.to(rot.dtype))


def load_paged_kv_cache_tl(
    layout: KVCacheFormat,
    block_size: int,
    fp4_value_block_stride: int = 0,
    fp4_value_stride: int = 0,
    fp4_scale_stride: int = 0,
    **kwargs: Any,
) -> Any:
    del fp4_value_block_stride, fp4_value_stride, fp4_scale_stride, kwargs

    def _load(
        load_segments: torch.Tensor,
        kv: torch.Tensor,
        kv_sf: torch.Tensor,
        cache_value: torch.Tensor,
        cache_sf: torch.Tensor,
    ) -> None:
        if load_segments.shape[0] == 0:
            return
        if (
            load_segments.device.type == "musa"
            and load_segments.dtype == torch.int32
            and os.environ.get("DEEPINFER_MUSA_FAST_LOAD_KV", "1") != "0"
        ):
            from deepinfer.musa_ops.kernels import mp31_gemm_musa

            if layout.quantized_dtype is None:
                if mp31_gemm_musa.gather_paged_kv_u8_musa(cache_value, load_segments, kv):
                    return
            elif not layout.do_cast:
                kv_dst = kv.view(torch.uint8) if kv.dtype == torch.float8_e4m3fn else kv
                cv_src = cache_value.view(torch.uint8) if cache_value.dtype == torch.float8_e4m3fn else cache_value
                sf_dst = kv_sf.unsqueeze(-1) if (kv_sf.ndim == 1 and cache_sf.ndim == 3 and cache_sf.shape[-1] == 1) else kv_sf
                sf_dst_u8 = sf_dst.view(torch.uint8) if sf_dst.dtype == torch.float8_e4m3fn else sf_dst
                csf_src_u8 = cache_sf.view(torch.uint8) if cache_sf.dtype == torch.float8_e4m3fn else cache_sf
                if mp31_gemm_musa.gather_paged_kv_u8_musa(cv_src, load_segments, kv_dst) and mp31_gemm_musa.gather_paged_kv_u8_musa(csf_src_u8, load_segments, sf_dst_u8):
                    return
            elif layout.quantized_dtype == "e4m3" and layout.sf_format == "ue8m0" and kv.dtype == torch.bfloat16:
                tot_rows = int(kv.shape[0])
                g_val = torch.zeros((tot_rows, layout.quantized_elements), dtype=torch.float8_e4m3fn, device=kv.device)
                g_sf = torch.zeros((tot_rows, int(cache_sf.shape[-1])), dtype=torch.uint8, device=kv.device)
                cv_src = cache_value.view(torch.uint8) if cache_value.dtype == torch.float8_e4m3fn else cache_value
                csf_src = cache_sf.view(torch.uint8) if cache_sf.dtype == torch.float8_e4m3fn else cache_sf
                if (
                    mp31_gemm_musa.gather_paged_kv_u8_musa(cv_src, load_segments, g_val.view(torch.uint8))
                    and mp31_gemm_musa.gather_paged_kv_u8_musa(csf_src, load_segments, g_sf)
                    and mp31_gemm_musa.dequant_fp8_2d_musa(g_val, g_sf, 1, layout.elements_per_sf, out=kv) is not None
                ):
                    return
        src_block_ids = load_segments[:, 0]
        safe_blk = src_block_ids.to(torch.int64).clamp_min(0)
        src_begins = load_segments[:, 1].to(torch.int64)
        seg_lens = (load_segments[:, 2] - load_segments[:, 1]).to(torch.int64)
        dst_offsets = load_segments[:, 3].to(torch.int64)

        if _seg_lens_total(seg_lens) == 0:
            return

        # Rows come out in destination order, so compute segment mapping once (1 sync, not 3).
        seg_of_row, row_in_seg = _rows_per_segment(seg_lens)
        dst_valid = (dst_offsets[seg_of_row] + row_in_seg).clamp_(max=max(int(kv.shape[0]) - 1, 0))
        safe_off = (src_begins[seg_of_row] + row_in_seg).clamp(0, block_size - 1)
        exp_blk = safe_blk[seg_of_row].unsqueeze(1)
        nonempty_rows = (src_block_ids[seg_of_row] != -1)[:, None]

        if layout.quantized_dtype is None:
            gathered = _gather_segments(cache_value, exp_blk, safe_off, nonempty_rows)
            kv.index_copy_(0, dst_valid, gathered)
            return

        g_val = _gather_segments(cache_value, exp_blk, safe_off, nonempty_rows)
        g_sf = _gather_segments(cache_sf, exp_blk, safe_off, nonempty_rows)
        if layout.do_cast:
            if layout.sf_format == "ue8m0":
                g_sf = (g_sf[..., : layout.num_scales].to(torch.int32) * (1 << 23)).view(torch.float32)
            bf16 = ref_cast_to_bf16(KVCacheTensors(g_val, g_sf, None), layout)
            kv.index_copy_(0, dst_valid, bf16)
            return

        if kv.dtype == torch.float8_e4m3fn:
            kv.view(torch.uint8).index_copy_(0, dst_valid, g_val.view(torch.uint8))
        else:
            kv.index_copy_(0, dst_valid, g_val)

        sf_src = g_sf.view(torch.uint8) if g_sf.dtype == torch.float8_e4m3fn else g_sf
        sf_v = sf_src
        if kv_sf.ndim == 1 and sf_v.ndim == 2 and sf_v.shape[-1] == 1:
            sf_v = sf_v.squeeze(-1)
        if kv_sf.dtype == torch.float8_e4m3fn:
            kv_sf.view(torch.uint8).index_copy_(0, dst_valid, sf_v)
        else:
            kv_sf.index_copy_(0, dst_valid, sf_v)

    return _load


def store_kv_cache_tl(
    layout: KVCacheFormat,
    block_size: int,
    fp4_value_block_stride: int = 0,
    fp4_value_stride: int = 0,
    fp4_scale_stride: int = 0,
    **kwargs: Any,
) -> Any:
    del fp4_value_block_stride, fp4_value_stride, fp4_scale_stride, kwargs

    def _store(
        kv: torch.Tensor,
        cache_value: torch.Tensor,
        cache_sf: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        n = slot_mapping.shape[0]
        if n == 0:
            return
        encoded = ref_cast_from_bf16(kv, layout)
        if layout.quantized_dtype is None:
            _scatter_slots(cache_value, slot_mapping, encoded.bf16_data, block_size)
            return
        _scatter_slots(cache_value, slot_mapping, encoded.quantized_data, block_size)
        if layout.sf_format == "ue8m0":
            sf = encoded.sf_data.clone(memory_format=torch.contiguous_format).view(torch.uint8).view(n, -1)
        else:
            sf = encoded.sf_data.view(n, -1)
        _scatter_slots(cache_sf, slot_mapping, sf, block_size)

    return _store


def fused_norm_rope_hadamard_cast_store_kvcache_tl(
    num_heads: int,
    head_dim: int,
    *,
    do_norm: bool,
    norm_eps: float,
    do_rope: bool,
    rotary_dim: int,
    rope_offset: int,
    positions_dtype: str,
    is_neox: bool,
    conjugate: bool,
    do_hadamard: bool,
    hadamard_scale: float,
    cast_fmt: str,
    num_per_channels: int,
    round_sf: bool,
    sf_format: str,
    return_bf16: bool,
    bf16_stage: str,
    return_quant: bool,
    cache_layout: KVCacheFormat | None,
    block_size: int,
    small_batch: bool,
) -> Any:
    del positions_dtype, small_batch

    def _fused(
        x: torch.Tensor,
        weight: torch.Tensor | None,
        positions: torch.Tensor | None,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        out_bf16: torch.Tensor | None,
        out_quant: torch.Tensor | None,
        sf_kernel: torch.Tensor | None,
        cache_quant: torch.Tensor | None,
        cache_sf: torch.Tensor | None,
        slot_mapping: torch.Tensor | None,
    ) -> None:
        n = x.shape[0]
        if n == 0:
            return
        if x.device.type == "musa":
            from deepinfer.musa_ops.kernels import mp31_gemm_musa

            do_cache_store = (
                cache_layout is not None
                and cache_quant is not None
                and cache_sf is not None
                and slot_mapping is not None
            )
            if mp31_gemm_musa.fused_norm_rope_hadamard_cast_store_musa(
                x,
                weight,
                norm_eps,
                do_norm,
                positions,
                cos,
                sin,
                do_rope,
                rotary_dim,
                rope_offset,
                is_neox,
                conjugate,
                do_hadamard,
                hadamard_scale,
                cast_fmt,
                num_per_channels,
                round_sf,
                sf_format,
                out_bf16 if return_bf16 else None,
                bf16_stage,
                return_quant,
                out_quant,
                sf_kernel,
                do_cache_store,
                cache_quant,
                cache_sf,
                slot_mapping,
                block_size,
            ):
                return
        if do_norm:
            assert weight is not None
            xf = x.to(torch.float32)
            rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
            work = (xf * rstd * weight.to(torch.float32)).to(torch.bfloat16)
        else:
            work = x.clone()
        if return_bf16 and bf16_stage == "norm" and out_bf16 is not None:
            out_bf16.copy_(work)

        if do_rope:
            assert positions is not None and cos is not None and sin is not None
            _apply_rope_inplace(
                work[..., rope_offset : rope_offset + rotary_dim],
                cos,
                sin,
                positions,
                is_neox,
                conjugate,
            )
        if do_hadamard:
            work = _hadamard_transform(work, hadamard_scale)
        if return_bf16 and bf16_stage == "transform" and out_bf16 is not None:
            out_bf16.copy_(work)

        if cast_fmt:
            flat = work.contiguous().view(n * num_heads, head_dim)
            if sf_format == "e4m3":
                tmp_layout = cache_layout or KVCacheFormat(
                    "e2m1", head_dim, num_per_channels, 0, True, "e4m3", "e4m3_tmp", token_interleaved=True
                )
                enc = ref_cast_from_bf16(flat, tmp_layout)
                q_data, q_sf = enc.quantized_data, enc.sf_data
            else:
                q_data, q_sf = quant.per_token_cast(
                    flat,
                    cast_fmt,
                    num_per_channels,
                    round_sf=round_sf,
                    use_tma_aligned_col_major_sf=False,
                    use_packed_ue8m0=(sf_format == "ue8m0"),
                )

            if return_quant and out_quant is not None and sf_kernel is not None:
                out_quant.view(torch.uint8).copy_(q_data.view(n, num_heads, -1).view(torch.uint8))
                if sf_format == "ue8m0":
                    sf_kernel.copy_(q_sf.contiguous().view(torch.uint8).view(n, num_heads, -1))
                else:
                    sf_kernel.view(torch.uint8).copy_(q_sf.view(n, num_heads, -1).view(torch.uint8))

            if return_bf16 and bf16_stage == "cast_back" and out_bf16 is not None:
                if sf_format == "ue8m0":
                    sf_u8 = q_sf.contiguous().view(torch.uint8).view(n * num_heads, -1)
                    sf_f32 = (sf_u8.to(torch.int32) * (1 << 23)).view(torch.float32)
                    cb = torch_cast_back((q_data, sf_f32), "bf16", block_size=(1, num_per_channels))
                else:
                    cb = torch_cast_back((q_data, q_sf), "bf16", block_size=(1, num_per_channels))
                out_bf16.copy_(cb.view(n, num_heads, head_dim))

            if cache_layout is not None and cache_quant is not None and cache_sf is not None and slot_mapping is not None:
                _scatter_slots(cache_quant, slot_mapping, q_data.view(n, -1), block_size)
                sf_rows = (
                    q_sf.contiguous().view(torch.uint8).view(n, -1)
                    if sf_format == "ue8m0"
                    else q_sf.view(n, -1)
                )
                _scatter_slots(cache_sf, slot_mapping, sf_rows, block_size)

    return _fused
