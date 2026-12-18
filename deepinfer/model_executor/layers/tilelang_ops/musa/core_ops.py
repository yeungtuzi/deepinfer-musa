"""MUSA pure-PyTorch implementations for PRB-09 #1, #4, #6, #7."""

from typing import Any

import torch
import torch.nn.functional as F


def gather_tl(
    D: int,
    dtype: Any,
    index_dtype: Any,
    x_stride: int,
    threads: int = 256,
) -> Any:
    del D, dtype, index_dtype, x_stride, threads

    def _gather(x: torch.Tensor, index: torch.Tensor, y: torch.Tensor) -> None:
        if index.numel() == 0:
            return
        from deepinfer.musa_ops.kernels.mp31_gemm_musa import gather_rows_zero_oob_musa

        if gather_rows_zero_oob_musa(x, index, y):
            return
        n = x.shape[0]
        if n == 0:
            y.zero_()
            return
        valid = (index >= 0) & (index < n)
        safe_idx = index.clamp(0, n - 1).to(torch.int64)
        gathered = x.index_select(0, safe_idx)
        zero = torch.zeros((), dtype=x.dtype, device=x.device)
        y.copy_(torch.where(valid.unsqueeze(1), gathered, zero))

    return _gather


def kv_index_cat_tl(
    dtype: Any,
    window_size: int,
    topk_tokens: int,
    out_stride: int,
) -> Any:
    del dtype, window_size, topk_tokens, out_stride

    def _kv_index_cat(
        kv_index: torch.Tensor,
        kv_ca_index: torch.Tensor,
        kv_index_out: torch.Tensor,
        kv_ca_index_out: torch.Tensor,
        total_k_swa: int,
        total_k: int,
    ) -> None:
        kv_index_out.copy_(kv_index)
        shift = int(total_k_swa) + int(total_k)
        kv_ca_index_out.copy_(torch.where(kv_ca_index == -1, kv_ca_index, kv_ca_index + shift))

    return _kv_index_cat


def compress_and_update_state_prefill_tl(
    DIM: int,
    COMPRESS_RATIO: int,
    HAS_INDEX: bool,
) -> Any:
    def _prefill(
        score: torch.Tensor,
        latent: torch.Tensor,
        state_cache: torch.Tensor,
        state_block_idx: torch.Tensor,
        compressed_batch_mapping: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        cu_compressed_seqlens_q: torch.Tensor,
        mirror_cp_reverse_index: torch.Tensor | None,
        kv_compressed: torch.Tensor,
    ) -> None:
        del compressed_batch_mapping
        kv_compressed.zero_()
        state_token = state_cache.shape[1]
        from deepinfer.musa_ops.capture_cache import compress_prefill_replay

        cu_q, cu_k, cu_c = compress_prefill_replay.get(
            lambda: (cu_seqlens_q.tolist(), cu_seqlens_k.tolist(), cu_compressed_seqlens_q.tolist())
        )
        score_slice = torch.empty((COMPRESS_RATIO, DIM), device=score.device, dtype=score.dtype)
        latent_slice = torch.empty((COMPRESS_RATIO, DIM), device=latent.device, dtype=latent.dtype)

        for i in range(len(cu_q) - 1):
            qs, qe = cu_q[i], cu_q[i + 1]
            ks, ke = cu_k[i], cu_k[i + 1]
            # device scalar index (works inside graph capture; a host int from .tolist() would sync)
            sidx = state_block_idx[i]
            cstart = cu_c[i]
            qlen, klen = qe - qs, ke - ks
            qstart = klen - qlen
            blk_start = qstart // COMPRESS_RATIO
            blk_end = klen // COMPRESS_RATIO

            n_blk = blk_end - blk_start
            if qstart == 0 and n_blk > 0 and (not HAS_INDEX or mirror_cp_reverse_index is None):
                end_q = qs + n_blk * COMPRESS_RATIO
                s_blk = score[qs:end_q].reshape(n_blk, COMPRESS_RATIO, DIM)
                l_blk = latent[qs:end_q].reshape(n_blk, COMPRESS_RATIO, DIM)
                kv_compressed[cstart : cstart + n_blk] = (
                    (l_blk * s_blk.softmax(dim=1)).sum(dim=1).to(torch.bfloat16)
                )
            else:
                for blk_id in range(blk_start, blk_end):
                    qid_l = blk_id * COMPRESS_RATIO
                    for j in range(COMPRESS_RATIO):
                        pos = qid_l + j
                        if pos < qstart:
                            cidx = pos % state_token
                            score_slice[j] = state_cache[sidx, cidx, 0]
                            latent_slice[j] = state_cache[sidx, cidx, 1]
                        else:
                            orig_idx = pos - qstart + qs
                            idx = (
                                int(mirror_cp_reverse_index[orig_idx].item())
                                if (HAS_INDEX and mirror_cp_reverse_index is not None)
                                else orig_idx
                            )
                            score_slice[j] = score[idx]
                            latent_slice[j] = latent[idx]
                    kv_compressed[cstart + blk_id - blk_start] = (
                        (latent_slice * score_slice.softmax(dim=0)).sum(dim=0).to(torch.bfloat16)
                    )

            store_start = max(qs, qe - state_token)
            if store_start < qe:
                orig = torch.arange(store_start, qe, device=score.device, dtype=torch.int64)
                c_idx = ((orig - qs) + qstart).remainder(state_token)
                src_idx = (
                    mirror_cp_reverse_index[orig].to(torch.int64)
                    if (HAS_INDEX and mirror_cp_reverse_index is not None)
                    else orig
                )
                # 1-D advanced index (same shape for both index tensors; a 0-dim device index vector with
                # a 1-D one mixed in triggers a host sync inside capture on MUSA)
                rows = sidx.expand_as(c_idx)
                state_cache[rows, c_idx, 0] = score[src_idx]
                state_cache[rows, c_idx, 1] = latent[src_idx]

    return _prefill


compress_and_update_state_prefill_tl.pass_configs = {}  # type: ignore[attr-defined]


def compress_and_update_state_decode_tl(
    DIM: int,
    COMPRESS_RATIO: int,
) -> Any:
    del DIM

    def _decode(
        score: torch.Tensor,
        latent: torch.Tensor,
        state_cache: torch.Tensor,
        state_block_idx: torch.Tensor,
        context_lens: torch.Tensor,
        kv_compressed: torch.Tensor,
    ) -> None:
        state_token = state_cache.shape[1]
        if score.shape[0] == 0:
            kv_compressed.zero_()
            return
        sidx = state_block_idx.to(torch.int64)
        clen = context_lens.to(torch.int64)
        valid = (clen > 0) & (sidx >= 0) & (sidx < state_cache.shape[0])
        safe_sidx = sidx.clamp(0, max(int(state_cache.shape[0]) - 1, 0))
        abs_pos = clen - 1
        cpos = abs_pos.clamp_min(0).remainder(state_token)

        old_sc = state_cache[safe_sidx, cpos, 0]
        old_la = state_cache[safe_sidx, cpos, 1]
        v_mask = valid.unsqueeze(-1)
        state_cache[safe_sidx, cpos, 0] = torch.where(v_mask, score.to(old_sc.dtype), old_sc)
        state_cache[safe_sidx, cpos, 1] = torch.where(v_mask, latent.to(old_la.dtype), old_la)

        blk_start = (abs_pos.clamp_min(0) // COMPRESS_RATIO) * COMPRESS_RATIO
        offs = torch.arange(COMPRESS_RATIO, device=score.device, dtype=torch.int64)
        pos_grid = (blk_start.unsqueeze(1) + offs.unsqueeze(0)).remainder(state_token)
        s_grid = safe_sidx.unsqueeze(1).expand_as(pos_grid)
        sc = state_cache[s_grid, pos_grid, 0]
        la = state_cache[s_grid, pos_grid, 1]
        end_mask = valid & ((abs_pos % COMPRESS_RATIO) == (COMPRESS_RATIO - 1))
        e3 = end_mask.unsqueeze(1).unsqueeze(2)
        sc_safe = torch.where(e3, sc, 0.0)
        la_safe = torch.where(e3, la, 0.0)
        comp = (la_safe * sc_safe.softmax(dim=1)).sum(dim=1).to(kv_compressed.dtype)
        kv_compressed.copy_(torch.where(end_mask.unsqueeze(1), comp, 0))

    return _decode


compress_and_update_state_decode_tl.pass_configs = {}  # type: ignore[attr-defined]


def candidate_block_max_tl(max_model_len: int, block_size: int) -> Any:
    def _candidate_block_max(
        logits: torch.Tensor,
        valid_lens: torch.Tensor,
        block_scores: torch.Tensor,
        valid_blocks: torch.Tensor,
    ) -> None:
        num_rows = logits.shape[0]
        num_blocks = (max_model_len + block_size - 1) // block_size
        padded_len = num_blocks * block_size
        cols = torch.arange(padded_len, device=logits.device)
        padded = torch.full((num_rows, padded_len), -torch.inf, dtype=torch.bfloat16, device=logits.device)
        padded[:, :max_model_len] = logits
        padded.masked_fill_(cols.unsqueeze(0) >= valid_lens.unsqueeze(1), -torch.inf)
        scores = padded.view(num_rows, num_blocks, block_size).amax(dim=-1)
        scores.clamp_max_(torch.finfo(torch.bfloat16).max)
        vb = torch.div(valid_lens + block_size - 1, block_size, rounding_mode="floor").clamp_max(num_blocks).to(valid_blocks.dtype)
        last = (vb - 1).clamp_min(0).unsqueeze(1).to(torch.int64)
        last_s = scores.gather(1, last)
        scores.scatter_(1, last, torch.where(vb.unsqueeze(1) > 0, torch.full_like(last_s, torch.inf), last_s))
        block_scores.copy_(scores)
        valid_blocks[:num_rows].copy_(vb)

    return _candidate_block_max


def get_candidate_compact_lens_tl(topk_blocks: int, block_size: int) -> Any:
    del topk_blocks

    def _get_lens(
        candidate_blocks: torch.Tensor,
        valid_lens: torch.Tensor,
        compact_lens: torch.Tensor,
    ) -> None:
        tokens = (valid_lens.unsqueeze(1) - candidate_blocks * block_size).clamp_(min=0, max=block_size)
        tokens.masked_fill_(candidate_blocks < 0, 0)
        compact_lens.copy_(tokens.sum(dim=1, dtype=torch.int32))

    return _get_lens


def restore_candidate_indices_inplace_tl(
    topk_tokens: int,
    topk_blocks: int,
    block_size: int,
    has_offset: bool,
) -> Any:
    del topk_tokens, topk_blocks

    def _restore(
        compact_indices: torch.Tensor,
        candidate_blocks: torch.Tensor,
        output_idx_offset: torch.Tensor,
    ) -> None:
        cap = candidate_blocks.shape[1] * block_size
        valid = (compact_indices >= 0) & (compact_indices < cap)
        safe = compact_indices.clamp(0, max(cap - 1, 0))
        slots = torch.div(safe, block_size, rounding_mode="floor")
        offs = safe.remainder(block_size)
        bids = candidate_blocks.gather(1, slots.to(torch.int64))
        restored = bids * block_size + offs
        if has_offset:
            restored = restored + output_idx_offset.unsqueeze(1)
        compact_indices.copy_(torch.where(valid & (bids >= 0), restored, -1).to(torch.int32))

    return _restore


def convert_kv_index_tl(s: int, k: int, n: int, block_size: int) -> Any:
    del s, k

    def _convert(
        topk_idxs: torch.Tensor,
        context_lens: torch.Tensor,
        block_tables: torch.Tensor,
    ) -> None:
        b, _s, _k = topk_idxs.shape
        safe_idxs = topk_idxs.clamp_min(0)
        logical_blk = torch.div(safe_idxs, block_size, rounding_mode="floor").clamp(0, max(n - 1, 0))
        phys_blk = block_tables.gather(1, logical_blk.reshape(b, _s * _k).to(torch.int64)).reshape_as(topk_idxs)
        phys_idx = phys_blk * block_size + safe_idxs.remainder(block_size)
        valid = (
            (topk_idxs >= 0)
            & (phys_blk >= 0)
            & (torch.arange(_k, device=topk_idxs.device).view(1, 1, _k) < context_lens.unsqueeze(-1))
        )
        topk_idxs.copy_(torch.where(valid, phys_idx, -1).to(torch.int32))

    return _convert


# ---------------------------------------------------------------------------
# norm (RMSNorm + optional residual add + optional fp8 quant, musa reference)
# ---------------------------------------------------------------------------

from ..common import FLOAT8E4M3_MAX, FP8_AMAX_MARGIN


def _ue8m0_exp_scale(scale: torch.Tensor) -> torch.Tensor:
    """Mirror of cuda/quant.py ``ue8m0_exp_scale``: round a positive float up to a power of
    two and return ``-ceil(log2(scale))``, the power-of-two exponent of the quant multiplier."""
    return -(((scale.view(torch.int32) - 1) >> 23) + 1 - 127)


def _unsupported(msg: str) -> Any:
    # ops.py is still mid-import while it loads this module, so import the error lazily
    from ..ops import KernelUnavailableError

    raise KernelUnavailableError(f"norm_tl (musa): {msg}")


def norm_tl(
    d: int,
    dtype: Any,
    return_dtype: Any,
    reduce_dtype: Any,
    has_residual: bool,
    eps: float,
    out_scale: float,
    do_fp8_cast: bool,
    num_per_channels: int,
    use_tma_aligned_col_major_sf: bool,
    round_sf: bool,
    use_packed_ue8m0: bool,
    return_origin_out: bool,
    xdim: int,
    shared_sf_block_m: int,
    x_stride_s: int,
    y_stride_s: int,
    residual_stride_s: int,
    residual_out_stride_s: int,
    y_origin_stride_s: int,
    sf_stride_s: int,
) -> Any:
    """RMSNorm forward with optional fused residual add and fp8 e4m3 per-``num_per_channels``
    quant. Same call contract and output slots as ``tilelang_ops/cuda/norm.py``: the returned
    callable takes ``(x, y, w, residual, residual_out, sf, shared_sf, y_origin)`` and writes
    only the enabled outputs in place (``reduce_dtype`` is float32 in every caller)."""
    del dtype, return_dtype, reduce_dtype, y_stride_s, residual_stride_s
    del residual_out_stride_s, y_origin_stride_s
    assert xdim in (2, 3)
    assert not use_packed_ue8m0 or round_sf
    assert shared_sf_block_m == 0 or (do_fp8_cast and round_sf and num_per_channels == 32)
    if do_fp8_cast:
        assert num_per_channels != 0, "norm_tl (musa): num_per_channels is 0 while casting fp8"
        assert d % num_per_channels == 0
        d_scale = d // num_per_channels

    def _norm(
        x: torch.Tensor,
        y: torch.Tensor,
        w: torch.Tensor,
        residual: torch.Tensor,
        residual_out: torch.Tensor,
        sf: torch.Tensor,
        shared_sf: torch.Tensor,
        y_origin: torch.Tensor,
    ) -> None:
        if xdim == 3:
            b, m = x.shape[0], x.shape[1]
        else:
            # 2D x reaches the kernel as the dispatcher's view(1, *shape), i.e. (1, m, d)
            b, m = 1, x.shape[-2]
        if x.device.type == "musa" and x.dtype == torch.bfloat16:
            from deepinfer.musa_ops.kernels import mp31_gemm_musa

            xs_fast = x.unsqueeze(0) if x.ndim == 2 else (x if x.shape[0] == b else x.reshape(b, m, d))
            if mp31_gemm_musa.rmsnorm_fp8_musa(
                xs_fast,
                w,
                eps,
                out_scale,
                has_residual,
                residual,
                residual_out,
                y,
                do_fp8_cast,
                round_sf,
                use_packed_ue8m0,
                sf,
                return_origin_out,
                y_origin,
                shared_sf_block_m,
                shared_sf,
                num_per_channels if do_fp8_cast else 0,
            ):
                return
        # x/y/... strided views: read into a dense [b, m, d] fp32 buffer (torch honours the
        # stride tuple, so x_stride_s / residual_stride_s are not needed here)
        xs = x if xdim == 3 else x.unsqueeze(0)
        xs = xs.reshape(b, m, d)  # (b, m, d) view handles both layouts and non-contiguous strides
        xf = xs.to(torch.float32)
        if has_residual:
            rs = (residual if xdim == 3 else residual.unsqueeze(0)).reshape(b, m, d)
            # residual add in the input dtype, then convert, matching the CUDA order
            summed = xs + rs
            xf = summed.to(torch.float32)
            residual_out.reshape(b, m, d).copy_(summed)
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = (xf * rstd) * (w.to(torch.float32) * out_scale)
        # CUDA stores the normed row through the input dtype before casting to fp32
        y_val = normed  # CUDA keeps fp32 here (cuda/norm.py:261-263); only the fp8 path narrows
        if not do_fp8_cast:
            y.reshape(b, m, d).copy_(y_val.to(y.dtype))
        if return_origin_out:
            y_origin.reshape(b, m, d).copy_(y_val.to(y_origin.dtype))

        if do_fp8_cast:
            # Match cuda/norm.py:282 rounding through x.dtype before per-group absmax quantization.
            groups = y_val.to(x.dtype).to(torch.float32).reshape(b, m, d_scale, num_per_channels)
            amax = groups.abs().amax(dim=-1).clamp_min(FP8_AMAX_MARGIN)
            if round_sf:
                exp_scale = _ue8m0_exp_scale(amax / FLOAT8E4M3_MAX)
                scale = ((exp_scale + 127) << 23).view(torch.float32)
                sf_uint8 = (-exp_scale + 127).to(torch.uint8)
                if not use_packed_ue8m0:
                    sf_float = ((-exp_scale + 127) << 23).view(torch.float32)
            else:
                scale = FLOAT8E4M3_MAX / amax
                sf_float = amax / FLOAT8E4M3_MAX
            q = (groups * scale.unsqueeze(-1)).clamp(-FLOAT8E4M3_MAX, FLOAT8E4M3_MAX)
            y.reshape(b, m, d).copy_(q.reshape(b, m, d).to(torch.float8_e4m3fn))
            # Direct in-place copies write into the strided/non-contiguous sf views passed by norm.py
            # without creating detached .reshape() temporaries.
            if use_packed_ue8m0:
                if use_tma_aligned_col_major_sf or sf.ndim == 4:
                    packs = (d_scale + 3) // 4
                    pad_c = packs * 4 - d_scale
                    sf_u8_pad = F.pad(sf_uint8, (0, pad_c), value=0) if pad_c else sf_uint8
                    sf.copy_(sf_u8_pad.reshape(b, m, packs, 4))
                else:
                    target = sf if sf.ndim == 3 else sf.view(b, m, d_scale)
                    target.copy_(sf_uint8)
            else:
                sf_view = sf.view(b, m, d_scale) if (sf.ndim == 2 and b == 1) else sf
                sf_view.copy_(sf_float)

            if shared_sf_block_m > 0 and m > 0:
                t = torch.arange(m, device=xs.device, dtype=torch.int64)
                per_block = ((shared_sf_block_m + 127) // 128) * 128
                bi = t % shared_sf_block_m
                dst_rows = (
                    (t // shared_sf_block_m) * per_block
                    + (bi // 128) * 128
                    + (bi % 32) * 4
                    + (bi % 128) // 32
                )
                src = sf_uint8.reshape(m, d // 128, 4)
                shared_sf.index_copy_(0, dst_rows, src)

    return _norm


norm_tl.pass_configs = {}  # type: ignore[attr-defined]

def expand_swa_index_tl(width: int) -> Any:
    """MUSA reference for `expand_swa_index_tl` (cuda/swa_index.py:7).

    Two KV segments per token are expanded into a dense prefill SWA index row:
    `col < len1` -> `offset1 + col`, `col < len1+len2` -> `offset2 - len1 + col`, else -1.
    Same math as the dispatcher's own torch path (`tilelang_ops/swa_index.py:15-25`), applied
    per row and clipped to `width`.
    """
    assert width > 0

    def _expand_swa_index(pivots: torch.Tensor, output: torch.Tensor) -> None:
        assert pivots.is_contiguous() and output.is_contiguous()
        assert pivots.dtype == torch.int32 and output.dtype == torch.int32
        assert pivots.dim() == 2 and pivots.shape[1] == 4, tuple(pivots.shape)
        assert output.shape == (pivots.shape[0], width), (tuple(output.shape), width)
        arange = torch.arange(width, dtype=torch.int32, device=pivots.device).unsqueeze(0)
        len1 = pivots[:, 1].unsqueeze(1)
        out = torch.full((pivots.shape[0], width), -1, dtype=torch.int32, device=pivots.device)
        out = torch.where(arange < len1, pivots[:, 0].unsqueeze(1) + arange, out)
        out = torch.where((arange >= len1) & (arange < len1 + pivots[:, 3].unsqueeze(1)),
                          (pivots[:, 2] - pivots[:, 1]).unsqueeze(1) + arange, out)
        output.copy_(out)

    return _expand_swa_index


expand_swa_index_tl.pass_configs = {}  # type: ignore[attr-defined]

