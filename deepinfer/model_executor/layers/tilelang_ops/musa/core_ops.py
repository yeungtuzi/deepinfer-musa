"""MUSA pure-PyTorch implementations for PRB-09 #1, #4, #6, #7."""

from typing import Any

import torch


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
        cu_q = cu_seqlens_q.tolist()
        cu_k = cu_seqlens_k.tolist()
        cu_c = cu_compressed_seqlens_q.tolist()
        sb = state_block_idx.tolist()
        score_slice = torch.empty((COMPRESS_RATIO, DIM), device=score.device, dtype=score.dtype)
        latent_slice = torch.empty((COMPRESS_RATIO, DIM), device=latent.device, dtype=latent.dtype)

        for i in range(len(cu_q) - 1):
            qs, qe = cu_q[i], cu_q[i + 1]
            ks, ke = cu_k[i], cu_k[i + 1]
            sidx, cstart = sb[i], cu_c[i]
            qlen, klen = qe - qs, ke - ks
            qstart = klen - qlen
            blk_start = qstart // COMPRESS_RATIO
            blk_end = klen // COMPRESS_RATIO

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
                state_cache[sidx, c_idx, 0] = score[src_idx]
                state_cache[sidx, c_idx, 1] = latent[src_idx]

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
        sidx = state_block_idx.to(torch.int64)
        abs_pos = context_lens.to(torch.int64) - 1
        cpos = abs_pos.remainder(state_token)
        state_cache[sidx, cpos, 0] = score
        state_cache[sidx, cpos, 1] = latent

        kv_compressed.zero_()
        end_idx = torch.nonzero((abs_pos % COMPRESS_RATIO) == (COMPRESS_RATIO - 1), as_tuple=False).squeeze(-1)
        if end_idx.numel() > 0:
            blk_start = (abs_pos[end_idx] // COMPRESS_RATIO) * COMPRESS_RATIO
            offs = torch.arange(COMPRESS_RATIO, device=score.device, dtype=torch.int64)
            pos_grid = (blk_start.unsqueeze(1) + offs.unsqueeze(0)).remainder(state_token)
            s_grid = sidx[end_idx].unsqueeze(1).expand_as(pos_grid)
            sc = state_cache[s_grid, pos_grid, 0]
            la = state_cache[s_grid, pos_grid, 1]
            kv_compressed[end_idx] = (la * sc.softmax(dim=1)).sum(dim=1).to(torch.bfloat16)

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
        logical_blk = torch.div(topk_idxs, block_size, rounding_mode="floor").clamp(0, max(n - 1, 0))
        phys_blk = block_tables.gather(1, logical_blk.reshape(b, _s * _k).to(torch.int64)).reshape_as(topk_idxs)
        phys_idx = phys_blk * block_size + topk_idxs.remainder(block_size)
        valid = torch.arange(_k, device=topk_idxs.device).view(1, 1, _k) < context_lens.unsqueeze(-1)
        topk_idxs.copy_(torch.where(valid, phys_idx, -1).to(torch.int32))

    return _convert
