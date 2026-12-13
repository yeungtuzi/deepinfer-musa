"""MUSA pure-PyTorch implementations of the DFlash input kernels.

Factories:
    - ``dflash_input_store_tl``: mean over hc_mult (fp32 accumulate) into a strided bf16 ``out``;
      hc_mult == 1 is a bit-exact copy that never passes through float.
    - ``copy_dflash_decode_input_tl``: per-request DFlash decode inputs, src rows then padding rows.
    - ``get_fused_dflash_get_input_tl``: fixed-stride draft-token metadata and the kv_index window.

MUSA deviations: none needed. ``%`` is only applied to non-negative values, so the C/PyTorch negative-modulo
difference cannot be observed; 2-D -> 3-D tiling is done with ``repeat_interleave`` on the row dim.
"""

from typing import Any

import torch

_DECODE_TENSOR_CNT = 9


def dflash_input_store_tl(n_embed: int, hc_mult: int) -> Any:
    del n_embed

    def _dflash_input_store(x: torch.Tensor, out: torch.Tensor) -> None:
        n = x.shape[0]
        if n == 0:
            return
        # The CUDA kernel declares x as (n, hc_mult, n_embed) strictly; ``dflash_input_store`` always hands
        # that over. A 2-D x reaches the factory only through a mis-inferred hc_mult (a caller defect), so
        # it is named here instead of folding the token dim silently away.
        assert x.dim() == 3 and x.shape[1] == hc_mult, (tuple(x.shape), hc_mult)
        if hc_mult == 1:
            out.copy_(x[:, 0, :])
            return
        out.copy_(x.float().sum(1).div_(hc_mult).to(torch.bfloat16))

    return _dflash_input_store


def copy_dflash_decode_input_tl(has_driver_inputs: bool) -> Any:
    def _copy_dflash_decode_input(*tensors: torch.Tensor | None) -> None:
        three = 3 * _DECODE_TENSOR_CNT
        assert len(tensors) == three, f"expected {three} tensors, got {len(tensors)}"
        # Slice via enumerate markers: start/stop endpoints on a *args tuple (and on our own comprehension
        # variables) evaluate incorrectly on this MUSA build's Python env, so avoid range endpoints entirely.
        blocks: list[list[torch.Tensor | None]] = [[], [], []]
        for i, tensor in enumerate(tensors):
            blocks[i // _DECODE_TENSOR_CNT].append(tensor)
        src, padding, dst = blocks
        node_cnt = _DECODE_TENSOR_CNT if has_driver_inputs else 1
        dst_req_cnt = dst[0].shape[0]
        src_req_cnt = min(src[0].shape[0], dst_req_cnt)
        tail_cnt = dst_req_cnt - src_req_cnt
        for i in range(node_cnt):
            dst_i = dst[i]
            if src_req_cnt > 0:
                dst_i[:src_req_cnt].copy_(src[i][:src_req_cnt])
            if tail_cnt > 0:
                dst_i[src_req_cnt:].copy_(padding[i][:tail_cnt])

    return _copy_dflash_decode_input


def get_fused_dflash_get_input_tl(
    swa_block_size: int,
    padded_kv_len: int,
    has_valid_token_mask: bool,
    has_gate_force_random: bool,
) -> Any:
    def _get_fused_dflash_get_input(
        slot_mapping_swa: torch.Tensor,
        positions: torch.Tensor,
        ftp: torch.Tensor,
        last_valid_offset: torch.Tensor,
        newx_slot_mapping_out: torch.Tensor,
        positions_out: torch.Tensor,
        input_ids_out: torch.Tensor,
        valid_token_mask_out: torch.Tensor | None,
        gate_force_random_out: torch.Tensor | None,
        kv_index_out: torch.Tensor,
        kv_len: int,
        window_size: int,
    ) -> None:
        real_cnt = ftp.shape[0]
        if real_cnt == 0:
            return
        bs = newx_slot_mapping_out.shape[1]
        if bs == 0:
            return
        device = ftp.device
        is_valid = ftp >= 0
        idx = ftp.clamp_min(0).to(torch.int64)
        state_offset = slot_mapping_swa[idx].to(torch.int32) - positions[idx].remainder(swa_block_size)
        accepted_pos = positions[idx].to(torch.int32) + last_valid_offset
        offs = torch.arange(bs, device=device, dtype=torch.int32)
        draft_pos = accepted_pos[:, None] + 1 + offs[None, :]
        newx = draft_pos.remainder(swa_block_size) + state_offset[:, None]
        newx_slot_mapping_out.copy_(torch.where(is_valid[:, None], newx, -1))
        positions_out.copy_(torch.where(is_valid[:, None], draft_pos, 0))
        input_ids_out.zero_()
        if has_valid_token_mask and valid_token_mask_out is not None:
            valid_token_mask_out.copy_(is_valid[:, None].expand(real_cnt, bs))
        if has_gate_force_random and gate_force_random_out is not None:
            gate_force_random_out.zero_()

        cols = torch.arange(padded_kv_len, device=device, dtype=torch.int32)[None, :]
        start_pos = (accepted_pos - (window_size - 1))[:, None]
        key_pos = start_pos + cols
        keep = is_valid[:, None] & (cols < kv_len) & (key_pos >= 0)
        kv_row = torch.where(keep, key_pos.remainder(swa_block_size) + state_offset[:, None], -1)
        if bs > 1:
            kv_row = kv_row.repeat_interleave(bs, dim=0)
        kv_index_out.copy_(kv_row)

    return _get_fused_dflash_get_input


def confidence_head_fused_tl(n_embed: int, markov_rank: int, has_markov_emb: bool) -> Any:
    """Factory for ``cuda/dflash.py:31``: ``sigmoid((x0 @ w0 + x1 @ w1) / temp)``, fp32 accumulate, out ``[n]``."""
    del n_embed, markov_rank  # widths come from the tensors at call time

    def _confidence_head_fused(
        x0: torch.Tensor, x1: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, temp: Any
    ) -> None:
        # ``has_markov_emb`` (the factory flag) decides whether ``x1`` takes part, exactly like the kernel.
        z = x0.float().matmul(weight[: x0.shape[1]].float()).reshape(-1)  # [n]
        if has_markov_emb:
            z = z + x1.float().matmul(weight[x0.shape[1]:].float()).reshape(-1)
        out.reshape(-1).copy_((z / temp).clamp(-60.0, 60.0).sigmoid())

    return _confidence_head_fused
