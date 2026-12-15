# SPDX-License-Identifier: Apache-2.0
"""Pure-torch stand-in for ``deep_select`` (only ``deep_select.interface.topk`` is used).

Call sites: ``layers/sampler.py:646`` (``sorted=True``, top-logprob rows), ``layers/sampler_utils.py:68``
(``sorted=False``), ``models/v4_modules/index_attn.py:255/411/547`` (``sorted=False, sorted_index=True,
end``, ``output_idx``, ``return_value=False``). Top-k is over the largest scores along ``-1``:
- ``sorted=True`` keeps values in descending order with ties broken by ascending index.
- ``sorted_index=True`` keeps selected live indices in ascending index order (mutually exclusive
  with ``sorted=True`` per upstream ``deep_select.py:245-246`` and CUDA kernel ``Config::sorted_index``),
  leaving OOB lanes past ``min(k, end)`` at the tail filled with ``idx_oob_fill_value``.
- ``sorted=False, sorted_index=False/None`` returns the top-k set without guaranteeing order.

The package split mirrors the end-user syntax: ``from deep_select.interface import topk`` needs a
real module node, so ``interface.py`` serves it and this file holds the implementation.

Tie-break is by index, *not* ``torch.topk``: on ties ``torch.topk`` is neither stable nor complete —
CPU measurement over random integer scores gave 266/300 index-order mismatches and 112/300 wrong
tie *sets* against the ``(-value, -index)`` reference used here, which matches
``torch.sort(descending=True, stable=True)`` exactly, NaN ranked above ``+inf``.
"""

from __future__ import annotations

import math
import os
import torch

INF = float("inf")


def _ranked(scores: torch.Tensor) -> torch.Tensor:
    """Descending ``(-value, -index)`` order; NaN is ranked above ``+inf``.

    Normalizes ``-0.0`` to ``+0.0`` because MUSA radix sort distinguishes signed zero while
    IEEE comparison treats them as equal; ``torch.sort(..., stable=True)`` matches CPU
    descending tie-breaking and keeps ``NaN`` strictly before ``+inf``.
    """
    key = torch.where(scores == 0, torch.zeros_like(scores), scores)
    return torch.sort(key, dim=-1, descending=True, stable=True).indices


def topk(
    input: torch.Tensor,  # noqa: A002  (upstream keyword name)
    k: int,
    sorted: bool,  # noqa: A002  (upstream positional name)
    end=None,
    indices_type: torch.dtype = torch.int32,
    sorted_index=None,
    output_idx=None,
    output_idx_offset=None,
    idx_oob_fill_value: int | None = None,
    value_oob_fill_value: float = -INF,  # T13V: upstream default deep_select.py:217
    return_value: bool = True,
    **unused,  # e.g. the ``topk=`` keyword used by the upstream npu_ops adapter
):
    if sorted and sorted_index:
        raise RuntimeError("sorted and sorted_index cannot both be True")
    scores = input.float() if input.dtype in (torch.float16, torch.bfloat16) else input
    rows, n = scores.shape[:-1], scores.shape[-1]
    k = int(k)
    has_end = end is not None and end.numel()
    oob = (n if idx_oob_fill_value is None else int(idx_oob_fill_value)) if has_end else n
    R = math.prod(rows) if rows else 1
    if (
        os.environ.get("DEEPINFER_MUSA_FAST_TOPK", "1") != "0"
        and scores.device.type == "musa"
        and k > 0
        and n > 0
        and (R >= 16 or n <= 16384)
        and scores.numel() > 0
        and scores.dtype == torch.float32
        and (not sorted or float(value_oob_fill_value) == float("-inf"))
    ):
        from deepinfer.musa_ops.kernels import mp31_gemm_musa

        if mp31_gemm_musa.is_available():
            scores_2d = scores.reshape(R, n).contiguous()
            end_1d = end.reshape(R).to(device=scores.device, dtype=torch.int32).contiguous() if has_end else None
            off_1d = (
                None
                if output_idx_offset is None
                else output_idx_offset.reshape(R).to(device=scores.device, dtype=torch.int32).contiguous()
            )
            direct_out = (
                not sorted
                and output_idx is not None
                and output_idx.device == scores.device
                and output_idx.dtype == torch.int32
                and output_idx.is_contiguous()
                and tuple(output_idx.shape) == (*rows, k)
            )
            idx_2d = output_idx.reshape(R, k) if direct_out else torch.empty((R, k), dtype=torch.int32, device=scores.device)
            need_vals = bool(return_value or sorted)
            val_2d = torch.empty((R, k), dtype=torch.float32, device=scores.device) if need_vals else None
            if mp31_gemm_musa.fast_topk_f32_musa(
                scores_2d, k, idx_2d, val_2d, end_1d, off_1d, int(oob), float(value_oob_fill_value)
            ):
                if sorted:
                    norm_v = torch.where(val_2d == 0, torch.zeros_like(val_2d), val_2d)
                    order = torch.sort(norm_v, dim=-1, descending=True, stable=True).indices
                    idx_2d = idx_2d.gather(-1, order)
                    if return_value:
                        val_2d = val_2d.gather(-1, order)
                idx = idx_2d.reshape(*rows, k)
                if idx.dtype != indices_type:
                    idx = idx.to(indices_type)
                if output_idx is not None and idx.data_ptr() != output_idx.data_ptr():
                    output_idx.copy_(idx)
                    idx = output_idx
                vals = val_2d.reshape(*rows, k) if return_value else None
                return vals, idx
    if has_end:
        end_col = end.reshape(*rows, 1).to(scores.device)
        live = torch.arange(n, device=scores.device) < end_col
        scores = torch.where(live, scores, torch.full_like(scores, value_oob_fill_value))
        oob = n if idx_oob_fill_value is None else idx_oob_fill_value  # masked lanes are out of range
    else:
        end_col, oob = None, n
    idx = _ranked(scores)[..., : min(max(k, 0), n)]
    if sorted_index and idx.shape[-1] > 1:
        idx = idx.sort(-1).values
    vals = scores.gather(-1, idx)
    invalid = (idx >= end_col) if end_col is not None else None
    idx = idx.to(indices_type)
    if idx.shape[-1] < k:  # short row: values pad with -inf, indices are out of range
        pad = k - idx.shape[-1]
        vals = torch.cat([vals, vals.new_full((*rows, pad), value_oob_fill_value)], -1)
        idx = torch.cat([idx, idx.new_full((*rows, pad), n)], -1)
        if invalid is not None:
            invalid = torch.cat([invalid, invalid.new_ones((*rows, pad))], -1)
    if output_idx_offset is not None:
        idx = idx + output_idx_offset.reshape(*rows, 1).to(idx.dtype, copy=False)
    if invalid is not None:  # lanes past `end` (or short-row pad when end is given) -> oob
        idx = idx.masked_fill(invalid, oob)
    elif idx.shape[-1] > n:  # short row with end=None: pad lanes keep n (see test_topk_edges)
        idx = idx.masked_fill(idx >= n, oob)
    if output_idx is not None:
        output_idx.copy_(idx)
        idx = output_idx
    # T13V: upstream's contract is `-> tuple[Tensor | None, Tensor]` (npu_ops/deep_select.py:21) and
    # `return_value=False` only skips the *values*: index_attn.py:503 reads ``[1]`` off this call.
    return (vals if return_value else None), idx
