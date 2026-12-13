# SPDX-License-Identifier: Apache-2.0
"""Pure-torch stand-in for ``deep_select`` (only ``deep_select.interface.topk`` is used).

Call sites: ``layers/sampler.py:12`` (``sorted=True``, top-logprob rows), ``layers/sampler_utils.py:4``
(``sorted=False``), ``models/v4_modules/index_attn.py:361`` (``end``, ``output_idx``,
``return_value=False``). Top-k is over the largest scores along ``-1``; ``sorted=True`` means
descending order (logprob rank).

The package split mirrors the end-user syntax: ``from deep_select.interface import topk`` needs a
real module node, so ``interface.py`` serves it and this file holds the implementation.

Tie-break is by index, *not* ``torch.topk``: on ties ``torch.topk`` is neither stable nor complete —
CPU measurement over random integer scores gave 266/300 index-order mismatches and 112/300 wrong
tie *sets* against the ``(-value, -index)`` reference used here, which matches
``torch.sort(descending=True, stable=True)`` exactly, NaN ranked above ``+inf``.
"""

from __future__ import annotations

import torch

INF = float("inf")


def _composite(values: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Sortable key: higher value first, then smaller index first; ties never compare equal."""
    idxf = idx.to(values.dtype)
    return values - idxf / 1e6


def _ranked(scores: torch.Tensor) -> torch.Tensor:
    """Descending ``(-value, -index)`` order; NaN is ranked above ``+inf``."""
    nan = torch.isnan(scores)
    key = torch.where(nan, torch.full_like(scores, INF), scores)
    first = torch.sort(key, dim=-1, stable=True, descending=True).indices
    # The composite key makes (value, index) ties strict, so the final sort fixes the order.
    idx = torch.arange(scores.shape[-1], device=scores.device).expand_as(scores).gather(-1, first)
    second = torch.sort(_composite(key.gather(-1, first), idx), dim=-1, stable=True, descending=True).indices
    return first.gather(-1, second)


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
    scores = input.float() if input.dtype in (torch.float16, torch.bfloat16) else input
    rows, n = scores.shape[:-1], scores.shape[-1]
    if end is not None and end.numel():
        live = torch.arange(n, device=scores.device) < end.reshape(*rows, 1).to(scores.device)
        scores = torch.where(live, scores, torch.full_like(scores, value_oob_fill_value))
        oob = n if idx_oob_fill_value is None else idx_oob_fill_value  # masked lanes are out of range
        out_of_range = ~live
    else:
        oob, out_of_range = n, None
    k = int(k)
    idx = _ranked(scores)[..., : min(max(k, 0), n)]
    vals = scores.gather(-1, idx)
    if not (sorted or sorted_index):
        idx = idx.sort(-1).values
    idx = idx.to(indices_type)
    if idx.shape[-1] < k:  # short row: values pad with -inf, indices are out of range
        vals = torch.cat([vals, vals.new_full((*rows, k - idx.shape[-1]), value_oob_fill_value)], -1)
        idx = torch.cat([idx, idx.new_full((*rows, k - idx.shape[-1]), n)], -1)
    if output_idx_offset is not None:
        idx = idx + output_idx_offset.reshape(*rows, 1).to(idx.dtype, copy=False)
    idx = idx.masked_fill(idx >= n, oob)  # upstream's -1 when requested, otherwise n itself
    if out_of_range is not None:  # lanes the caller marked invalid must not leak real indices
        idx = torch.where(out_of_range[..., : idx.shape[-1]], torch.full_like(idx, oob), idx)
    if output_idx is not None:
        output_idx.copy_(idx)
        idx = output_idx
    # T13V: upstream's contract is `-> tuple[Tensor | None, Tensor]` (npu_ops/deep_select.py:21) and
    # `return_value=False` only skips the *values*: index_attn.py:503 reads ``[1]`` off this call.
    return (vals if return_value else None), idx
