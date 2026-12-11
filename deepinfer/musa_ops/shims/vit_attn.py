# SPDX-License-Identifier: Apache-2.0
"""ViT varlen attention on MUSA (T12a), precedent: ``deepinfer/npu_ops/vit_attn.py``.

``vision_encoder/vit.py:13`` imports ``flash_attn.cute.interface._flash_attn_fwd``; flash-attn is
CUDA-only and never installed here, so ``patch_imports`` substitutes this module. The reference
below is the plain PyTorch definition of the op (per-segment, non-causal, full attention) and is
NOT a port of the Hopper kernel: expect tensor-core-class the FLOPs, not the latency.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _flash_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    **_unused: Any,
) -> tuple[torch.Tensor, None]:
    """Varlen attention over ``(total_q, heads, head_dim)`` tensors, mirroring the ViT call site.

    ``cu_seqlens_*`` hold cumulative segment ends (``[0, s1, s1 + s2, ...]``), as built by
    ``InputMetadataVL.vit_attn_cu_seqlens``. Returns ``(out, lse)`` with ``lse=None``, which the
    caller's ``out, *_ = ...`` accepts.
    """
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(q.shape[-1])
    heads, head_dim = q.shape[-2], q.shape[-1]
    if cu_seqlens_q is None:
        cu = torch.tensor([0, q.shape[0]], dtype=torch.int64, device=q.device)
    else:
        cu = torch.as_tensor(cu_seqlens_q, device=q.device, dtype=torch.int64)
    cu_k = cu if cu_seqlens_k is None else torch.as_tensor(cu_seqlens_k, device=q.device, dtype=torch.int64)
    out = torch.empty_like(q)
    starts = [int(s) for s in cu[:-1].tolist()]
    for i, start in enumerate(starts):
        end, end_k = int(cu[i + 1]), int(cu_k[i + 1])
        if end <= start:
            continue
        qs = q[start:end].transpose(0, 1).float()  # [heads, len_q, dim]
        ks = k[cu_k[i] : end_k].transpose(0, 1).float()
        vs = v[cu_k[i] : end_k].transpose(0, 1).float()
        scores = torch.matmul(qs, ks.transpose(-1, -2)) * scale
        if causal:
            len_q, len_k = end - start, end_k - int(cu_k[i])
            row = torch.arange(len_q, device=q.device).view(-1, 1) + (len_k - len_q)
            col = torch.arange(len_k, device=q.device).view(1, -1)
            scores = scores.masked_fill(col > row, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[start:end] = torch.matmul(probs, vs).transpose(0, 1).to(q.dtype)
    return out, None


__all__ = ["_flash_attn_fwd"]
