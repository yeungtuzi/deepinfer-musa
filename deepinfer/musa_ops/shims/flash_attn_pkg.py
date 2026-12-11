# SPDX-License-Identifier: Apache-2.0
"""Namespace stand-in for ``flash_attn`` / ``flash_attn.cute`` on MUSA (T12a).

Only ``flash_attn.cute.interface._flash_attn_fwd`` is reached by the inference graph
(``vision_encoder/vit.py:13``); ``_flash_attn_fwd`` itself is registered separately from
``shims.vit_attn``. Nothing else in this package is implemented.
"""

from __future__ import annotations

__all__: list[str] = []
