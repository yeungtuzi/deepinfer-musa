"""Route ``gather_input_ids_zos`` to the MUSA host implementation (T13Y; see ``spec_ops``).

``gather_input_ids_zos_tl`` cannot exist on this build: device writes launched from a factory closure are
dropped (``docs/musa/T13Y_SPEC_OPS.md`` §4, ``probe/t13y_gather5.py``).  The interface module calls the ``*_tl``
factory, so the patch rewrites *that module's* kernel lookup once, when the MUSA backend is imported.  Only the
symbol is replaced, no upstream source is touched.
"""

from typing import Any

import torch  # noqa: F401  (kept for callers that pass device tensors; re-exported by the backend)


def _factory(_max_seqlen_q: int):
    def _launch(*args):
        from deepinfer.model_executor.layers.tilelang_ops.musa.spec_ops import gather_input_ids_zos_host

        gather_input_ids_zos_host(*args)

    return _launch


def _entry(
    fresh_tokens: Any,
    prev_sampled_token_ids: Any,
    prev_predict_token_ids: Any,
    remap: Any,
    seqlens_q: Any,
    cu_seqlens_q: Any,
    out_input_ids: Any,
    *,
    max_seqlen_q: int | None = None,
) -> None:
    del max_seqlen_q  # the implementation reads the widths from the tensors
    from deepinfer.model_executor.layers.tilelang_ops.musa.spec_ops import gather_input_ids_zos_host

    gather_input_ids_zos_host(fresh_tokens, prev_sampled_token_ids, prev_predict_token_ids, remap, seqlens_q,
                              cu_seqlens_q, out_input_ids)


def install() -> bool:
    """Point the interface *entry* at the host implementation.  Idempotent; returns whether it applied."""
    try:
        from deepinfer.model_executor.layers.tilelang_ops import gather_input_ids_zos as iface
    except Exception:  # pragma: no cover - the interface module always exists in a real install
        return False
    current = getattr(iface.gather_input_ids_zos, "__module__", "")
    if current.endswith("gather_input_ids_zos"):  # still the pristine interface body
        iface.gather_input_ids_zos = _entry
        return True
    return False  # already routed (or replaced by something else): nothing to do
