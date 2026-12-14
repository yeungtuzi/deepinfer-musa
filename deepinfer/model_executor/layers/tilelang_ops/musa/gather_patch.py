"""Route the ZOS gather entries to MUSA host implementations (T13Y / T13Z; see ``spec_ops``).

``gather_input_ids_zos_tl`` cannot exist on this build: device writes launched from a factory closure are
dropped (``docs/musa/T13Y_SPEC_OPS.md`` §4, ``probe/t13y_gather5.py``).  ``gather_engram_tokens_zos`` has the
same writer shape and the same interface-to-``*_tl`` routing (T13Z gate run 1), so it is routed here too.  The
interface module calls the ``*_tl`` factory, so the patch rewrites *that module's* entry once, when the MUSA
backend is imported.  Only the symbol is replaced, no upstream source is touched.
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


def _engram_entry(
    win_compressed: Any,
    curr_fresh: Any,
    prev_sampled_token_ids: Any,
    prev_predict_token_ids: Any,
    prev_num_accepted_tokens: Any,
    remap: Any,
    lookup_table: Any,
    seqlens_q: Any,
    cu_seqlens_q: Any,
    out_ngram_token_ids: Any,
    *,
    max_seqlen_q: int | None = None,
    max_ngram_size: int | None = None,
    engram_compressed_pad_token: int = 0,
    image_sentinel: int = -1,
) -> None:
    from deepinfer.model_executor.layers.tilelang_ops.musa.spec_ops import gather_engram_tokens_zos_host

    gather_engram_tokens_zos_host(
        win_compressed,
        curr_fresh,
        prev_sampled_token_ids,
        prev_predict_token_ids,
        prev_num_accepted_tokens,
        remap,
        lookup_table,
        seqlens_q,
        cu_seqlens_q,
        out_ngram_token_ids,
        max_ngram_size=int(max_ngram_size),
        engram_compressed_pad_token=int(engram_compressed_pad_token),
        image_sentinel=int(image_sentinel),
    )


def _route(iface_name: str, attr_factory: str, attr: str, entry: Any) -> bool:
    """Replace ``<iface_name>.<attr>`` when it is still the pristine interface body.  Idempotent.

    The factory symbol (``attr_factory``) lives in ``ops``, which is still initialising when this runs: the
    registry is filled *before* ``apply_patches()``, so the attribute only exists if this backend provides it.
    """
    try:
        from deepinfer.model_executor.layers.tilelang_ops import ops as ops_mod

        iface = __import__(f"deepinfer.model_executor.layers.tilelang_ops.{iface_name}", fromlist=[attr])
    except Exception:  # pragma: no cover - the interface module always exists in a real install
        return False
    if not hasattr(ops_mod, attr_factory):  # backend does not provide the kernel: leave the entry alone
        return False
    current = getattr(getattr(iface, attr, None), "__module__", "")
    if current.endswith(iface_name):  # still the pristine interface body
        setattr(iface, attr, entry)
        return True
    return False  # already routed (or replaced by something else): nothing to do


def install() -> bool:
    """Point the interface *entries* at the host implementations.  Idempotent; returns whether any applied.

    Call this from ``install_backend_patches()`` (registered with ``ops.register_patch``), not from the backend
    package ``__init__``: ``ops`` imports the backend modules *before* ``apply_patches()`` runs, and an interface
    module imported in that window keeps the pristine body it bound at import time.
    """
    ids = _route("gather_input_ids_zos", "gather_input_ids_zos_tl", "gather_input_ids_zos", _entry)
    engram = _route("gather_engram_tokens_zos", "gather_engram_tokens_zos_tl", "gather_engram_tokens_zos",
                    _engram_entry)
    if ids or engram:
        print("[musa gather_patch] routed interface entry to host implementation", flush=True)
    return ids or engram
