"""Route interface entries that the device path cannot serve to MUSA host implementations.

Three entries land here; the reason differs and is stated per entry (T14C):

* ``gather_input_ids_zos`` / ``gather_engram_tokens_zos``: the kernels had **no** MUSA implementation, only a
  raising ``*_tl`` slot.  T13Y §4.1 read the missing output as "a device write issued inside a factory closure
  is dropped"; T14A measured every closure-write form and found no loss (16/16 landed,
  ``docs/musa/T14A_CLOSURE_WRITE.md`` §1-§2), so the routing is "supply the missing implementation".
* ``get_accept_result``: a device body exists but its two bool outputs collapse to the first packed row once a
  request has two or more rows (``probe/t14c_accept_op.py``), so the entry is routed to the host body.

The interface module calls the ``*_tl`` factory, so the patch rewrites *that module's* entry once, when the
MUSA backend is imported.  Only the symbol is replaced, no upstream source is touched.
"""

from typing import Any

import torch  # noqa: F401  (kept for callers that pass device tensors; re-exported by the backend)

_ROUTED: dict[str, Any] = {}  # interface attribute -> object this module installed (idempotence marker)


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
    max_seqlen_q: int,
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
        max_seqlen_q=int(max_seqlen_q),  # the caller's value, as the kernel uses it (T14C §3)
        max_ngram_size=int(max_ngram_size),
        engram_compressed_pad_token=int(engram_compressed_pad_token),
        image_sentinel=int(image_sentinel),
    )


def _accept_entry(
    raw_accept: Any,
    golden: Any,
    draft_token_ids_pool: Any,
    read_rows: Any,
    candidate_token_ids: Any,
    is_verify: Any,
    ftp: Any,
    row_to_req: Any,
    token_ids_out: Any,
    accept_out: Any,
    is_final_out: Any,
) -> None:
    """Body behind ``sampler.get_accept_result`` (same signature as the interface's own body).

    ``has_golden`` is read off the arguments: with no golden tokens the interface passes
    ``candidate_token_ids`` in that slot (``sampler.py:285``), which this entry maps to ``has_golden=False``.
    """
    from deepinfer.model_executor.layers.tilelang_ops.musa.spec_ops import get_accept_result_host

    get_accept_result_host(raw_accept, golden, draft_token_ids_pool, read_rows, candidate_token_ids, is_verify,
                           ftp, row_to_req, token_ids_out, accept_out, is_final_out,
                           has_golden=golden is not candidate_token_ids)


class _AcceptKernel:
    """Full-body stand-in for ``sampler.get_accept_result``.

    ``sampler.py:474`` calls it with the eight verification arguments and expects the three tensors back,
    i.e. the interface's own signature (``tilelang_ops/sampler.py:251``), which allocates the outputs and
    runs ``ops.get_accept_result_tl(has_golden)(...)`` internally. Mirroring the kernel-factory shape instead
    (``kernel(has_golden)(*args)``) raises ``TypeError: takes 2 positional arguments but 9 were given`` on the
    first decode step (T14D gate, 2026-12-14). ``has_golden`` is derived exactly as the interface derives it.
    """

    def __call__(self, raw_accept, golden, draft_token_ids_pool, read_rows, candidate_token_ids,
                 is_verify, ftp, row_to_req):
        accept = torch.empty_like(raw_accept)
        is_final = torch.empty_like(raw_accept)
        token_ids = torch.empty_like(candidate_token_ids)
        _accept_entry(raw_accept, golden, draft_token_ids_pool, read_rows, candidate_token_ids, is_verify,
                      ftp, row_to_req, token_ids, accept, is_final)
        return token_ids, accept, is_final


def _route(iface_name: str, attr_factory: str, attr: str, entry: Any) -> bool:
    """Replace ``<iface_name>.<attr>`` when it is still the pristine interface body.  Idempotent.

    ``ops``' factory symbol (``attr_factory``) is only used as the "this backend provides the kernel" witness;
    it is *not* rebound, because ``ops`` asserts at import time that its symbols are the backend's own.
    """
    try:
        from deepinfer.model_executor.layers.tilelang_ops import ops as ops_mod

        iface = __import__(f"deepinfer.model_executor.layers.tilelang_ops.{iface_name}", fromlist=[attr])
    except Exception:  # pragma: no cover - the interface module always exists in a real install
        return False
    if not hasattr(ops_mod, attr_factory):  # backend does not provide the kernel: leave the entry alone
        return False
    if getattr(iface, attr, None) is _ROUTED.get(attr):
        return True  # routed already (``install`` may run again after ops reloads the interfaces)
    current = getattr(getattr(iface, attr, None), "__module__", "")
    if current.endswith(iface_name):  # still the pristine interface body
        setattr(iface, attr, entry)
        _ROUTED[attr] = entry
        return True
    return False  # replaced by something else: nothing to do


def install() -> bool:
    """Point the interface *entries* at the host implementations.  Idempotent; returns whether any applied.

    Call this from ``apply_patches()`` (T14C: registered with ``ops.register_patch`` in ``musa/__init__``),
    not from ``ops``' own module body and not from the backend package ``__init__``: ``ops`` imports the
    backend modules *before* ``apply_patches()`` runs, and an interface module imported in that window keeps
    the pristine body it bound at import time.  ``ops``' own registry pass also skips a routed name, so the
    routing survives ``apply_patches``.
    """
    ids = _route("gather_input_ids_zos", "gather_input_ids_zos_tl", "gather_input_ids_zos", _entry)
    engram = _route("gather_engram_tokens_zos", "gather_engram_tokens_zos_tl", "gather_engram_tokens_zos",
                    _engram_entry)
    # ``sampler.get_accept_result`` resolves ``ops.get_accept_result_tl(has_golden)`` and then calls the
    # *factory's result*, so its entry must be the kernel lookalike rather than a bare body.
    accept = _route("sampler", "get_accept_result_tl", "get_accept_result", _AcceptKernel())
    if ids or engram or accept:
        print("[musa gather_patch] routed interface entry to host implementation", flush=True)
    return ids or engram or accept
