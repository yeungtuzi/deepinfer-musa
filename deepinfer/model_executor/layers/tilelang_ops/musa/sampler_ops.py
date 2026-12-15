"""MUSA sampler verification ops (T13X): ``prepare_verification_metadata_tl``,
``finalize_verification_tl`` and ``expand_sampling_params_tl``.

Contract = ``cuda/sampler.py`` (factory args / kernel argument order: ``expand_sampling_params_tl:49`` with
kernel ``:59-71`` returning at ``:59``; ``prepare_verification_metadata_tl:16`` with kernel ``:23-43``;
``finalize_verification_tl:288`` with kernel ``:308-349``). Both are in-place kernels returning ``None``, so the factories
raise no shape checks of their own: they only translate the compile-time arguments into the
``_ref`` call and return a callable with the CUDA kernel's positional signature.

Both reuse the pure-torch references in ``tilelang_ops/sampler.py``
(``prepare_verification_metadata_ref:13``, ``finalize_verification_ref:321``) instead of
re-deriving the algorithm; the refs run in the main graph on MUSA (only §2.15 dtype/view
pitfalls are mitigated below).

Known divergences from the CUDA kernel, all unreachable through the public entries
(``sampler.py:28`` / ``:403``), which is where these ops are only ever reached from:

* ``finalize_verification_ref`` intersects ``emitted_stop_token`` with ``is_final``
  (``sampler.py:373-377``), whereas the kernel sets it from the final row only (``cuda/sampler.py:379-387``).
  A live request has exactly one ``is_final`` row (first rejected or fresh row, ``sampler.py:249``),
  so the two agree except when several rows are flagged final.
* The kernel drops an accepted row whose step reaches ``num_steps`` from
  ``num_generated_tokens`` (``cuda/sampler.py:366-367``); the ref clamps the step instead
  (``sampler.py:352-357``). ``step <= num_steps`` holds for every row of a request because
  ``seqlen_q <= num_steps + 1`` (``layers/sampler.py:433`` passes ``max_MTP_value``).
* The ref indexes the confidence pool with ``mtp_info_read_rows`` unclamped (``sampler.py:382``),
  so rows of the absent-confidence stubs are never read.
"""

from typing import Any

import torch

from deepinfer.model_executor.sampling_inputs import LogitsTransformInputs, SamplingKernelInputs
from deepinfer.model_executor.layers.tilelang_ops.common import DRAFT_POS_HASH_MUL
from deepinfer.model_executor.layers.tilelang_ops.sampler import (
    FinalizedVerification,
    finalize_verification_ref,
    prepare_verification_metadata_ref,
)


def _int32(x: torch.Tensor) -> torch.Tensor:
    """int32 copy for int64/ftp dtypes so no gather runs on a wide index (device int64 gather is slow here)."""
    return x if x.dtype == torch.int32 else x.to(torch.int32)


def expand_sampling_params_tl() -> Any:
    """Factory for the per-row sampling-parameter expansion (``cuda/sampler.py:49``)."""

    @torch.compiler.disable
    def _run(
        temperatures: torch.Tensor,
        top_ps: torch.Tensor,
        top_ks: torch.Tensor,
        sample_positions: torch.Tensor,
        seq_seeds: torch.Tensor,
        row_to_req: torch.Tensor,
        local_step: torch.Tensor,
        temperatures_q: torch.Tensor,
        top_ps_q: torch.Tensor,
        top_ks_q: torch.Tensor,
        sample_positions_q: torch.Tensor,
        seq_seeds_q: torch.Tensor,
    ) -> None:
        from deepinfer.musa_ops.kernels.mp31_gemm_musa import expand_sampling_params_musa

        if expand_sampling_params_musa(
            temperatures,
            top_ps,
            top_ks,
            sample_positions,
            seq_seeds,
            row_to_req,
            local_step,
            temperatures_q,
            top_ps_q,
            top_ks_q,
            sample_positions_q,
            seq_seeds_q,
            DRAFT_POS_HASH_MUL,
        ):
            return
        # CUDA kernel (:59-71): one gather per field, seeded by ``row_to_req``; the sample position
        # additionally folds in ``local_step * DRAFT_POS_HASH_MUL`` (``common.py``).
        req = row_to_req.long()
        _write(temperatures_q, temperatures.index_select(0, req))
        _write(top_ps_q, top_ps.index_select(0, req))
        _write(top_ks_q, top_ks.index_select(0, req))
        _write(sample_positions_q, sample_positions.index_select(0, req) + local_step * DRAFT_POS_HASH_MUL)
        # No uint64 gather on this build ("IndexMusa not implemented for 'UInt64'"): gather the int64 bit
        # pattern and view back, the form ``sampler.py:64`` already uses for the same field.
        _write(seq_seeds_q, seq_seeds.view(torch.int64).index_select(0, req).view(torch.uint64))

    return _run


def prepare_verification_metadata_tl(num_steps: int) -> Any:
    """Factory for the packed-row metadata kernel (``cuda/sampler.py:16``); ``num_steps`` is unused upstream."""
    del num_steps  # like the CUDA factory (:17), the step bound does not reach the kernel

    @torch.compiler.disable  # the ref does host-visible indexing; keep it out of any enclosing fusion
    def _run(
        ftp: torch.Tensor,
        seqlen_q: torch.Tensor,
        row_to_req: torch.Tensor,
        local_step: torch.Tensor,
        is_verify: torch.Tensor,
    ) -> None:
        from deepinfer.musa_ops.kernels.mp31_gemm_musa import prepare_verification_metadata_musa

        if prepare_verification_metadata_musa(ftp, seqlen_q, row_to_req, local_step, is_verify):
            return
        row_to_req_ref, local_step_ref, is_verify_ref = prepare_verification_metadata_ref(
            _int32(ftp),
            _int32(seqlen_q),
            row_to_req.shape[0],
        )
        # In-place writes keep the caller's buffers and dtypes (CUDA kernel semantics).
        row_to_req.copy_(row_to_req_ref)
        local_step.copy_(local_step_ref)
        is_verify.copy_(is_verify_ref)

    return _run


def _write(dst: torch.Tensor, src: torch.Tensor) -> None:
    """In-place ``dst[:] = src`` with an explicit size check.

    This build mis-broadcasts ``copy_`` between non-contiguous tensors whose trailing slack is not a
    multiple of their own row width (``view(q, 3)[:, :2].copy_(zeros(q, 2))`` raises "expanded size (2) must
    match (3)" with equal leading sizes). The check turns such a mis-broadcast into a clear error instead
    of a mutated view, and a strided destination is written flat (``reshape(-1)``) against a contiguous
    source, the only form ``probe/t13x_order.py`` shows to hold for this build.
    """
    flat = dst.reshape(-1)  # 1-D view of the destination storage, row stride dropped
    if flat.numel() != src.numel():
        raise ValueError(f"cannot write {src.numel()} ref slots into a {flat.numel()}-slot output")
    if dst.is_contiguous():
        dst.copy_(src.to(dst.dtype))
        return
    # A strided destination is written through a same-shape contiguous staging buffer and one ``copy_`` onto
    # the destination view (the form ``probe/t13x_order.py`` shows to be correct for this build).
    flat.copy_(src.to(dst.dtype).reshape(-1).contiguous())


# ``cuda/sampler.py:308-349``: the 15 input buffers, then the 15 outputs. The test module attaches these
# names to ``finalize_verification_tl`` so the payload is built by name instead of by position.
_FINALIZE_INPUTS = (
    "effective_accept",
    "is_final",
    "effective_token_ids",
    "token_logprobs",
    "sum_smaller_probs",
    "top_logprobs",
    "top_token_ids",
    "ftp",
    "seqlen_q",
    "row_to_req",
    "is_verify",
    "accept_probs",
    "confidence_pool",
    "mtp_info_read_rows",
    "stop_token_ids",
)
_FINALIZE_OUTPUTS = (
    "last_valid_offset",
    "num_generated_tokens",
    "num_verified_tokens",
    "batch_confidence_error",
    "emitted_stop_token",
    "sampled_token_ids",
    "sampled_token_logprobs",
    "sampled_sum_smaller_probs",
    "sampled_top_logprobs",
    "sampled_top_token_ids",
    "verified_token_ids",
    "verified_token_logprobs",
    "verified_sum_smaller_probs",
    "verified_top_logprobs",
    "verified_top_token_ids",
)


@torch.compiler.disable
def _ref_call(has_sum_smaller_probs: bool, has_confidence: bool, num_steps: int, args: tuple[Any, ...]) -> None:
    """Call ``finalize_verification_ref`` with the kernel's positional payload and copy the result into the outputs."""
    (
        effective_accept,
        is_final,
        effective_token_ids,
        token_logprobs,
        sum_smaller_probs,
        top_logprobs,
        top_token_ids,
        ftp,
        seqlen_q,
        row_to_req,
        is_verify,
        accept_probs,
        confidence_pool,
        mtp_info_read_rows,
        stop_token_ids,
        last_valid_offset,
        num_generated_tokens,
        num_verified_tokens,
        batch_confidence_error,
        emitted_stop_token,
        sampled_token_ids,
        sampled_token_logprobs,
        sampled_sum_smaller_probs,
        sampled_top_logprobs,
        sampled_top_token_ids,
        verified_token_ids,
        verified_token_logprobs,
        verified_sum_smaller_probs,
        verified_top_logprobs,
        verified_top_token_ids,
    ) = args
    # Absent payloads arrive as live buffers on the CUDA path (``sampler.py:503-513``): a zero-width
    # top-k tensor when top-k is off, and ``token_logprobs`` / ``effective_token_ids`` stand-ins
    # otherwise. The ref takes ``None`` for those, keyed by exactly the two factory flags.
    topk_n = top_logprobs.shape[-1]  # top-k presence is width-based, not a factory flag
    # ``topk_n == 0`` disables top-k work on the CUDA path (``sampler.py:499``); it cannot be inferred from
    # ``shape[-1]`` here because this build mis-reads the width of a zero-width view (``empty(q, 0)`` reports ``q``).
    topk_on = topk_n > 0 and top_logprobs.numel() > 0

    from deepinfer.musa_ops.kernels.mp31_gemm_musa import finalize_verification_musa

    if finalize_verification_musa(
        has_sum_smaller_probs,
        has_confidence,
        num_steps,
        int(stop_token_ids.shape[1]) if stop_token_ids is not None else 0,
        effective_accept,
        is_final,
        effective_token_ids,
        token_logprobs,
        sum_smaller_probs if has_sum_smaller_probs else None,
        top_logprobs if topk_on else None,
        top_token_ids if topk_on else None,
        ftp,
        seqlen_q,
        row_to_req,
        is_verify,
        accept_probs if has_confidence else None,
        confidence_pool if has_confidence else None,
        mtp_info_read_rows if has_confidence else None,
        stop_token_ids if has_confidence else None,
        last_valid_offset,
        num_generated_tokens,
        num_verified_tokens,
        batch_confidence_error,
        emitted_stop_token if has_confidence else None,
        sampled_token_ids,
        sampled_token_logprobs,
        sampled_sum_smaller_probs if has_sum_smaller_probs else None,
        sampled_top_logprobs if topk_on else None,
        sampled_top_token_ids if topk_on else None,
        verified_token_ids,
        verified_token_logprobs,
        verified_sum_smaller_probs if has_sum_smaller_probs else None,
        verified_top_logprobs if topk_on else None,
        verified_top_token_ids if topk_on else None,
    ):
        return
    out: FinalizedVerification = finalize_verification_ref(
        effective_accept,
        is_final,
        effective_token_ids,
        token_logprobs,
        sum_smaller_probs if has_sum_smaller_probs else None,
        top_logprobs if topk_on else None,
        top_token_ids if topk_on else None,
        ftp,
        seqlen_q,
        row_to_req,
        is_verify,
        num_steps,
        accept_probs if has_confidence else None,
        confidence_pool if has_confidence else None,
        mtp_info_read_rows if has_confidence else None,
        stop_token_ids if has_confidence else None,
    )
    _write(last_valid_offset, out.last_valid_offset)
    _write(num_generated_tokens, out.num_generated_tokens)
    _write(num_verified_tokens, out.num_verified_tokens)
    batch_confidence_error[0].copy_(out.batch_confidence_error.to(batch_confidence_error.dtype))
    if has_confidence:
        _write(emitted_stop_token, out.emitted_stop_token)
    _write(sampled_token_ids, out.sampled_token_ids)
    _write(sampled_token_logprobs, out.sampled_token_logprobs)
    if has_sum_smaller_probs:
        _write(sampled_sum_smaller_probs, out.sampled_sum_smaller_probs)
    if topk_on:
        _write(sampled_top_logprobs, out.sampled_top_logprobs)
        _write(sampled_top_token_ids, out.sampled_top_token_ids)
    _write(verified_token_ids, out.verified_token_ids)
    _write(verified_token_logprobs, out.verified_token_logprobs)
    if has_sum_smaller_probs:
        _write(verified_sum_smaller_probs, out.verified_sum_smaller_probs)
    if topk_on:
        _write(verified_top_logprobs, out.verified_top_logprobs)
        _write(verified_top_token_ids, out.verified_top_token_ids)


def finalize_verification_tl(
    has_sum_smaller_probs: bool,
    has_confidence: bool,
    num_steps: int,
    num_stop_tokens: int,
) -> Any:
    """Factory for the finalize kernel (``cuda/sampler.py:288``); the flags select the payload variants."""
    assert num_steps > 0, "finalize_verification_tl needs num_steps > 0"

    def _run(*args: Any) -> None:
        assert len(args) == len(_FINALIZE_INPUTS) + len(_FINALIZE_OUTPUTS), (
            f"finalize_verification_tl expects {len(_FINALIZE_INPUTS) + len(_FINALIZE_OUTPUTS)} buffers, "
            f"got {len(args)}"
        )
        _ref_call(has_sum_smaller_probs, has_confidence, num_steps, args)

    _run.input_names = _FINALIZE_INPUTS
    _run.output_names = _FINALIZE_OUTPUTS
    return _run
