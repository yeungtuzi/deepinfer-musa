"""MUSA pure-PyTorch implementations of the remaining speculative/sampling kernels (T13Y).

Every factory keeps the CUDA contract (factory arguments, kernel positional order, in-place
writes) from ``cuda/sampler.py`` / ``cuda/state_cache.py`` / ``cuda/structure_output.py`` /
``cuda/schedule_mtp_varlen.py`` / ``cuda/sum_smaller_probs.py`` / ``cuda/store_mtp_info.py`` /
``cuda/outlier_detection.py``. The math is the interface module's ``_ref`` where one exists
(``random_sampling_ref:random_sampling.py:70``,
``compute_seqlens_q_by_confidence_rates_ref:schedule_mtp_varlen.py:35``,
``select_state_slice_ref:state_cache.py:16``, ``load_state_to_cache_ref:state_cache.py:40``,
``apply_token_bitmask_by_step_inplace_ref:structure_output.py:40``,
``store_mtp_info_ref:store_mtp_info.py:76``, ``sum_smaller_probs_ref:sum_smaller_probs.py:24``).

Divergences from the CUDA kernels, none of which is reachable through the public entries:

* ``random_sampling_ref`` hashes ``(seq_seeds, 3 * sample_positions + case)`` to one uniform and inverts
  the fp64 CDF once, whereas the kernel draws from the Philox stream and uses two fixed-point passes
  (``cuda/random_sampling.py:207``). Both are deterministic in the same three inputs, never sample a
  zero-probability column, and agree in distribution (``random_sampling.py:70-88``).
* ``sum_smaller_probs_ref`` compares in fp32 where the kernel accumulates fp32 exponentials (tie
  handling identical: ``logprobs == pivot and col <= sample``).
* ``detect_outlier_and_abort_tl`` has no asynchronous device assertion on this build; the same NaN /
  ``|x| >= max_abs`` test is evaluated on the host and raised as ``RuntimeError`` with the kernel's
  diagnostic text (``cuda/outlier_detection.py:31-37``).
"""

import importlib
from typing import Any

import torch

# The ``_ref`` helpers are imported *inside* each factory: every interface module imports ``ops`` at load
# time, so a module-level import here closes a cycle (``ops`` -> ``musa.spec_ops`` -> interface -> ``ops``).

_BITS_PER_BLOCK = 32
_I64_GOLDEN = 0x9E3779B97F4A7C15 - (1 << 64)  # splitmix64 step as int64, shared with ``random_sampling_ref``


def _int64(x: torch.Tensor) -> torch.Tensor:
    """int64 index form: the only indexing dtype this build resolves correctly (``AGENTS.md`` §2.15)."""
    return x if x.dtype == torch.int64 else x.to(torch.int64)


def _host_list(x: torch.Tensor, n: int | None = None) -> list:
    """Values as a flat Python list of ``n`` ints, read *element by element*.

    Vectorised host conversions are unusable for index data on this build: ``.tolist()`` (device or after
    ``.cpu()``) on a view returns a single row, and bulk copies land in the wrong order (``AGENTS.md`` §2.15).
    A scalar device read per element is exact; the call sites here are per-request/per-token anyway.
    """
    flat = x.reshape(-1)
    return [int(flat[i]) for i in range(int(flat.numel()) if n is None else n)]


def _ref_call(module: str, name: str, *args: Any, **kwargs: Any) -> Any:
    """Call ``tilelang_ops.<module>.<name>`` at call time (no import cycle; see the import note)."""
    mod = importlib.import_module(f"deepinfer.model_executor.layers.tilelang_ops.{module}")
    return getattr(mod, name)(*args, **kwargs)


def _i32(x: torch.Tensor) -> torch.Tensor:
    """int32 copy: bool ``to(long)`` returns the wrong values on this build (see module notes)."""
    return x if x.dtype == torch.int32 else x.to(torch.int32)


def _write(dst: torch.Tensor, src: torch.Tensor) -> None:
    """``dst[:] = src`` through a flat view (a strided ``copy_`` mis-broadcasts on this build, T13X)."""
    flat = dst.reshape(-1)
    if flat.numel() != src.numel():
        raise ValueError(f"cannot write {src.numel()} ref slots into a {flat.numel()}-slot output")
    flat.copy_(src.to(dst.dtype).reshape(-1).contiguous())


@torch.compiler.disable  # refs do allocating indexing; keep them out of any enclosing fusion
def remap_draft_topk_tl(force_topk: int, vocab_size: int) -> Any:
    """Factory for ``cuda/sampler.py:155`` (dense scatter + gather; probe/t13x_remap_probe.py)."""
    del force_topk

    def _run(
        draft_topk_index: torch.Tensor,
        draft_topk_logprobs: torch.Tensor,
        draft_token_ids_pool: torch.Tensor,
        target_topk_index: torch.Tensor,
        read_rows: torch.Tensor,
        aligned_logprobs: torch.Tensor,
        draft_local_ids: torch.Tensor,
        identity_rows: torch.Tensor,
    ) -> None:
        # Same dense scatter + gather as ``sampler.py:227``, inlined (a ``*_ref`` is a pytest module: importing
        # one under pytest binds it to the *test's* globals).
        rows = _int64(read_rows)
        draft_ids = draft_token_ids_pool.index_select(0, rows)
        dense = torch.full((target_topk_index.shape[0], vocab_size), float("-inf"), dtype=torch.float32,
                           device=target_topk_index.device)
        dense.scatter_(1, _int64(draft_topk_index.index_select(0, rows)),
                       draft_topk_logprobs.index_select(0, rows))
        aligned = dense.gather(1, _int64(target_topk_index))
        match = draft_ids.unsqueeze(1) == target_topk_index
        local_ids = torch.where(match.any(1), match.to(torch.uint8).argmax(1), -1).to(torch.int32)
        identity = torch.arange(target_topk_index.shape[0], dtype=torch.int32, device=target_topk_index.device)
        _write(aligned_logprobs, aligned)
        _write(draft_local_ids, local_ids)
        _write(identity_rows, identity)

    return _run


@torch.compiler.disable
def get_accept_result_tl(has_golden: bool) -> Any:
    """Factory for ``cuda/sampler.py:228`` (kernel logic ``:248-276``).

    Not routed through ``get_accept_result_ref``: that ref's expression order
    (``torch.where(use_golden, golden == draft, accept)``, ``prefix[:-1] == partner``) returns the wrong
    tensor on this build — device ``&``/``==``/``where`` on boolean operands can resolve to their first
    operand (``spec_ops`` module notes). The prefix-scan form below keeps the same arithmetic and leaves
    every mask a *non-negative integer* count (or the ``-1`` golden sentinel), which compares exactly here.
    """

    def _run(
        raw_accept: torch.Tensor,
        golden: torch.Tensor,
        draft_token_ids_pool: torch.Tensor,
        read_rows: torch.Tensor,
        candidate_token_ids: torch.Tensor,
        is_verify: torch.Tensor,
        ftp: torch.Tensor,
        row_to_req: torch.Tensor,
        token_ids_out: torch.Tensor,
        accept_out: torch.Tensor,
        is_final_out: torch.Tensor,
    ) -> None:
        # ``bool -> int8 -> int64``: bool ``to(long)`` and device ``&``/``where`` on bool operands both
        # return their first operand on this build (module notes).
        draft_ids = _i32(draft_token_ids_pool.index_select(0, _int64(read_rows)))
        # bool -> int32 via ``| 0``: exact here, unlike ``.to(int32)``/``copy_`` from a bool buffer, which hand
        # back the first element for some operands (module notes).
        accept = raw_accept | 0
        if has_golden:
            golden_l = _i32(golden).clone()
            forced = (golden_l + 1).clamp(0, 1)  # 0 <=> golden == -1 ("leave this row alone")
            accept = forced * (golden_l == draft_ids).long() + (1 - forced) * accept
            token = torch.where(golden_l >= 0, golden_l, _i32(candidate_token_ids).clone())
        else:
            token = _i32(candidate_token_ids).clone()
        verify = is_verify | 0
        blocked = 1 - verify * accept
        prefix = torch.cat([torch.zeros(1, dtype=torch.int64, device=ftp.device), blocked.cumsum(0)])
        partner = torch.nn.functional.embedding(row_to_req.long(), ftp.long().unsqueeze(1)).flatten().long()
        alive = (prefix[:-1] == partner).long()
        # Materialize every mask to a fresh contiguous tensor before use: a *view* into a bool buffer makes
        # ``.to(int32)`` expose just its first element, and chained reads of an un-materialized buffer look
        # like stale/aliased memory (module notes).
        _write(token_ids_out, token.to(torch.int32))
        _write(accept_out, alive * verify * accept)  # int 0/1 written into a bool buffer
        _write(is_final_out, alive * blocked)

    return _run


@torch.compiler.disable
def map_lookup_tl(force_topk: int, mode: str = "by_key", value_dtype: torch.dtype = torch.float32) -> Any:
    """Factory for ``cuda/sampler.py:94``; ``out`` is ``[rows, 1]`` and written in place."""
    del force_topk, value_dtype

    def _run(key: torch.Tensor | None, value: torch.Tensor, query: torch.Tensor, out: torch.Tensor) -> None:
        q = _int64(query)
        if mode == "by_index":
            inb = (q >= 0) & (q < value.shape[1])
            got = value.gather(1, q.clamp(0, value.shape[1] - 1))
        else:
            eq = _int64(key) == q  # [rows, width], one match per row: fold it one column at a time
            inb = eq.any(1, keepdim=True)
            got = torch.full((eq.shape[0], 1), float("-inf"), dtype=value.dtype, device=value.device)
            for j in range(eq.shape[1]):
                got = torch.where(eq[:, j:j + 1], value[:, j:j + 1], got)
        oob = float("-inf") if value.dtype.is_floating_point else -1  # cuda/sampler.py:102
        _write(out, torch.where(inb, got, torch.full_like(got, oob)))

    return _run


@torch.compiler.disable
def random_sampling_tl(vocab_size: int, is_nextn_predict: bool) -> Any:
    """Factory for ``cuda/random_sampling.py:207``."""
    del vocab_size

    def _run(
        probs: torch.Tensor,
        seq_seeds: torch.Tensor,
        sample_positions: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        # ``random_sampling_ref`` inverts a **fp64** CDF and this build's muDNN rejects DOUBLE
        # (``CumulativeImpl ... CumRun``, AGENTS.md §2.15); invert in fp32 instead. Only the last-moment
        # binary search of the column differs (fp32 vs fp64 mass), the uniform is the same 64-bit hash.
        hash_to_uniform = importlib.import_module(
            "deepinfer.model_executor.layers.tilelang_ops.random_sampling")._hash_to_uniform
        case = 1 if is_nextn_predict else 0
        seq = (sample_positions.to(torch.int64) * 3 + case) * _I64_GOLDEN
        combined = seq_seeds.to(torch.int64) + (seq ^ (seq * (1 << 13)))
        # ``_hash_to_uniform`` returns fp64 (its arithmetic needs it); only the comparison below is fp32.
        u = hash_to_uniform(combined).cpu().float().to(probs.device)  # [rows] in [0, 1)
        cdf = probs.cumsum(-1)  # [rows, vocab] fp32, never hands off to muDNN with DOUBLE
        # Row total from the same accumulated mass so ``u ~ 1`` still lands on the last non-zero column.
        target = (u * cdf.select(-1, -1)).unsqueeze(-1)
        hit = cdf.gt(target)  # [rows, vocab]; argmax on a bool/uint8 reduction is wrong on this build
        token = torch.where(hit, torch.arange(cdf.shape[1], device=probs.device), cdf.shape[1]).min(-1).values.int()
        _write(out, token)

    return _run


@torch.compiler.disable
def sum_smaller_probs_tl(vocab_size: int) -> Any:
    """Factory for ``cuda/sum_smaller_probs.py:10``."""
    del vocab_size

    def _run(logprobs: torch.Tensor, sample_results: torch.Tensor, output: torch.Tensor) -> None:
        _write(output, _ref_call("sum_smaller_probs", "sum_smaller_probs_ref", logprobs, sample_results))

    return _run


@torch.compiler.disable
def store_mtp_info_tl(nextn: int, vocab_size: int, has_index: bool, has_confidence: bool) -> Any:
    """Factory for ``cuda/store_mtp_info.py:11``; slot 0 keeps its padding contents (:51-62)."""
    del vocab_size

    def _run(
        write_slots: torch.Tensor,
        token_ids: torch.Tensor,
        logprobs: torch.Tensor,
        logprobs_index: torch.Tensor | None,
        confidence: torch.Tensor | None,
        token_ids_pool: torch.Tensor,
        logprobs_pool: torch.Tensor,
        logprobs_index_pool: torch.Tensor | None,
        confidence_pool: torch.Tensor | None,
    ) -> None:
        # Absent payloads arrive as live buffers (the CUDA kernel declares all four,
        # ``cuda/store_mtp_info.py:20-33``); ``store_mtp_info_ref`` skips them when the flag says so.
        assert token_ids.shape[1] == nextn
        _ref_call(
            "store_mtp_info", "store_mtp_info_ref", write_slots, token_ids, logprobs,
            logprobs_index if has_index else None, confidence if has_confidence else None, token_ids_pool,
            logprobs_pool, logprobs_index_pool if has_index else None, confidence_pool if has_confidence else None)

    return _run


@torch.compiler.disable
def select_state_slice_tl(
    block_size_kvstore: int, block_size_inference: int, num_layers: int, feature_dim: int
) -> Any:
    """Factory for ``cuda/state_cache.py:17``; ``select_state_slice_ref`` assumes the CUDA ring form."""
    del block_size_kvstore, block_size_inference, num_layers, feature_dim

    def _run(state_tensor: torch.Tensor, state_cache: torch.Tensor, last_hit_position: int) -> None:
        _ref_call("state_cache", "select_state_slice_ref", state_tensor, state_cache, last_hit_position)

    return _run


@torch.compiler.disable
def load_state_to_cache_tl(
    block_size_kvstore: int,
    block_size_inference: int,
    num_layers: int,
    feature_dim: int,
    vec: int | None = None,
    threads: int = 256,
) -> Any:
    """Factory for ``cuda/state_cache.py:83``; ``vec``/``threads`` only tile the CUDA kernel."""
    del block_size_kvstore, block_size_inference, num_layers, feature_dim, vec, threads

    def _run(state_tensor: torch.Tensor, state_cache: torch.Tensor, last_hit_position: int) -> None:
        _ref_call("state_cache", "load_state_to_cache_ref", state_tensor, state_cache, last_hit_position)

    return _run


@torch.compiler.disable
def apply_token_bitmask_by_step_inplace_tl(vocab_size: int, has_ftp: bool) -> Any:
    """Factory for ``cuda/structure_output.py:18``."""
    del vocab_size

    def _run(
        logits: torch.Tensor,
        bitmask: torch.Tensor,
        indices: torch.Tensor,
        ftp: torch.Tensor | None,
        step: int,
    ) -> None:
        _ref_call("structure_output", "apply_token_bitmask_by_step_inplace_ref", logits, bitmask, indices,
                  ftp if has_ftp else None, step)

    return _run


@torch.compiler.disable
def compute_seqlens_q_by_confidence_rates_tl(nextn: int) -> Any:
    """Factory for ``cuda/schedule_mtp_varlen.py:14``; ``cum_rates`` is the kernel's scratch buffer."""

    def _run(
        remap: torch.Tensor,
        prev_confidence_rates: torch.Tensor,
        cum_rates: torch.Tensor,
        seqlens_q: torch.Tensor,
        total_q: int | torch.Tensor,
    ) -> None:
        assert prev_confidence_rates.shape[1] == nextn
        _ref_call("schedule_mtp_varlen", "compute_seqlens_q_by_confidence_rates_ref", int(total_q), remap,
                  prev_confidence_rates, seqlens_q)

    return _run


@torch.compiler.disable
def detect_outlier_and_abort_tl(dtype: torch.dtype, max_abs: float) -> Any:
    """Factory for ``cuda/outlier_detection.py:8``; device assertion replaced by a host check."""

    def _run(flat_data: torch.Tensor, id_value: int) -> None:
        if flat_data.numel() == 0:
            return
        values = flat_data.to(torch.float32) if flat_data.dtype != dtype else flat_data.float()
        bad = torch.isnan(values) | (values <= -max_abs) | (values >= max_abs)
        if bool(bad.any()):
            offset = int(bad.to(torch.int32).argmax())
            raise RuntimeError(
                f"outlier detected: id={id_value}, value={float(values[offset]):.9g}, offset={offset}"
            )

    return _run


@torch.compiler.disable
def compute_seqlens_k_zos_tl(nextn: int) -> Any:
    """Factory for ``cuda/compute_seqlens_k_zos.py:14`` (ZOS seqlens_k correction, in place)."""

    def _run(
        seqlens_k: torch.Tensor,
        seqlens_q: torch.Tensor,
        remap: torch.Tensor,
        prev_num_accepted_tokens: torch.Tensor,
    ) -> None:
        sk = _i32(seqlens_k) + _i32(seqlens_q)
        prev = _int64(remap)
        fixed = sk - nextn + _i32(prev_num_accepted_tokens).index_select(0, prev.clamp(min=0))
        _write(seqlens_k, torch.where(prev >= 0, fixed, sk).to(torch.int32))

    return _run


def gather_input_ids_zos_host(
    fresh_tokens: torch.Tensor,
    prev_sampled_token_ids: torch.Tensor,
    prev_predict_token_ids: torch.Tensor,
    remap: torch.Tensor,
    seqlens_q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    out_input_ids: torch.Tensor,
) -> None:
    """MUSA ``gather_input_ids_zos``: writes ``out_input_ids`` from a *function* (not a factory closure).

    Measured limit (``docs/musa/T13Y_SPEC_OPS.md`` §4, ``probe/t13y_gather5.py``): a device write issued from
    inside a factory closure reports success but never reaches the caller's buffer, so ``*_tl`` cannot implement
    this kernel.  Called from the interface module, this function's writes land.  Cost: one host read per
    request/position on the decode path (no GPU round trip for the arithmetic: the values are index data).
    """
    n_seq_ = int(seqlens_q.numel())
    idx_sq = [int(seqlens_q[k_]) for k_ in range(n_seq_)]
    idx_cu = [int(cu_seqlens_q[k_]) for k_ in range(n_seq_)]
    idx_map = [int(remap[k_]) for k_ in range(n_seq_)]
    idx_sampled = [int(prev_sampled_token_ids[k_]) for k_ in range(int(prev_sampled_token_ids.numel()))]
    n_ext = prev_predict_token_ids.shape[1] if prev_predict_token_ids.dim() == 2 else 0
    idx_ext = [int(prev_predict_token_ids[r_, c_]) for r_ in range(prev_predict_token_ids.shape[0])
               for c_ in range(n_ext)]
    out_flat = out_input_ids.reshape(-1)
    for i_ in range(n_seq_):
        b_ = 0 if i_ == 0 else idx_cu[i_ - 1]
        r_ = idx_map[i_]
        for j_ in range(idx_sq[i_]):  # old sequence: sampled at j==0, predict[j-1] after; fresh: prompt token
            if r_ < 0:
                out_flat[b_ + j_] = int(fresh_tokens[i_, j_])
            elif j_ == 0:
                out_flat[b_ + j_] = idx_sampled[r_]
            else:
                out_flat[b_ + j_] = idx_ext[r_ * n_ext + j_ - 1]


@torch.compiler.disable
def gather_input_ids_zos_tl(max_seqlen_q: int) -> Any:  # noqa: ARG001
    """Factory slot for ``cuda/gather_input_ids_zos.py:14`` — not implementable on this build.

    ``_write``-style writes launched from a factory closure are dropped (see ``gather_input_ids_zos_host``), so
    the ``*_tl`` symbol raises; ``musa/gather_patch.py`` routes the interface entry to the host function above.
    """

    def _run(*_args: torch.Tensor) -> None:
        raise RuntimeError(
            "gather_input_ids_zos_tl: unavailable on MUSA — a device write issued inside a factory closure does "
            "not reach the caller's buffer on this build; the interface entry is routed to "
            "spec_ops.gather_input_ids_zos_host instead (docs/musa/T13Y_SPEC_OPS.md §4)")

    return _run


@torch.compiler.disable
def gather_engram_tokens_zos_host(
    win_compressed: torch.Tensor,
    curr_fresh: torch.Tensor,
    prev_sampled_token_ids: torch.Tensor,
    prev_predict_token_ids: torch.Tensor,
    prev_num_accepted_tokens: torch.Tensor,
    remap: torch.Tensor,
    lookup_table: torch.Tensor,
    seqlens_q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    out_ngram_token_ids: torch.Tensor,
    *,
    max_ngram_size: int,
    engram_compressed_pad_token: int,
    image_sentinel: int,
) -> None:
    """MUSA ``gather_engram_tokens_zos``: writes ``out_ngram_token_ids`` from a *function*.

    Same build limit as ``gather_input_ids_zos_host`` (a device write issued inside a factory closure never
    reaches the caller's buffer), and the same cost model: the operands are index data, so they are read to
    the host once per call and the result is written back in one device-to-device ``copy_``.  The loop order,
    the fresh/prev branch and the VL sentinel cut-off follow ``cuda/gather_engram_tokens_zos.py:41-74``.

    Requires ``win_compressed.shape[1] == nextn + max_ngram_size - 1`` with ``nextn = max_seqlen_q - 1``;
    rows are read at ``base = window_size - num_reject`` (``cuda/...:49-50``).
    """
    if win_compressed.numel() == 0:
        return
    from deepinfer.model_executor.layers.tilelang_ops.gather_engram_tokens_zos import gather_engram_tokens_zos_ref

    window_size_ = int(win_compressed.shape[1])
    nextn_ = window_size_ - int(max_ngram_size) + 1
    total_q_ = int(out_ngram_token_ids.shape[0])
    ref_ = gather_engram_tokens_zos_ref(
        win_compressed,
        curr_fresh,
        prev_sampled_token_ids,
        prev_predict_token_ids,
        prev_num_accepted_tokens,
        remap,
        lookup_table,
        seqlens_q,
        cu_seqlens_q,
        total_q_,
        max_seqlen_q=nextn_ + 1,
        max_ngram_size=int(max_ngram_size),
        engram_compressed_pad_token=int(engram_compressed_pad_token),
        image_sentinel=int(image_sentinel),
    )
    _write(out_ngram_token_ids, ref_)


@torch.compiler.disable
def gather_engram_tokens_zos_tl(
    max_seqlen_q: int,
    max_ngram_size: int,
    engram_compressed_pad_token: int,
    image_sentinel: int,
) -> Any:  # noqa: ARG001
    """Factory slot for ``cuda/gather_engram_tokens_zos.py:13`` — not implementable on this build.

    ``_write``-style writes launched from a factory closure are dropped, so this symbol raises; the interface
    entry is routed to ``gather_engram_tokens_zos_host`` above by ``musa/gather_patch.py``.
    """

    def _run(*_args: torch.Tensor) -> None:
        raise RuntimeError(
            "gather_engram_tokens_zos_tl: unavailable on MUSA — a device write issued inside a factory closure "
            "does not reach the caller's buffer on this build; the interface entry is routed to "
            "spec_ops.gather_engram_tokens_zos_host instead (docs/musa/T13Z_GATE_RERUN.md §2)")

    return _run
