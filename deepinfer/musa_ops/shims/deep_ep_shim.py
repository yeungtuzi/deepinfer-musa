# SPDX-License-Identifier: Apache-2.0
"""``torch.distributed`` stand-in for ``deep_ep`` (DeepEP-V2), minimal method set.

Method set taken from the callers, not from CUDA DeepEP (CONTRACT_SPEC §5):

- ``EPBuffer`` — ``userbuffer.py:58`` (``num_bytes``/``get_buffer_size_hint``/``get_theoretical_num_sms``/
  ``destroy``) and ``mlp.py:469,501,601`` (``dispatch``/``combine`` -> ``EventOverlap``, ``capture()``).
- ``EPHandle.psum_num_recv_tokens_per_expert`` feeds the grouped GEMM (``mlp.py:596``).
- ``BucketBuffer``/``BucketSession`` — ``cp.py`` (``session``/``allocate``/``all_gather``/``.wait()``).
- ``EngramBuffer`` — ``engram.py:210,215``; a raising placeholder that T9b replaces.

Group size 1 is a pass-through (no collective). Above that, tokens are routed to the rank that
owns their experts, which are assumed contiguous per rank (``num_experts`` split evenly). The
exchange is one ``all_gather_into_tensor`` of the full slot set per payload (see ``_exchange`` for
why ``all_to_all_single`` is unusable here); each rank selects its own slots locally. No
quantisation, overlap or SM budgeting is emulated.
"""

from __future__ import annotations

import contextlib
import logging

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def _size(group) -> int:
    return 1 if group is None else group.size()


def _rank(group) -> int:
    """This process's rank in ``group`` (0 when there is no group: EP=1)."""
    return 0 if group is None else group.rank()


def _gather_rows(t: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """``t.index_select(0, rows)`` that also works for float8 payloads on MUSA.

    ``IndexMusa`` has no Float8 kernel, so the gather runs on a uint8 alias of the same rows.
    """
    if t.element_size() == 1 and t.dtype.is_floating_point:
        row_bytes = int(t[0].numel())
        return t.view(torch.uint8).reshape(t.shape[0], row_bytes).index_select(0, rows).contiguous().view(
            t.dtype).reshape(*rows.shape, *t.shape[1:])
    return t.index_select(0, rows)


def _part_numel(parts: list[torch.Tensor]) -> int:
    """Size of one rank's contribution: every piece zero-padded up to the largest piece."""
    return sum(max(int(p.numel()) for p in parts) for _ in range(len(parts)))


def _pack(parts: list[torch.Tensor], group, out: torch.Tensor) -> torch.Tensor:
    """Write this rank's pieces into ``out`` in the gather layout (rank-major, then piece order).

    Every piece is padded to the largest one, so the layout has no rank-dependent strides; the
    padding is zeros, so a receiver that reads ``[:p.numel()]`` of its slice sees the original rows.
    """
    world, rank = _size(group), _rank(group)
    stride = out.numel()
    assert stride == _part_numel(parts), (stride, _part_numel(parts), [tuple(p.shape) for p in parts])
    block = out.reshape(len(parts), -1) if out.numel() == stride else out
    block.zero_()
    for i, p in enumerate(parts):
        block[i, : int(p.numel())].copy_(p.reshape(-1))
    return out.contiguous()


def _unpack(gathered: torch.Tensor, parts: list[torch.Tensor], group) -> list[torch.Tensor]:
    """Cut the gathered blocks back into this rank's pieces (own row shapes, row-major)."""
    world, rank = _size(group), _rank(group)
    stride = gathered.numel() // world
    mine = gathered[rank * stride:(rank + 1) * stride].reshape(len(parts), -1)
    return [mine[i, : int(p.numel())].reshape(p.shape) for i, p in enumerate(parts)]


def _block_view(gathered: torch.Tensor, like: torch.Tensor, group) -> torch.Tensor:
    """`gathered` as `(world * rows, *like.shape[1:])`, rank `r`'s rows starting at `r * rows`.

    The gather layout is rank-major with one equal block per rank (`_part_numel` keeps every block
    the same size), so global row `g` lands at row `g` after this reshape. Zero padding inside a
    block is only ever read past that block's piece.
    """
    world = _size(group)
    per_rank = gathered.numel() // world
    if like.dim() > 1:
        rows = per_rank // int(like[0].numel())
        return gathered.reshape(world * rows, *like.shape[1:])
    return gathered.reshape(world, per_rank)


def _exchange(parts: list[torch.Tensor], group) -> list[torch.Tensor]:
    """Gather every rank's rows into one block, then cut out this rank's rows.

    Why not ``all_to_all_single`` (T13i): the EP>1 dispatch used a ``(rows, 1, hidden)`` payload with
    element-count split lists. On this build (torch 2.9.1 + torch_musa + MCCL 2.28.9) the check at
    ``Utils.hpp:513`` compares the split sum against dim 0, so that call raises
    ``Split sizes doesn't match total dim 0 size`` before any communication is issued; and a split
    list that varies per rank means rank-specific messages -- MCCL's ``SendRecv`` path, the command
    the T13h core dumps name. ``all_gather_into_tensor`` with equal, contiguous per-rank pieces is
    the shape that measured reliable and repeatable (``notes/evidence_t13i/probeA_acall_2``), so the
    protocol is one gather per payload: every rank issues the same collective, in the same order,
    with no per-peer splits and no tags.

    ``all_gather_into_tensor`` sizes its input from ``out.numel() // world``
    (``distributed_c10d.py:4055``), so the gathered block is one buffer of ``world`` equal pieces and
    this rank writes its own slice into it.
    """
    world = _size(group)
    if world == 1:
        return list(parts)
    # Flat ranked buffers: `all_gather_into_tensor` takes out.numel() == world * inp.numel() and
    # inp == out[rank * n:(rank + 1) * n] (distributed_c10d.py:4055-4062). This rank packs its own
    # slice of inp; the gather overwrites the whole block.
    per_rank = _part_numel(parts)
    # fp8 travels as a uint8 alias of the same storage: MCCL and IndexMusa both lack Float8 kernels,
    # and the byte width is identical, so the gather needs no conversion and no extra buffer.
    def _wire(t: torch.Tensor) -> torch.Tensor:
        return t.view(torch.uint8) if t.dtype.is_floating_point and t.element_size() == 1 else t

    def _back(t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        return t.view(like.dtype) if like.dtype.is_floating_point and like.element_size() == 1 else t

    originals = list(parts)
    parts = [_wire(p) for p in parts]
    per_rank = _part_numel(parts)
    # The input must be a separate, contiguous buffer: a view of ``buf`` would alias the output and
    # in-place collectives on this build silently keep only a partially reduced block.
    buf = torch.empty((world * per_rank,), dtype=parts[0].dtype, device=parts[0].device)
    src = torch.empty((per_rank,), dtype=parts[0].dtype, device=parts[0].device)
    _pack(parts, group, src)
    dist.all_gather_into_tensor(buf, src, group=group)
    # `_unpack` cuts the block this rank *sent*; a caller that needs a peer's rows instead
    # indexes into the whole gathered block with its own row numbers.
    return [_block_view(_back(buf, like), parts[0], group) for like in originals]


class EventHandle:
    """Opaque launch point (``EPBuffer.capture()``), accepted as ``previous_event``."""


class EPHandle:
    def __init__(self, recv_counts: torch.Tensor, send_sizes: list[int] | None = None,
                 num_tokens: int | None = None, slot_owner: torch.Tensor | None = None,
                 send_counts: list[int] | None = None, owned_slots: torch.Tensor | None = None,
                 topk: int = 1, group=None):
        self.group, self.topk = group, int(topk)
        self.recv_counts = recv_counts  # slots received per local expert
        self.psum_num_recv_tokens_per_expert = recv_counts.cumsum(0).to(torch.int32)
        self.send_sizes = send_sizes or []
        # token count of the pre-expansion activation; ``combine`` folds the slot rows back onto it
        self.num_tokens = num_tokens
        # per flattened (token, topk) slot: the rank that owns its expert (None at EP=1)
        self.slot_owner = slot_owner
        # per destination rank: how many slots this rank sent (== how many it receives back)
        self.send_counts = send_counts
        # flattened (token, topk) slots this rank holds, in the order its rows are laid out
        self.owned_slots = owned_slots


def _counts(expert_ids: torch.Tensor, num_experts: int, device) -> torch.Tensor:
    """Raw tokens per local expert, as ``[num_experts]`` int32.

    ``mlp.py:596`` hands the grouped GEMM a *cumulative* count; ``EPHandle`` builds it from these
    raw counts, so this helper must not pre-accumulate (a second ``cumsum`` squares the counts)."""
    return torch.bincount(expert_ids.reshape(-1), minlength=max(num_experts, 1)).to(device=device, dtype=torch.int32)


class EventOverlap:
    """Deferred launch; ``current_stream_wait()`` runs it and returns the payload (``mlp.py:585,610``)."""

    def __init__(self, thunk):
        self._thunk, self._result = thunk, None

    def current_stream_wait(self):
        if self._result is None:
            self._result = self._thunk()
        return self._result


class EPBuffer:
    def __init__(self, group=None, num_max_tokens_per_rank: int = 0, hidden: int = 0, num_topk: int = 1,
                 use_fp8_dispatch: bool = False, allow_hybrid_mode: bool = True,
                 allow_multiple_reduction: bool = True, explicitly_destroy: bool = True, **unused):
        self.group, self.hidden, self.num_topk = group, hidden, num_topk
        self.num_bytes = 0  # the shim allocates no symmetric buffer
        self.num_local_experts = 0

    @staticmethod
    def get_buffer_size_hint(**kwargs) -> int:
        return 0

    def get_theoretical_num_sms(self, num_experts: int = 1, num_topk: int = 1) -> int:
        return 0

    def capture(self) -> EventHandle:
        return EventHandle()

    def dispatch(self, x, num_sms: int = 0, topk_idx=None, topk_weights=None,
                 cumulative_local_expert_recv_stats=None, num_experts: int | None = None,
                 num_max_tokens_per_rank=None, expert_alignment: int = 1, previous_event=None,
                 async_with_compute_stream: bool = False, allocate_on_comm_stream: bool = False,
                 do_handle_copy: bool = False, do_cpu_sync: bool = False, do_expand: bool = True,
                 use_tma_aligned_col_major_sf: bool = True, defer_epilogue: bool = False) -> EventOverlap:
        return EventOverlap(lambda: self._dispatch(
            x, None if topk_idx is None else topk_idx.to(torch.int64),
            None if topk_weights is None else topk_weights.clone(),
            num_experts or 0, cumulative_local_expert_recv_stats, do_expand))

    def _dispatch(self, x, idx, weights, num_experts, stats, do_expand: bool = True):
        """Pass-through at EP=1; otherwise route each token to its experts' owner rank."""
        size, device = _size(self.group), x[0].device if isinstance(x, tuple) else x.device
        if idx is None:  # no routing information: nothing to exchange
            return x, idx, weights, torch.zeros(0, dtype=torch.int32, device=device)
        self.num_local_experts = num_experts // size
        if size == 1:  # every expert is local, so expert ids are already the local order
            recv_counts = _counts(idx, num_experts, device)
            if not do_expand:  # one row per token: nothing to exchange or expand
                return self._finish(x, idx.to(torch.int32), weights, recv_counts, stats, idx.shape[0])
            order = torch.argsort(idx.reshape(-1).remainder(max(1, recv_counts.numel())), stable=True)
            expanded, expanded_w = self._expand(hidden=x, weights=weights.reshape(-1), idx=idx,
                                                n_local=recv_counts.numel())
            # row r of the expanded payload belongs to slot idx_flat[order[r]]; combine needs that map
            # and the row-order `owned_slots`.
            handle_slots = idx.reshape(-1).index_select(0, order)
            out = self._finish(expanded, idx.to(torch.int32), expanded_w, recv_counts, stats, idx.shape[0],
                               owned_slots=handle_slots, topk=int(idx.shape[-1]))
            out[3].row_slots = handle_slots
            return out
        # EP>1: every rank contributes `tokens * topk` rows, of which only the slots whose expert it
        # owns are meaningful. The exchange is one all-gather of the FULL slot set, so all ranks ship
        # the same piece shapes (see `_exchange`); a rank then selects its own slots locally.
        payload = x[0] if isinstance(x, tuple) else x
        sfs = x[1] if isinstance(x, tuple) else None
        topk = int(idx.shape[-1])
        flat = idx.reshape(-1)
        dest = flat // self.num_local_experts          # expert id -> owner rank
        order = torch.argsort(dest, stable=True)       # global slots, grouped by owner rank
        mine = torch.nonzero(dest[order] == _rank(self.group), as_tuple=False).reshape(-1)
        owned = order.index_select(0, mine)            # global slots this rank now holds
        # within this rank, regroup by local expert so psum blocks are exactly the slices
        perm = torch.argsort(owned.remainder(self.num_local_experts), stable=True)
        owned = owned.index_select(0, perm)
        mine = mine.index_select(0, perm)   # same regrouping: `mine[k]` is `owned[k]`'s source row
        rows = torch.div(order, topk, rounding_mode="floor")   # slot -> its token row
        send = [_gather_rows(payload, rows)]
        if sfs is not None:
            send.append(_gather_rows(sfs, rows))
        got = _exchange(send, self.group)
        # `got[0]` holds every rank's slot rows, rank-major: an earlier rank's rows are shifted
        # by its block size, and this rank's `mine` indexes count from its own block start.
        block_rows = got[0].shape[0] // size
        offset = _rank(self.group) * block_rows
        recv = _gather_rows(got[0], mine + offset)
        recv_sf = None if sfs is None else _gather_rows(got[1], mine + offset)
        recv_w = None if weights is None else weights.reshape(-1).index_select(0, owned)
        counts = torch.bincount(owned.remainder(self.num_local_experts),
                                minlength=self.num_local_experts).to(device, torch.int32)
        out = recv if recv_sf is None else (recv, recv_sf)
        if not do_expand:
            return self._finish(out, None, recv_w, counts, stats, idx.shape[0], slot_owner=dest)
        # ``do_expand=True`` (``mlp.py:487``): one row per (token, topk) slot, expert-grouped, so
        # ``mlp.py:417,447`` sizes ``d`` from ``hidden_states.shape[0]``.
        row_order = torch.argsort(owned.remainder(max(1, counts.numel())), stable=True)
        expanded, expanded_w = self._expand(hidden=out, weights=recv_w, idx=idx,
                                            n_local=counts.numel(), slots=owned, pre_grouped=True)
        # Row order of the expanded payload == `row_order`; `owned_slots` is reported in that order and
        # `row_slots` gives each row's global slot (combine's fold).
        out_ = self._finish(expanded, None, expanded_w, counts, stats, idx.shape[0], slot_owner=dest,
                            owned_slots=owned.index_select(0, row_order), topk=topk, group=self.group)
        out_[3].row_slots = owned.index_select(0, row_order)
        return out_

    @staticmethod
    def _expand(hidden, weights, idx, n_local: int, slots: torch.Tensor | None = None,
                pre_grouped: bool = False):
        """Expand one row per ``(token, topk)`` slot, ordered by local expert.

        EP=1: ``hidden`` has one row per token, so row ``order[r] // topk`` is slot ``order[r]``'s
        activation and ``weights[order[r]]`` is its routing weight. EP>1: the exchange already
        produced one row per owned slot in expert order (``pre_grouped``), so only weights line up.
        Either way the result's block ``e`` is rows ``[psum[e-1], psum[e])``.
        """
        topk = int(idx.shape[-1])
        flat = idx.reshape(-1) if slots is None else slots
        order = torch.argsort(flat.remainder(n_local), stable=True)
        n_rows = hidden[0].shape[0] if isinstance(hidden, tuple) else hidden.shape[0]
        if pre_grouped and n_rows == order.numel():
            out = hidden
        else:
            assert n_rows in (order.numel(), idx.shape[0]), (
                f"dispatch rows {n_rows} match neither tokens {idx.shape[0]} nor slots {order.numel()}")
            src = order if n_rows == order.numel() else torch.div(order, topk, rounding_mode="floor")
            if isinstance(hidden, tuple):
                out = (_gather_rows(hidden[0], src),
                       _gather_rows(hidden[1], src) if hidden[1].shape[0] == n_rows else hidden[1])
            else:
                out = _gather_rows(hidden, src)
        if weights is not None:
            w = weights.reshape(-1)
            weights = w.index_select(0, order) if w.shape[0] == order.numel() else w
        return out, weights

    @staticmethod
    def _finish(hidden, out_idx, weights, recv_counts, stats, num_tokens=None,
                slot_owner=None, send_counts=None, owned_slots=None, topk=1, group=None):
        if stats is not None and recv_counts.numel() == stats.numel():
            stats.add_(torch.diff(recv_counts.to(stats.device), prepend=torch.zeros(1, dtype=recv_counts.dtype, device=stats.device)))
        handle = EPHandle(recv_counts, num_tokens=num_tokens, slot_owner=slot_owner,
                          send_counts=send_counts, owned_slots=owned_slots, topk=topk, group=group)
        return hidden, out_idx, weights, handle

    def combine(self, x, handle: EPHandle, num_sms: int = 0, bias=None, previous_event=None,
                async_with_compute_stream: bool = False, allocate_on_comm_stream: bool = False,
                defer_epilogue: bool = False) -> EventOverlap:
        """Fold the expert-grouped expanded rows back to one row per token, then add ``bias``.

        ``mlp.py:601-611`` combines the ``tokens * topk`` rows produced by ``dispatch(do_expand=True)``
        with ``bias`` = the shared-expert output, which has exactly one row per token. Undoing the
        expansion is the inverse of dispatch: each rank holds the slots it owns, so sum them per token
        locally, send the per-token partials back to every rank that contributed, and add.
        """
        def _combine():
            n = handle.num_tokens
            rows = x.shape[0]
            if not n or rows == n:  # not expanded (or already folded)
                return ((x + bias) if bias is not None else x), None
            if handle.slot_owner is not None:  # EP>1: partial per-token sums travel back to the owners
                partial = x.float().new_zeros((n, *x.shape[1:]))
                # footprint target of each row: its global slot's token row (identical to the old
                # expression, kept explicit because the exchange now returns rows in owner order).
                # Rows are one per (token, topk) slot in `_expand` order (rows of a local expert sit
                # together), so token t's slots are NOT a contiguous block: use the row -> slot map
                # the dispatch recorded.
                by_token = torch.div(handle.row_slots, int(handle.topk), rounding_mode="floor")
                partial.index_add_(0, by_token, x.float())
                back = _all_to_all_back(partial, handle, x.device)
                out = back + bias.float() if bias is not None else back
                return out.to(x.dtype), None
            folded = x.float().reshape(n, rows // n, *x.shape[1:]).sum(dim=1)
            out = folded + bias.float() if bias is not None else folded
            return out.to(x.dtype), None

        return EventOverlap(_combine)

    def destroy(self) -> None:
        self.num_bytes = 0


def _all_to_all_back(partial: torch.Tensor, handle, device):
    """Sum the per-token partials held by every rank (the inverse of the expanded dispatch).

    Each rank folded the slots it owns into one row per token, so a token's full result is the sum of
    the ranks' partials. The buffers are equal on every rank (``tokens`` rows), the only exchange
    shape ``_exchange`` needs; every rank then produces the same combined result.
    """
    block = _exchange([partial.contiguous().float()], handle.group)[0]
    # `block` is `(world * tokens, ...)`: fold each token across ranks.
    return block.reshape(_size(handle.group), *partial.shape).sum(dim=0)


class _GatherHandle:
    """``cp.py:49-51``: ``handle.wait().view((size, *shape)).flatten(0, 1)``."""

    def __init__(self, x: torch.Tensor, group):
        self._x, self._group, self._out = x, group, None

    def wait(self) -> torch.Tensor:
        if self._out is None:
            size = _size(self._group)
            out = self._x.new_empty((size, *self._x.shape))
            if size == 1:
                out[0].copy_(self._x)
            else:
                dist.all_gather_into_tensor(out, self._x.contiguous(), group=self._group)
            self._out = out
        return self._out


class BucketSession:
    """Allocation slab handed out by ``BucketBuffer.session()``; tensors die with the session."""

    def __init__(self, num_bytes: int = 0, device=None):
        self.num_bytes, self.device = num_bytes, device
        self.slabs: list[torch.Tensor] = []

    def allocate(self, shape, dtype: torch.dtype) -> torch.Tensor:
        """``cp.py:39`` allocates ``(size, *tensor.shape)`` and keeps one rank's row (``cp.py:40``)."""
        t = torch.zeros(shape, dtype=dtype, device=self.device)
        self.slabs.append(t)
        return t


class BucketBuffer:
    def __init__(self, group=None, num_bytes: int = 0, explicitly_destroy: bool = True, **unused):
        self.group, self.num_bytes = group, num_bytes
        self._depth = 0

    @contextlib.contextmanager
    def session(self):
        self._depth += 1
        try:
            yield BucketSession(self.num_bytes)
        finally:
            self._depth -= 1

    def all_gather(self, x: torch.Tensor):
        """Launch an all-gather; the handle's ``.wait()`` returns ``[size, *x.shape]`` (``cp.py:51``)."""
        return _GatherHandle(x, self.group)

    def destroy(self) -> None:
        self._depth = 0


class EngramBuffer:
    """Placeholder until T9b's host-resident table is registered over this name.

    Kept so ``import deep_ep`` alone stays usable; T9b installs ``HostEngramBuffer`` over it.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("engram host-resident shim lands in T9b; import it from deep_ep")


def get_physical_domain_size(group) -> tuple[int, int]:
    """``parallel_state.py:134`` reads ``[1]``; MUSA has no NVL/RDMA two-level domain."""
    return _size(group), _size(group)


def get_num_rdma_alignment() -> int:
    return 1


def get_num_allocation_alignment() -> int:
    return 256


PlaceholderEngramBuffer = EngramBuffer  # the pre-T9b behaviour, kept reachable for tests

__all__ = [
    "BucketBuffer", "BucketSession", "EPBuffer", "EPHandle", "EngramBuffer", "EventHandle",
    "PlaceholderEngramBuffer",
    "EventOverlap", "get_num_allocation_alignment", "get_num_rdma_alignment", "get_physical_domain_size",
]
