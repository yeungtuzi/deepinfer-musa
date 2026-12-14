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
        tc = t.contiguous()
        row_bytes = int(tc[0].numel())
        return tc.view(torch.uint8).reshape(tc.shape[0], row_bytes).index_select(0, rows).contiguous().view(
            t.dtype).reshape(*rows.shape, *t.shape[1:])
    return t.index_select(0, rows)


def _all_gather_tensor(t: torch.Tensor, group) -> torch.Tensor:
    """All-gather one contiguous tensor across ``group``, returning ``(world, *t.shape)`` with exact dtype."""
    world = _size(group)
    tc = t.contiguous()
    if world == 1:
        return tc.unsqueeze(0)
    is_fp8 = tc.dtype.is_floating_point and tc.element_size() == 1
    src = tc.view(torch.uint8) if is_fp8 else tc
    buf = torch.empty((world, *src.shape), dtype=src.dtype, device=src.device)
    dist.all_gather_into_tensor(buf, src, group=group)
    return buf.view(t.dtype) if is_fp8 else buf


def _pad_dim0(t: torch.Tensor, target: int, fill_value: int | float = 0) -> torch.Tensor:
    """Pad dim 0 of ``t`` up to ``target`` rows with ``fill_value`` (MUSA-safe for float8)."""
    tc = t.contiguous()
    if tc.shape[0] == target:
        return tc
    is_fp8 = tc.dtype.is_floating_point and tc.element_size() == 1
    src = tc.view(torch.uint8) if is_fp8 else tc
    fv = int(fill_value) if is_fp8 else fill_value
    out = torch.full((target, *src.shape[1:]), fv, dtype=src.dtype, device=src.device)
    if src.shape[0] > 0:
        out[: src.shape[0]].copy_(src)
    return out.view(t.dtype) if is_fp8 else out


class EventHandle:
    """Opaque launch point (``EPBuffer.capture()``), accepted as ``previous_event``."""


class EPHandle:
    def __init__(self, recv_counts: torch.Tensor, send_sizes: list[int] | None = None,
                 num_tokens: int | None = None, slot_owner: torch.Tensor | None = None,
                 send_counts: list[int] | None = None, owned_slots: torch.Tensor | None = None,
                 topk: int = 1, group=None, t_max: int = 0, world: int = 1,
                 mine_tok: torch.Tensor | None = None):
        self.group, self.topk = group, int(topk)
        self.recv_counts = recv_counts  # slots received per local expert
        self.psum_num_recv_tokens_per_expert = recv_counts.cumsum(0).to(torch.int32)
        self.send_sizes = send_sizes or []
        # token count of the pre-expansion activation; ``combine`` folds the slot rows back onto it
        self.num_tokens = num_tokens
        # per flattened (token, topk) slot: the rank that owns its expert (None at EP=1)
        self.slot_owner = slot_owner
        # per destination rank: how many slots this rank sent
        self.send_counts = send_counts
        # flattened (token, topk) slots this rank holds in global (world * t_max * topk) space
        self.owned_slots = owned_slots
        self.row_slots = owned_slots
        self.t_max = int(t_max)
        self.world = int(world)
        self.mine_tok = mine_tok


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

    def destroy(self) -> None:
        self.num_local_experts = 0
        self.group = None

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
        """Route each valid token slot to its expert owner rank, preserving exact dtypes and scales."""
        world, rank = _size(self.group), _rank(self.group)
        is_tuple = isinstance(x, tuple)
        payload = x[0] if is_tuple else x
        sfs = x[1] if is_tuple else None
        device = payload.device
        if idx is None:  # no routing information: nothing to exchange
            return x, idx, weights, torch.zeros(0, dtype=torch.int32, device=device)
        assert num_experts > 0 and num_experts % world == 0, f"num_experts={num_experts} not divisible by world={world}"
        n_local = num_experts // world
        self.num_local_experts = n_local
        local_t = int(payload.shape[0])
        topk = int(idx.shape[-1])

        if world == 1 and not do_expand:
            flat_exp = idx.reshape(-1)
            valid = (flat_exp >= 0) & (flat_exp < num_experts)
            counts = torch.bincount(flat_exp[valid], minlength=max(n_local, 1)).to(device=device, dtype=torch.int32)
            return self._finish(
                x, idx.to(torch.int32), weights, counts, stats, local_t,
                topk=topk, group=self.group, t_max=local_t, world=1, mine_tok=None,
            )

        if world > 1:
            t_all = _all_gather_tensor(torch.tensor([local_t], dtype=torch.int64, device=device), self.group).reshape(world)
            t_max = int(t_all.max().item())
            if t_max == 0:
                recv_x = torch.empty((0, *payload.shape[1:]), dtype=payload.dtype, device=device)
                recv_sf = None if sfs is None else torch.empty((0, *sfs.shape[1:]), dtype=sfs.dtype, device=device)
                recv_w = None if weights is None else torch.empty((0,), dtype=weights.dtype, device=device)
                counts = torch.zeros((max(n_local, 1),), dtype=torch.int32, device=device)
                out = (recv_x, recv_sf) if is_tuple else recv_x
                return self._finish(
                    out, None, recv_w, counts, stats, local_t,
                    slot_owner=torch.empty((0,), dtype=torch.int64, device=device),
                    owned_slots=torch.empty((0,), dtype=torch.int64, device=device),
                    topk=topk, group=self.group, t_max=0, world=world, mine_tok=None,
                )
            payload_p = _pad_dim0(payload, t_max, 0)
            sfs_p = None if sfs is None else _pad_dim0(sfs, t_max, 0)
            idx_p = _pad_dim0(idx, t_max, -1)
            w_p = None if weights is None else _pad_dim0(weights, t_max, 0.0)
            all_x = _all_gather_tensor(payload_p, self.group).reshape(world * t_max, *payload.shape[1:])
            all_sf = None if sfs_p is None else _all_gather_tensor(sfs_p, self.group).reshape(world * t_max, *sfs.shape[1:])
            all_idx = _all_gather_tensor(idx_p, self.group).reshape(world * t_max, topk)
            all_w = None if w_p is None else _all_gather_tensor(w_p, self.group).reshape(world * t_max, topk)
            del payload_p, sfs_p, idx_p, w_p
        else:
            t_max = local_t
            all_x = payload
            all_sf = None if sfs is None else sfs.contiguous()
            all_idx = idx
            all_w = weights

        flat_exp = all_idx.reshape(-1)
        valid = (flat_exp >= 0) & (flat_exp < num_experts)
        dest_rank = torch.div(flat_exp, n_local, rounding_mode="floor")
        mine_slots = torch.nonzero(valid & (dest_rank == rank), as_tuple=False).reshape(-1)
        if mine_slots.numel() == 0:
            recv_x = torch.empty((0, *all_x.shape[1:]), dtype=all_x.dtype, device=device)
            recv_sf = None if all_sf is None else torch.empty((0, *all_sf.shape[1:]), dtype=all_sf.dtype, device=device)
            recv_w = None if all_w is None else torch.empty((0,), dtype=all_w.dtype, device=device)
            mine_tok = torch.empty((0,), dtype=torch.int64, device=device)
            counts = torch.zeros((max(n_local, 1),), dtype=torch.int32, device=device)
        else:
            mine_local_exp = flat_exp.index_select(0, mine_slots) - rank * n_local
            perm = torch.argsort(mine_local_exp, stable=True)
            mine_slots = mine_slots.index_select(0, perm)
            mine_local_exp = mine_local_exp.index_select(0, perm)
            mine_tok = torch.div(mine_slots, topk, rounding_mode="floor")
            recv_x = _gather_rows(all_x, mine_tok)
            recv_sf = None if all_sf is None else all_sf.index_select(0, mine_tok)
            recv_w = None if all_w is None else all_w.reshape(-1).index_select(0, mine_slots)
            counts = torch.bincount(mine_local_exp, minlength=max(n_local, 1)).to(device=device, dtype=torch.int32)

        out = (recv_x, recv_sf) if is_tuple else recv_x
        out_idx = idx.to(torch.int32) if world == 1 else None
        return self._finish(
            out, out_idx, recv_w, counts, stats, local_t,
            slot_owner=(dest_rank if world > 1 else None),
            owned_slots=mine_slots, topk=topk, group=self.group,
            t_max=t_max, world=world, mine_tok=mine_tok,
        )

    @staticmethod
    def _finish(hidden, out_idx, weights, recv_counts, stats, num_tokens=None,
                slot_owner=None, send_counts=None, owned_slots=None, topk=1, group=None,
                t_max: int = 0, world: int = 1, mine_tok: torch.Tensor | None = None):
        if stats is not None and recv_counts.numel() == stats.numel():
            stats.add_(recv_counts.to(device=stats.device, dtype=stats.dtype))
        handle = EPHandle(recv_counts, num_tokens=num_tokens, slot_owner=slot_owner,
                          send_counts=send_counts, owned_slots=owned_slots, topk=topk, group=group,
                          t_max=t_max, world=world, mine_tok=mine_tok)
        return hidden, out_idx, weights, handle

    def combine(self, x, handle: EPHandle, num_sms: int = 0, bias=None, previous_event=None,
                async_with_compute_stream: bool = False, allocate_on_comm_stream: bool = False,
                defer_epilogue: bool = False) -> EventOverlap:
        """Fold expert-grouped slot rows back onto each rank's own tokens, then add ``bias``."""
        def _combine():
            n = handle.num_tokens
            if handle.t_max == 0:
                if bias is not None:
                    return bias.clone(), None
                return x.new_empty((0, *x.shape[1:])), None
            if handle.mine_tok is None:
                return ((x + bias) if bias is not None else x), None
            if handle.world == 1:
                partial = torch.zeros((n, *x.shape[1:]), dtype=torch.float32, device=x.device)
                if x.shape[0] > 0:
                    partial.index_add_(0, handle.mine_tok, x.float())
                out = partial + bias.float() if bias is not None else partial
                return out.to(x.dtype), None
            partial_all = torch.zeros((handle.world * handle.t_max, *x.shape[1:]), dtype=torch.float32, device=x.device)
            if x.shape[0] > 0:
                partial_all.index_add_(0, handle.mine_tok, x.float())
            my_out = torch.empty((handle.t_max, *x.shape[1:]), dtype=torch.float32, device=x.device)
            dist.reduce_scatter_tensor(
                my_out,
                partial_all.view(handle.world, handle.t_max, *x.shape[1:]),
                op=dist.ReduceOp.SUM,
                group=handle.group,
            )
            del partial_all
            my_out = my_out[:n]
            out = my_out + bias.float() if bias is not None else my_out
            return out.to(x.dtype), None

        return EventOverlap(_combine)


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
