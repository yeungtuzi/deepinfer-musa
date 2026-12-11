# SPDX-License-Identifier: Apache-2.0
"""``torch.distributed`` stand-in for ``deep_ep`` (DeepEP-V2), minimal method set.

Method set taken from the callers, not from CUDA DeepEP (CONTRACT_SPEC §5):

- ``EPBuffer`` — ``userbuffer.py:58`` (``num_bytes``/``get_buffer_size_hint``/``get_theoretical_num_sms``/
  ``destroy``) and ``mlp.py:469,501,601`` (``dispatch``/``combine`` -> ``EventOverlap``, ``capture()``).
- ``EPHandle.psum_num_recv_tokens_per_expert`` feeds the grouped GEMM (``mlp.py:596``).
- ``BucketBuffer``/``BucketSession`` — ``cp.py`` (``session``/``allocate``/``all_gather``/``.wait()``).
- ``EngramBuffer`` — ``engram.py:210,215``; a raising placeholder that T9b replaces.

Group size 1 is a pass-through (no collective). Above that, tokens are routed to the rank that
owns their experts, which are assumed contiguous per rank (``num_experts`` split evenly): a
``all_to_all_single`` per-token copy. No quantisation, overlap or SM budgeting is emulated.
"""

from __future__ import annotations

import contextlib
import logging

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def _size(group) -> int:
    return 1 if group is None else group.size()


class EventHandle:
    """Opaque launch point (``EPBuffer.capture()``), accepted as ``previous_event``."""


class EPHandle:
    def __init__(self, recv_counts: torch.Tensor, send_sizes: list[int] | None = None):
        self.recv_counts = recv_counts  # tokens received per local expert
        self.psum_num_recv_tokens_per_expert = recv_counts.cumsum(0).to(torch.int32)
        self.send_sizes = send_sizes or []


def _counts(expert_ids: torch.Tensor, num_experts: int, device) -> torch.Tensor:
    """Tokens per expert, as ``[num_experts]`` int32 (``mlp.py:596`` passes it to a grouped GEMM)."""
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
            num_experts or 0, cumulative_local_expert_recv_stats))

    def _dispatch(self, x, idx, weights, num_experts, stats):
        """Pass-through at EP=1; otherwise route each token to its experts' owner rank."""
        size, device = _size(self.group), x[0].device if isinstance(x, tuple) else x.device
        if idx is None:  # no routing information: nothing to exchange
            return x, idx, weights, torch.zeros(0, dtype=torch.int32, device=device)
        self.num_local_experts = num_experts // size
        if size == 1:  # every expert is local, so expert ids are already the local order
            recv_counts = _counts(idx, num_experts, device)
            return self._finish(x, idx.to(torch.int32), weights, recv_counts, stats)
        if isinstance(x, tuple):
            raise NotImplementedError("FP8 dispatch (tuple payload) needs the T10 casting shims")
        dest = (idx // self.num_local_experts).reshape(-1)  # expert -> owner rank
        rows = torch.arange(idx.shape[0], device=device).repeat_interleave(idx.shape[-1])
        order = torch.argsort(dest, stable=True)
        splits = [c * x[0].numel() for c in torch.bincount(dest, minlength=size).tolist()]
        recv = x.new_empty((sum(splits) // max(x[0].numel(), 1), *x.shape[1:]))
        dist.all_to_all_single(recv.view(-1), x[rows[order]].contiguous().view(-1),
                               output_split_sizes=splits, input_split_sizes=splits, group=self.group)
        recv_weights = None if weights is None else weights.reshape(-1)[rows[order]]
        # Incoming blocks are ordered by sender; every sender's experts are local to this rank.
        counts = torch.bincount(torch.repeat_interleave(torch.arange(size, device=device),
                                                       torch.tensor(splits, device=device) // x[0].numel()) * self.num_local_experts,
                                minlength=num_experts)
        return self._finish(recv, None, recv_weights, counts.to(device, torch.int32), stats)

    @staticmethod
    def _finish(hidden, out_idx, weights, recv_counts, stats):
        if stats is not None and recv_counts.numel() == stats.numel():
            stats.add_(recv_counts.to(stats.device))
        return hidden, out_idx, weights, EPHandle(recv_counts)

    def combine(self, x, handle: EPHandle, num_sms: int = 0, bias=None, previous_event=None,
                async_with_compute_stream: bool = False, allocate_on_comm_stream: bool = False,
                defer_epilogue: bool = False) -> EventOverlap:
        """Return the token-major result; ``bias`` (shared-expert output) is added when given."""
        return EventOverlap(lambda: ((x + bias) if bias is not None else x, None))

    def destroy(self) -> None:
        self.num_bytes = 0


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
