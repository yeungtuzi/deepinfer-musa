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
import math
import os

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
        self._scratch: dict[tuple, torch.Tensor] = {}
        self._grow_scratch: dict[tuple, torch.Tensor | None] = {}
        self._pinned_scratch: set[tuple] = set()
        self._t_buf: torch.Tensor | None = None
        self._seen_layer_ptrs: set[int] = set()
        self._cached_step_tmax: int | None = None

    def _get_scratch(self, key: tuple, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        capturing = (device.type == "musa" and hasattr(torch, "musa") and torch.musa.is_current_stream_capturing())
        buf = self._scratch.get(key)
        if buf is not None and buf.device == device and tuple(buf.shape) == tuple(shape) and buf.dtype == dtype:
            if capturing:
                self._pinned_scratch.add(key)
            return buf
        if len(self._scratch) >= 256:
            for k in [k for k in self._scratch if k not in self._pinned_scratch]:
                self._scratch.pop(k, None)
        buf = torch.empty(shape, dtype=dtype, device=device)
        self._scratch[key] = buf
        if capturing:
            self._pinned_scratch.add(key)
        return buf

    def _get_grow_1d(self, key: tuple, nelems: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        buf = self._grow_scratch.get(key)
        if buf is None or buf.device != device or buf.dtype != dtype or buf.numel() < nelems:
            self._grow_scratch[key] = None
            buf = torch.empty((nelems,), dtype=dtype, device=device)
            self._grow_scratch[key] = buf
        return buf[:nelems]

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
        self._scratch.clear()
        self._grow_scratch.clear()
        self._pinned_scratch.clear()
        self._t_buf = None
        self._seen_layer_ptrs.clear()
        self._cached_step_tmax = None

    def dispatch(self, x, num_sms: int = 0, topk_idx=None, topk_weights=None,
                 cumulative_local_expert_recv_stats=None, num_experts: int | None = None,
                 num_max_tokens_per_rank=None, expert_alignment: int = 1, previous_event=None,
                 async_with_compute_stream: bool = False, allocate_on_comm_stream: bool = False,
                 do_handle_copy: bool = False, do_cpu_sync: bool | None = None, do_expand: bool = True,
                 use_tma_aligned_col_major_sf: bool = True, defer_epilogue: bool = False) -> EventOverlap:
        return EventOverlap(lambda: self._dispatch(
            x, topk_idx, topk_weights,
            num_experts or 0, cumulative_local_expert_recv_stats, do_expand, do_cpu_sync))

    def _dispatch(self, x, idx, weights, num_experts, stats, do_expand: bool = True, do_cpu_sync: bool | None = None):
        """Route each valid token slot to its expert owner rank, preserving exact dtypes and scales."""
        explicit_no_sync = (do_cpu_sync is False)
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
            flat_exp = idx.reshape(-1).to(torch.int64)
            valid = (flat_exp >= 0) & (flat_exp < num_experts)
            counts = torch.bincount(flat_exp[valid], minlength=max(n_local, 1)).to(device=device, dtype=torch.int32)
            return self._finish(
                x, idx.to(torch.int32), weights, counts, stats, local_t,
                topk=topk, group=self.group, t_max=local_t, world=1, mine_tok=None,
            )

        if world > 1:
            capturing = (device.type == "musa" and hasattr(torch, "musa") and torch.musa.is_current_stream_capturing())
            cache_tmax_on = os.environ.get("DEEPINFER_MUSA_EP_CACHE_TMAX", "1") != "0"
            stats_ptr = 0 if stats is None else int(stats.data_ptr())
            can_reuse = (
                not capturing
                and cache_tmax_on
                and self._cached_step_tmax is not None
                and stats is not None
                and explicit_no_sync
                and stats_ptr not in self._seen_layer_ptrs
            )
            if capturing:
                t_max = local_t
            elif can_reuse:
                self._seen_layer_ptrs.add(stats_ptr)
                t_max = int(self._cached_step_tmax)
            else:
                t_buf = self._t_buf
                if t_buf is None or t_buf.device != device or t_buf.numel() != 2:
                    t_buf = torch.empty((2,), dtype=torch.int64, device=device)
                    self._t_buf = t_buf
                can_cache_req = (
                    cache_tmax_on
                    and explicit_no_sync
                    and stats is not None
                    and os.environ.get("DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE", "mask") != "compact"
                )
                t_buf[0] = local_t
                t_buf[1] = 0 if can_cache_req else 1
                dist.all_reduce(t_buf, op=dist.ReduceOp.MAX, group=self.group)
                t_vals = t_buf.tolist()
                t_max, any_sync = int(t_vals[0]), int(t_vals[1])
                if cache_tmax_on and any_sync == 0 and t_max <= 64 and stats is not None:
                    self._cached_step_tmax = t_max
                    self._seen_layer_ptrs = {stats_ptr}
                else:
                    self._cached_step_tmax = None
                    self._seen_layer_ptrs.clear()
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

            def _align16(n: int) -> int:
                return (n + 15) & ~15

            def _to_u8_rows(t: torch.Tensor, rows: int, rbytes: int) -> torch.Tensor:
                if not t.is_contiguous() or (t.ndim > 0 and t.stride(-1) != 1):
                    tc = torch.empty(t.shape, dtype=t.dtype, device=t.device)
                    tc.copy_(t)
                else:
                    tc = t
                if tc.dtype.is_floating_point and tc.element_size() == 1:
                    return tc.view(torch.uint8).reshape(rows, rbytes)
                return tc.reshape(rows, -1).view(torch.uint8)

            x_bytes = math.prod(payload.shape[1:]) * payload.element_size()
            sf_bytes = 0 if sfs is None else math.prod(sfs.shape[1:]) * sfs.element_size()
            idx_bytes = topk * 4  # pack as int32
            w_bytes = 0 if weights is None else topk * weights.element_size()

            off_x = 0
            cur = _align16(x_bytes)
            off_sf = cur
            if sfs is not None:
                cur += _align16(sf_bytes)
            off_idx = cur
            cur += _align16(idx_bytes)
            off_w = cur
            if weights is not None:
                cur += _align16(w_bytes)
            row_bytes = cur

            dev_idx = -1 if device.index is None else int(device.index)
            total_recv_bytes = world * t_max * row_bytes
            use_cache = ((t_max <= 64 or capturing) and total_recv_bytes <= 32 * 1024 * 1024) or (
                capturing and total_recv_bytes <= 128 * 1024 * 1024
            )
            use_large_cache = (
                (not use_cache)
                and (not capturing)
                and os.environ.get("DEEPINFER_MUSA_EP_CACHE_LARGE_SLAB", "1") != "0"
                and total_recv_bytes <= 450 * 1024 * 1024
            )
            if use_cache:
                send_slab = self._get_scratch(("send", t_max, row_bytes, dev_idx), (t_max, row_bytes), torch.uint8, device)
                recv_slab = self._get_scratch(("recv", world, t_max, row_bytes, dev_idx), (world, t_max, row_bytes), torch.uint8, device)
            elif use_large_cache:
                send_slab = self._get_grow_1d(("ep_large_send", dev_idx), t_max * row_bytes, torch.uint8, device).view(t_max, row_bytes)
                recv_slab = self._get_grow_1d(("ep_large_recv", dev_idx), total_recv_bytes, torch.uint8, device).view(world, t_max, row_bytes)
            else:
                send_slab = torch.empty((t_max, row_bytes), dtype=torch.uint8, device=device)
                recv_slab = torch.empty((world, t_max, row_bytes), dtype=torch.uint8, device=device)

            if device.type == "musa" and n_local <= 512:
                from deepinfer.musa_ops.kernels import mp31_gemm_musa

                if mp31_gemm_musa.is_available() and mp31_gemm_musa.ep_pack_slab_musa(
                    payload if local_t > 0 else None, x_bytes,
                    sfs if local_t > 0 else None, sf_bytes,
                    idx, topk,
                    weights if local_t > 0 else None, w_bytes,
                    send_slab, row_bytes,
                    off_x, off_sf, off_idx, off_w,
                    local_t, t_max,
                ):
                    dist.all_gather_into_tensor(recv_slab, send_slab, group=self.group)
                    n_tok = world * t_max
                    n_slots = n_tok * topk
                    counts = torch.empty((max(n_local, 1),), dtype=torch.int32, device=device)
                    if n_slots <= 4096 or (capturing and n_slots <= 16384):
                        tot_buf = self._get_scratch(("ep_tot", dev_idx), (1,), torch.int32, device)
                        ms_buf = self._get_scratch(("ep_ms", n_slots, dev_idx), (n_slots,), torch.int64, device)
                        mt_buf = self._get_scratch(("ep_mt", n_slots, dev_idx), (n_slots,), torch.int64, device)
                        blk_tmp = (
                            self._get_scratch(("ep_blk", n_local, dev_idx), (256 * n_local,), torch.int32, device)
                            if n_slots > 4096
                            else None
                        )
                    else:
                        if use_large_cache:
                            tot_buf = self._get_grow_1d(("ep_large_tot", dev_idx), 1, torch.int32, device)
                            blk_tmp = self._get_grow_1d(("ep_large_blk", dev_idx), 256 * n_local, torch.int32, device)
                        else:
                            tot_buf = torch.empty((1,), dtype=torch.int32, device=device)
                            blk_tmp = torch.empty((256 * n_local,), dtype=torch.int32, device=device)
                        ms_buf = torch.empty((n_slots,), dtype=torch.int64, device=device)
                        mt_buf = torch.empty((n_slots,), dtype=torch.int64, device=device)
                    # prefill CUDA-graph capture uses this branch too: allow the large n_slots (= world*t_max*topk)
                    # of captured prefill buckets while capturing (no .item() allowed inside graph capture).
                    zero_sync = ((explicit_no_sync and n_slots <= 512) or (capturing and n_slots <= 524288)) and os.environ.get("DEEPINFER_MUSA_EP_ZERO_SYNC", "1") != "0"
                    if n_slots > 0 and mp31_gemm_musa.ep_route_plan_musa(
                        recv_slab, off_idx, row_bytes,
                        n_tok, topk, rank, n_local, num_experts,
                        counts, tot_buf, blk_tmp, ms_buf, mt_buf,
                        fill_tail=zero_sync,
                    ):
                        if zero_sync:
                            rx_buf = self._get_scratch(("ep_rx", n_slots, tuple(payload.shape[1:]), payload.dtype, dev_idx), (n_slots, *payload.shape[1:]), payload.dtype, device)
                            rsf_buf = None if sfs is None else self._get_scratch(("ep_rsf", n_slots, tuple(sfs.shape[1:]), sfs.dtype, dev_idx), (n_slots, *sfs.shape[1:]), sfs.dtype, device)
                            rw_buf = None if weights is None else self._get_scratch(("ep_rw", n_slots, weights.dtype, dev_idx), (n_slots,), weights.dtype, device)
                            if not mp31_gemm_musa.ep_gather_from_slab_musa(
                                recv_slab, row_bytes,
                                off_x, x_bytes, off_sf, sf_bytes, off_w, w_bytes, topk,
                                ms_buf, mt_buf, rx_buf, rsf_buf, rw_buf, n_slots, total_mine_dev=tot_buf,
                            ):
                                raise RuntimeError("mp31_ep_gather_from_slab zero-sync unexpected fallback")
                            # Return fresh Tensor view wrappers so caller `.data = torch.Tensor()` releases
                            # never detach scratch storage from self._scratch.
                            recv_x = rx_buf.view_as(rx_buf)
                            recv_sf = None if rsf_buf is None else rsf_buf.view_as(rsf_buf)
                            recv_w = None if rw_buf is None else rw_buf.view_as(rw_buf)
                            mine_slots = ms_buf.view_as(ms_buf)
                            mine_tok = mt_buf.view_as(mt_buf)
                        else:
                            total_mine = int(tot_buf.item())
                            if total_mine == 0:
                                recv_x = torch.empty((0, *payload.shape[1:]), dtype=payload.dtype, device=device)
                                recv_sf = None if sfs is None else torch.empty((0, *sfs.shape[1:]), dtype=sfs.dtype, device=device)
                                recv_w = None if weights is None else torch.empty((0,), dtype=weights.dtype, device=device)
                                mine_tok = torch.empty((0,), dtype=torch.int64, device=device)
                                mine_slots = torch.empty((0,), dtype=torch.int64, device=device)
                            else:
                                mine_slots = ms_buf[:total_mine].clone() if n_slots <= 4096 else ms_buf[:total_mine]
                                mine_tok = mt_buf[:total_mine].clone() if n_slots <= 4096 else mt_buf[:total_mine]
                                recv_x = torch.empty((total_mine, *payload.shape[1:]), dtype=payload.dtype, device=device)
                                recv_sf = None if sfs is None else torch.empty((total_mine, *sfs.shape[1:]), dtype=sfs.dtype, device=device)
                                recv_w = None if weights is None else torch.empty((total_mine,), dtype=weights.dtype, device=device)
                                if not mp31_gemm_musa.ep_gather_from_slab_musa(
                                    recv_slab, row_bytes,
                                    off_x, x_bytes, off_sf, sf_bytes, off_w, w_bytes, topk,
                                    mine_slots, mine_tok, recv_x, recv_sf, recv_w, total_mine,
                                ):
                                    raise RuntimeError("mp31_ep_gather_from_slab unexpected fallback")
                        if not use_cache and not use_large_cache:
                            del send_slab, recv_slab
                        out = (recv_x, recv_sf) if is_tuple else recv_x
                        return self._finish(
                            out, None, recv_w, counts, stats, local_t,
                            slot_owner=None, owned_slots=mine_slots, topk=topk,
                            group=self.group, t_max=t_max, world=world, mine_tok=mine_tok,
                        )

            if local_t < t_max:
                send_slab[local_t:].zero_()
                send_slab[local_t:, off_idx : off_idx + idx_bytes].fill_(0xFF)
            if local_t > 0:
                if x_bytes > 0:
                    send_slab[:local_t, off_x : off_x + x_bytes].copy_(_to_u8_rows(payload, local_t, x_bytes))
                if sfs is not None and sf_bytes > 0:
                    send_slab[:local_t, off_sf : off_sf + sf_bytes].copy_(_to_u8_rows(sfs, local_t, sf_bytes))
                if idx_bytes > 0:
                    send_slab[:local_t, off_idx : off_idx + idx_bytes].copy_(
                        idx.to(torch.int32).contiguous().view(torch.uint8).reshape(local_t, idx_bytes)
                    )
                if weights is not None and w_bytes > 0:
                    send_slab[:local_t, off_w : off_w + w_bytes].copy_(_to_u8_rows(weights, local_t, w_bytes))

            dist.all_gather_into_tensor(recv_slab, send_slab, group=self.group)
            flat_recv = recv_slab.reshape(world * t_max, row_bytes)
            all_x = (
                flat_recv[:, off_x : off_x + x_bytes]
                .contiguous()
                .view(payload.dtype)
                .reshape(world * t_max, *payload.shape[1:])
            )
            all_sf = (
                None
                if sfs is None
                else flat_recv[:, off_sf : off_sf + sf_bytes]
                .contiguous()
                .view(sfs.dtype)
                .reshape(world * t_max, *sfs.shape[1:])
            )
            all_idx = (
                flat_recv[:, off_idx : off_idx + idx_bytes]
                .contiguous()
                .view(torch.int32)
                .reshape(world * t_max, topk)
                .to(torch.int64)
            )
            all_w = (
                None
                if weights is None
                else flat_recv[:, off_w : off_w + w_bytes]
                .contiguous()
                .view(weights.dtype)
                .reshape(world * t_max, topk)
            )
            if not use_cache:
                del send_slab, recv_slab, flat_recv
        else:
            t_max = local_t
            all_x = payload
            all_sf = None if sfs is None else sfs.contiguous()
            all_idx = idx.to(torch.int64)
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
            dev_idx = -1 if x.device.index is None else int(x.device.index)
            if (
                os.environ.get("DEEPINFER_MUSA_EP_BF16_COMBINE", "1") != "0"
                and x.device.type == "musa"
                and handle.world * handle.t_max > 64
                and x.dtype == torch.bfloat16
                and x.ndim == 2
            ):
                from deepinfer.musa_ops.kernels import mp31_gemm_musa

                n_tot = handle.world * handle.t_max
                h_dim = int(x.shape[1])
                use_fast_cache = n_tot * h_dim * 2 <= 768 * 1024 * 1024
                work_elems = n_tot * 9 + 1
                work_i32 = (
                    self._get_scratch(("comb_work", n_tot, dev_idx), (work_elems,), torch.int32, x.device)
                    if work_elems <= 32 * 1024 * 1024
                    else torch.empty((work_elems,), dtype=torch.int32, device=x.device)
                )
                partial_bf16 = (
                    self._get_scratch(("comb_pbf16", n_tot, h_dim, dev_idx), (n_tot, *x.shape[1:]), torch.bfloat16, x.device)
                    if use_fast_cache
                    else torch.empty((n_tot, *x.shape[1:]), dtype=torch.bfloat16, device=x.device)
                )
                used_fast_bf16 = mp31_gemm_musa.ep_combine_scatter_add_bf16_fast_musa(x, handle.mine_tok, work_i32, partial_bf16)
                if not used_fast_bf16:
                    use_bf16_cache = n_tot * h_dim * 4 <= 256 * 1024 * 1024
                    if use_bf16_cache:
                        partial_f32 = self._get_scratch(("comb_pf32", n_tot, h_dim, dev_idx), (n_tot, *x.shape[1:]), torch.float32, x.device)
                    else:
                        partial_f32 = torch.empty((n_tot, *x.shape[1:]), dtype=torch.float32, device=x.device)
                    used_fast_bf16 = mp31_gemm_musa.ep_combine_scatter_add_bf16_large_musa(x, handle.mine_tok, partial_f32, partial_bf16)
                    if not use_bf16_cache:
                        del partial_f32
                if used_fast_bf16:
                    my_out_bf16 = torch.empty((handle.t_max, *x.shape[1:]), dtype=torch.bfloat16, device=x.device)
                    dist.reduce_scatter_tensor(
                        my_out_bf16,
                        partial_bf16.view(handle.world, handle.t_max, *x.shape[1:]),
                        op=dist.ReduceOp.SUM,
                        group=handle.group,
                    )
                    if not use_fast_cache:
                        del partial_bf16
                    if n == 0:
                        return x.new_empty((0, *x.shape[1:])), None
                    my_slice = my_out_bf16[:n]
                    out_fast = torch.empty((n, x.shape[1]), dtype=torch.bfloat16, device=x.device)
                    if mp31_gemm_musa.ep_combine_finalize_bf16_musa(my_slice, bias, out_fast):
                        return out_fast, None
                    res = (my_slice.float() + bias.float()).to(x.dtype) if bias is not None else my_slice
                    return (res.clone() if res.data_ptr() == my_out_bf16.data_ptr() else res), None
                if not use_fast_cache:
                    del partial_bf16

            comb_bytes = handle.world * handle.t_max * math.prod(x.shape[1:]) * 4
            use_cache = handle.t_max <= 64 and comb_bytes <= 32 * 1024 * 1024
            if use_cache:
                partial_all = self._get_scratch(
                    ("comb_all", handle.world, handle.t_max, tuple(x.shape[1:]), dev_idx),
                    (handle.world * handle.t_max, *x.shape[1:]),
                    torch.float32,
                    x.device,
                )
                my_out = self._get_scratch(
                    ("comb_out", handle.t_max, tuple(x.shape[1:]), dev_idx),
                    (handle.t_max, *x.shape[1:]),
                    torch.float32,
                    x.device,
                )
            else:
                partial_all = torch.empty((handle.world * handle.t_max, *x.shape[1:]), dtype=torch.float32, device=x.device)
                my_out = torch.empty((handle.t_max, *x.shape[1:]), dtype=torch.float32, device=x.device)

            used_fast_scatter = False
            if x.device.type == "musa" and handle.world * handle.t_max <= 64 and x.dtype == torch.bfloat16 and x.ndim == 2:
                from deepinfer.musa_ops.kernels import mp31_gemm_musa

                used_fast_scatter = mp31_gemm_musa.ep_combine_scatter_add_f32_musa(x, handle.mine_tok, partial_all)
            if not used_fast_scatter:
                partial_all.zero_()
                if x.shape[0] > 0:
                    valid_m = (handle.mine_tok >= 0) & (handle.mine_tok < partial_all.shape[0])
                    if torch.cuda.is_current_stream_capturing() or valid_m.all():
                        partial_all.index_add_(0, handle.mine_tok, x.float())
                    elif valid_m.any():
                        partial_all.index_add_(0, handle.mine_tok[valid_m], x[valid_m].float())

            dist.reduce_scatter_tensor(
                my_out,
                partial_all.view(handle.world, handle.t_max, *x.shape[1:]),
                op=dist.ReduceOp.SUM,
                group=handle.group,
            )
            if not use_cache:
                del partial_all
            if n == 0:
                return x.new_empty((0, *x.shape[1:])), None
            my_slice = my_out[:n]
            if my_slice.device.type == "musa" and x.dtype == torch.bfloat16 and x.ndim == 2:
                from deepinfer.musa_ops.kernels import mp31_gemm_musa

                out_fast = torch.empty((n, x.shape[1]), dtype=torch.bfloat16, device=x.device)
                if mp31_gemm_musa.ep_combine_finalize_bf16_musa(my_slice, bias, out_fast):
                    return out_fast, None
            res = my_slice + bias.float() if bias is not None else my_slice
            out = res.to(x.dtype)
            if out.data_ptr() == my_out.data_ptr():
                out = out.clone()
            return out, None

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
