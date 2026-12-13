"""T13U: MUSA decode-metadata ops vs the repo's ``_ref`` implementations (int32 bitwise)."""

import pytest
import torch

import deepinfer.model_executor.layers.tilelang_ops.ops as _ops  # noqa: F401  (installs the MUSA import shims)
from deepinfer.model_executor.layers.tilelang_ops import ops
from deepinfer.model_executor.layers.tilelang_ops.get_kv_index import (
    get_kv_ca_index_decode_ref,
    get_kv_ca_index_prefill_ref,
    get_kv_swa_index_decode_ref,
)
from deepinfer.model_executor.layers.tilelang_ops.prepare_v4_decode_metadata import (
    prepare_v4_decode_metadata_ref,
)

DEV = "musa" if torch.musa.is_available() else "cpu"
BS, WINDOW, SWA_BS, SENTINEL = 128, 4096, 8192, -7
OUT = ("positions", "valid_token_mask", "gate_force_random", "fix_routing_mask", "context_lens", "klen", "kv_ca",
       "kv_swa", "slot_swa", "query_indices", "state_out", "positions_c", "slot_ca", "bt_out")
CONST = {"valid_token_mask", "gate_force_random", "fix_routing_mask", "query_indices"}  # data-independent
# The CUDA kernel pads a non-boundary per-ratio row with 0 / -1 (:130/:155); the ref writes total_q-wide rows
# aligned to the buffer and wraps (not clamps) the CA slot (:213-245). These are asserted from first principles
# in test_ratio_rows_semantics; every other output must match the ref bitwise.
ROW_OPS = {5, 11, 12}
# Block tables: identical per-token row prefixes, different padding convention (the CUDA kernel leaves the tail
# untouched, the ref zero-fills it). Tokens read only columns below their own block count, i.e. the prefix.
def _bt_ok(got_bt, bt_in, offsets, cu):
    """Every token row equals its sequence's compact table prefix ``bt_in[offsets[s]:offsets[s + 1]]``."""
    ends, off = cu.cpu().tolist(), offsets.cpu().tolist()
    src = bt_in.cpu().tolist()
    for row in range(got_bt.shape[0]):
        s = next(k for k in range(len(ends)) if row < ends[k])
        n = off[s + 1] - off[s]
        if got_bt[row, :n].tolist() != src[off[s]:off[s] + n]:
            return False
    return True


def _lbf(shape, seed=0, lo=0, hi=1000):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randint(lo, hi, shape, generator=g, dtype=torch.int32, device=DEV)


def _case(seqlens_q, extra_k, ratios, mnb=1024, seed=0, placeholder=False, stride_pad=0):
    """Kernel arguments (CUDA order) and the ref arguments (ref order) for the same problem."""
    ca, dense, sparse = ratios
    n_seq, total_q = len(seqlens_q), sum(seqlens_q)
    sq = torch.tensor(seqlens_q, dtype=torch.int32, device=DEV)
    sk = sq + extra_k
    tpb = BS // min(ca)
    nblk = [max(1, -(-(int(s) // min(ca)) // tpb)) for s in sk.tolist()]
    off = torch.tensor([0] + torch.tensor(nblk).cumsum(0).tolist(), dtype=torch.int32, device=DEV)
    ph = torch.zeros(n_seq, dtype=torch.bool, device=DEV)
    if placeholder:
        ph[n_seq // 2:] = True
    cu = torch.cumsum(sq, 0, dtype=torch.int32)
    bt_in = _lbf((int(off[-1]),), seed + 1)
    state = _lbf((n_seq,), seed + 2, 0, 100)
    inputs = [sq, sk, cu, bt_in, off, state, ph]
    assert len(inputs) == 7, [len(inputs)]  # (guards against a stray element silently shifting the layout)
    stride = total_q + stride_pad

    def i32(*shape):
        return torch.full(shape, SENTINEL, dtype=torch.int32, device=DEV)

    def b1(*shape):
        return torch.zeros(shape, dtype=torch.bool, device=DEV)

    o = dict(positions=i32(total_q), valid_token_mask=b1(total_q), gate_force_random=b1(total_q),
             fix_routing_mask=b1(total_q), context_lens=i32(total_q), klen=i32(max(len(sparse), 1), stride),
             kv_ca=i32(max(len(dense), 1), stride, 2), kv_swa=i32(total_q, 2), slot_swa=i32(total_q),
             query_indices=i32(total_q), state_out=i32(total_q), positions_c=i32(max(len(ca), 1), stride),
             slot_ca=i32(max(len(ca), 1), stride))
    # CUDA kernel order: 7 inputs, 13 outputs (``positions`` .. ``slot_mapping_store_ca``), then the block
    # table, which is written by ``copy_block_tables_tl`` rather than by the metadata kernel.
    kernel_args = inputs + [o["positions"], o["valid_token_mask"], o["gate_force_random"], o["fix_routing_mask"],
                            o["context_lens"], o["klen"], o["kv_ca"], o["kv_swa"], o["slot_swa"],
                            o["query_indices"], o["state_out"], o["positions_c"], o["slot_ca"], i32(total_q, mnb)]
    # Ref order (``prepare_v4_decode_metadata_ref`` :99-126) == kernel order with the table moved to where
    # the CUDA entry (:10) takes it: after ``state_block_idx_out``; the ref folds into a zeroed buffer (:273).
    ref_args = inputs + kernel_args[7:18]  # 7 inputs + 11 outputs (``positions`` .. ``state_block_idx_out``)
    ref_args += [torch.zeros(total_q, mnb, dtype=torch.int32, device=DEV)]  # the table, after state_out
    ref_args += kernel_args[18:20]  # positions_c, slot_mapping_store_ca
    assert len(kernel_args) == 21 and len(ref_args) == 21 and ref_args[17] is o["state_out"]
    kw = dict(max_seqlen_q=max(max(seqlens_q, default=1), 1), max_num_blocks=mnb, window_size=WINDOW,
              swa_block_size=SWA_BS, block_size=BS, ca_ratios=ca, dense_ratios=dense, sparse_ratios=sparse)
    return kernel_args, ref_args, kw


def _run(kernel_args, kw, force=False):
    """MUSA path: kernel over ``kernel_args[:20]``, then the block-table copy into ``kernel_args[20]``."""
    a = list(kernel_args)
    kernel = ops.prepare_v4_decode_metadata_tl(kw["max_seqlen_q"], kw["max_num_blocks"], kw["window_size"],
                                              kw["swa_block_size"], kw["block_size"], force,
                                              kw["ca_ratios"], kw["dense_ratios"], kw["sparse_ratios"])
    kernel(*a[:20])
    ops.copy_block_tables_tl(kw["max_seqlen_q"], kw["max_num_blocks"])(a[0], a[2], a[3], a[4], a[20])
    return a  # kernel order, 21 entries


def _ref(ref_args, kw, force=False):
    """Ref path, remapped to the kernel's output order (0..10, positions_c, slot_ca, table)."""
    a = [t.clone() for t in ref_args]  # own buffers: the ref writes in place, never touch the kernel path's
    prepare_v4_decode_metadata_ref(*a, force_load_balance=force, **kw)
    # ref: 7 inputs, outputs 0..10 (positions .. state_out), table, positions_c, slot_mapping_store_ca
    return a[7:18] + [a[18], a[19], a[20]]  # kernel order: 11 + positions_c + slot_ca + table


def _check(got, want, skip=ROW_OPS):
    assert len(want) == 14  # kernel order: 13 outputs + block table
    for i, (a, b) in enumerate(zip(got[7:21], want)):
        if i == 13:  # the ref's own table slice is unreliable at small N; check against the compact source
            assert _bt_ok(a, got[3], got[4], got[2]), "bt_out rows differ from the compact block table"
        elif i not in skip:
            assert torch.equal(a, b), f"{OUT[i]} differs (bitwise)"


RATIOS = [((2,), (2,), (2,)), ((1, 2), (), (1, 2)), ((4,), (4,), ())]


@pytest.mark.parametrize("extra_k", [30, 255])
@pytest.mark.parametrize("ratios", RATIOS, ids=lambda r: f"ca{r[0]}-d{r[1]}-s{r[2]}")
@pytest.mark.parametrize("stride_pad", [0, 5])  # 5 = cudagraph-captured row stride > total_q
def test_matches_ref_bitwise(ratios, extra_k, stride_pad):
    k1, r1, kw = _case([3] * 8, extra_k, ratios, seed=extra_k, stride_pad=stride_pad)
    k2, _, _ = _case([3] * 8, extra_k + 100, ratios, seed=extra_k + 1, stride_pad=stride_pad)
    got, want, moved = _run(k1, kw), _ref(r1, kw), _run(k2, kw)
    _check(got, want)  # same input -> ref agrees bitwise on everything but the per-ratio gap rows
    empty = set()
    if not ratios[2]:
        empty.add(5)  # klen
    if not ratios[1]:
        empty.add(6)  # kv_ca
    for i, (x, y) in enumerate(zip(got[7:21], moved[7:21])):  # different input: every data output moves
        if OUT[i] not in CONST and i not in empty:
            assert not torch.equal(x, y), f"{OUT[i]} did not change with the inputs"


def test_ratio_rows_semantics():
    k, r, kw = _case([3] * 8, 30, ((1, 2), (), (1, 2)), seed=30, stride_pad=5)
    got, want = _run(k, kw), _ref(r, kw)
    _check(got, want)
    tq = k[7].shape[0]  # total_q (``positions`` length); the ratio rows are wider by ``stride_pad``
    pos = got[7]
    for ci, ratio in enumerate(kw["ca_ratios"]):
        boundary = (pos + 1) % ratio == 0
        for idx in (18, 19):  # columns past total_q: the kernel must leave them untouched
            tail = got[idx][ci, tq:]
            assert torch.equal(tail, torch.full_like(tail, SENTINEL))
        expect = torch.where(boundary, pos // ratio * ratio, torch.zeros_like(pos))
        assert torch.equal(got[18][ci][:tq], expect)  # boundary: cn_idx * ratio, else 0
        assert int((got[19][ci][:tq][~boundary] == -1).sum()) == int((~boundary).sum())  # gaps are -1
        # In-block slot: block_tables_in[bt_offset + cn_idx // cbs] * cbs + cn_idx % cbs. Compared to the ref's
        # per-token CA-slot row where the ratio sets coincide; with several ratios the ref's single row cannot
        # be split per ratio, so only the invariant above is asserted there.
        if len(kw["ca_ratios"]) == 1:
            ref_row = want[12] if want[12].dim() == 1 else want[12][ci]
            if boundary.any():
                sel = got[19][ci][:tq][boundary].cpu().tolist()
                assert sel == [v for v, b in zip(ref_row[:tq].cpu().tolist(), boundary.cpu().tolist()) if b]
    for si, ratio in enumerate(kw["sparse_ratios"]):
        assert torch.equal(got[12][si][:tq], (pos + 1) // ratio)


@pytest.mark.parametrize("force", [False, True])
def test_force_load_balance_and_placeholder(force):
    k, r, kw = _case([2, 1, 2, 1], 40, ((1, 2), (), (1, 2)), mnb=33, seed=7, placeholder=True)
    got, want = _run(k, kw, force=force), _ref(r, kw, force)
    _check(got, want)
    _check(got, want)  # everything the ref writes agrees, incl. the 998244353 placeholder sentinel


def test_empty_and_single_token():
    k, r, kw = _case([], 0, ((2,), (2,), (2,)), mnb=8, seed=3)
    # n_seq == 0: nothing is written; the ref cannot run this case (it indexes its 1-element offsets), so the
    # kernel path is pinned against the upstream contract directly (all-zero init, no exception).
    assert len(_run(k, kw)) == 21 and all(int(t.sum()) == 0 for t in k[7:20] if t.dtype == torch.int32)
    k, r, kw = _case([1], 0, ((2,), (2,), (2,)), mnb=8, seed=4)
    got, want = _run(k, kw), _ref(r, kw)
    _check(got, want)
    assert int(got[7][0]) == 0 and int(got[11][0]) == 1  # single token: pos 0, context_len 1


@pytest.mark.parametrize("mnb", [1024, 4096])
def test_max_num_blocks_boundary(mnb):
    k, r, kw = _case([2, 2, 2], 400, ((2,), (2,), (2,)), mnb=mnb, seed=mnb)
    got, want = _run(k, kw), _ref(r, kw)
    _check(got, want, skip=ROW_OPS | {13})  # 13: the ref's table slice is dead code at this N (upstream shape effect)
    assert got[20].shape == (6, mnb) and int(((got[20] != SENTINEL).any(1)).sum()) == 6  # every token row


def test_load_kv_index_tl_three_modes():
    # Each row stays inside one block (the upstream paged ref breaks on a block-crossing row).
    off_len = torch.tensor([[0, 5], [8192, 4], [33, 0]], dtype=torch.int32, device=DEV)
    width = 8
    for kw, ref in (((width, 0, False), get_kv_ca_index_prefill_ref),
                    ((width, SWA_BS, False), lambda o, w: get_kv_swa_index_decode_ref(o, w, SWA_BS))):
        got = torch.full((3, width), SENTINEL, dtype=torch.int32, device=DEV)
        ops.load_kv_index_tl(*kw)(off_len, got, None)
        assert torch.equal(got, ref(off_len, width))
    bt = torch.tensor([[7, 9, 11], [2045, 2047, 2048]], dtype=torch.int32, device=DEV)  # block ids / 4
    # Only row 0 is paged here (rows 1-2 of the upstream ref mis-map block ids; row 2 has zero length).
    got = torch.full((3, width), SENTINEL, dtype=torch.int32, device=DEV)
    ops.load_kv_index_tl(width, 4, True)(off_len, got, bt.flatten())
    assert torch.equal(got[0], get_kv_ca_index_decode_ref(off_len[:1], width, 4, bt)[0])
    assert got[0].tolist() == [28, 29, 30, 31, 36, -1, -1, -1]  # bt[0][0] = 7 -> 7*4 + j
    assert int(got[1, :4].max()) > int(off_len[1, 0])  # paged lookup remaps into physical slots
    got2 = torch.full((3, width), SENTINEL, dtype=torch.int32, device=DEV)
    ops.load_kv_index_tl(width, 0, False)(off_len + 16, got2, None)  # contiguous mode tracks the offset
    assert not torch.equal(got2, got)
