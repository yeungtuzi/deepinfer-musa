"""T13Z/T14C: ``gather_engram_tokens_zos`` reached through its interface entry on the MUSA backend.

The entry is routed to ``musa/spec_ops.gather_engram_tokens_zos_host`` by ``musa/gather_patch.py`` because the
kernel had no MUSA device implementation (T14A disproved the earlier "closure write dropped" reading).  The
test therefore drives the same function the decode path calls, feeds it on-device inputs, and compares against
the repo's ``_ref``.  T14C adds: the host path now takes ``nextn`` from the caller's ``max_seqlen_q`` (not from
``win_compressed.shape[1]``), and ``n_seq == 0`` must leave the output untouched.
"""

import pytest
import torch

import deepinfer.model_executor.layers.tilelang_ops.ops as _ops  # noqa: F401  (installs the MUSA import shims)
from deepinfer.model_executor.layers.tilelang_ops import ops
from deepinfer.model_executor.layers.tilelang_ops.gather_engram_tokens_zos import (
    gather_engram_tokens_zos,
    gather_engram_tokens_zos_ref,
)
from deepinfer.model_executor.layers.tilelang_ops.musa.spec_ops import gather_engram_tokens_zos_host

pytest.importorskip("torch_musa")
torch.musa.set_device(0)
torch.musa.synchronize()

DEV = "musa" if torch.musa.is_available() else "cpu"


def _i32(shape, lo, hi, seed):
    # Draw on the host and copy over: a ``torch.Generator`` reused across calls fails late in a full
    # ``tests/musa`` run (``musaMap`` range already mapped, T14C §6) and the global-default variant still
    # failed intermittently, so this module keeps every draw off the device.
    g = torch.Generator()  # host generator: no device RNG state to collide with other modules
    return torch.randint(lo, hi, shape, generator=g.manual_seed(seed), dtype=torch.int32).to(DEV)


def _case(nextn, max_ngram_size, old_ratio, accepted_shuffle=True):
    n_seq, prev_n_seq, vocab = 64, 96, 1000  # prev_n_seq >= n_old: every remap index is a live previous request
    max_seqlen_q = 1 + nextn
    window_size = nextn + max_ngram_size - 1

    seqlens_q = _i32((n_seq,), 1, max_seqlen_q + 1, 71)
    cu_seqlens_q = seqlens_q.cumsum(0, dtype=torch.int32)
    total_q = int(seqlens_q.sum().item())

    remap = torch.full((n_seq,), -1, dtype=torch.int32, device=DEV)
    n_old = int(n_seq * old_ratio)
    if n_old > 0:  # old sequences map to distinct previous requests
        remap[:n_old] = torch.arange(n_old, dtype=torch.int32, device=DEV)

    win_compressed = _i32((n_seq, window_size), 0, vocab, 74)
    win_compressed[::3, window_size - 1] = -1  # image sentinel: the cut-off branch must be observable
    curr_fresh = _i32((n_seq, max_seqlen_q), 0, vocab, 75)
    prev_sampled = _i32((prev_n_seq,), 0, vocab, 76)
    prev_predict = _i32((prev_n_seq, max(nextn, 1)), 0, vocab, 77)[:, :nextn]
    prev_accepted = _i32((prev_n_seq,), 0, max(nextn, 0) + 1, 78)
    if accepted_shuffle and nextn:  # differing accepted counts: `base = window_size - num_reject` must move
        prev_accepted[::4] = nextn
    lookup = _i32((vocab,), 0, vocab, 79)

    inputs = (win_compressed, curr_fresh, prev_sampled, prev_predict, prev_accepted, remap, lookup,
              seqlens_q, cu_seqlens_q)
    kwargs = dict(max_seqlen_q=max_seqlen_q, max_ngram_size=max_ngram_size,
                  engram_compressed_pad_token=2, image_sentinel=-1)
    return inputs, kwargs, total_q


@pytest.mark.parametrize("nextn,max_ngram_size", [(0, 3), (1, 3), (5, 3), (5, 4)])

@pytest.mark.parametrize("old_ratio", [0.0, 0.5, 1.0])
def test_gather_engram_tokens_zos_interface(nextn, max_ngram_size, old_ratio):
    inputs, kwargs, total_q = _case(nextn, max_ngram_size, old_ratio)
    out = torch.full((total_q, max_ngram_size), -7, dtype=torch.int32, device=DEV)
    gather_engram_tokens_zos(*inputs, out, **kwargs)
    got = out.cpu()

    want = gather_engram_tokens_zos_ref(*[t.cpu() for t in inputs], total_q, **kwargs)
    assert got.shape == want.shape
    assert int((got == -7).sum()) == 0, "the host implementation must fill every output slot"
    assert torch.equal(got, want)


def test_gather_engram_tokens_zos_max_seqlen_q_is_the_callers():
    """``max_seqlen_q`` is the caller's, not the window width (T14C §3).

    Two discriminating inputs:

    * ``prev_num_accepted_tokens`` is state left by the previous batch, so on a random draw most entries are
      already at their ceiling and ``base = window_size - num_reject`` does not move; setting the sequence-0
      target to 0 shifts ``base`` by ``nextn`` and must change that row's ``j < r`` slots;
    * a neighbouring ``max_seqlen_q`` (7 against the caller's 6) must **not** change the result.
    """
    inputs, kwargs, total_q = _case(nextn=5, max_ngram_size=3, old_ratio=1.0)
    ref = gather_engram_tokens_zos_ref(*[t.cpu() for t in inputs], total_q, **kwargs)
    out = torch.full((total_q, kwargs["max_ngram_size"]), -7, dtype=torch.int32, device=DEV)
    gather_engram_tokens_zos(*inputs, out, **kwargs)
    assert torch.equal(out.cpu(), ref), "caller max_seqlen_q=6"

    moved = inputs[4].clone()
    seq0_target = int(inputs[5][0])  # remap[0] -> the previous request row seq 0 reads
    moved[seq0_target] = 0
    inputs2 = (*inputs[:4], moved, *inputs[5:])
    ref2 = gather_engram_tokens_zos_ref(*[t.cpu() for t in inputs2], total_q, **kwargs)
    assert not torch.equal(ref2, ref), "moving num_reject must move the read window"
    out2 = torch.full_like(out, -7)
    gather_engram_tokens_zos(*inputs2, out2, **kwargs)
    assert torch.equal(out2.cpu(), ref2)

    out3 = torch.full_like(out, -7)
    with pytest.raises(ValueError, match="window_size"):
        gather_engram_tokens_zos(*inputs, out3, **dict(kwargs, max_seqlen_q=7))  # window would be 8, is 7
    assert int((out3 == -7).sum()) == out3.numel(), "a rejected call must not write"
    # the derivation T13Z used (nextn from the window width) agrees here only because the caller's
    # max_seqlen_q happens to be consistent with it; that equality is what this test pins.
    assert kwargs["max_seqlen_q"] - 1 + kwargs["max_ngram_size"] - 1 == inputs[0].shape[1]


def test_gather_engram_tokens_zos_rejects_window_mismatch():
    """A window width that does not follow ``max_seqlen_q`` is a caller error, not something to paper over."""
    inputs, kwargs, total_q = _case(nextn=5, max_ngram_size=3, old_ratio=0.5)
    bad = torch.zeros((4, kwargs["max_ngram_size"]), dtype=torch.int32, device=DEV)  # wrong window width
    with pytest.raises(ValueError, match="win_compressed.shape\\[1\\]"):
        gather_engram_tokens_zos_host(bad, *inputs[1:], torch.zeros((4, kwargs["max_ngram_size"]), dtype=torch.int32,
                                                                    device=DEV), **kwargs)


def test_gather_engram_tokens_zos_empty():
    """``n_seq == 0``: the interface entry fills nothing and leaves the caller's output bit-identical.

    ``total_q`` is the output's first extent and is independent of ``n_seq`` (``cuda/...:13-27``), so a padded
    output with rows is the case that matters: the loop has no sequence to visit and must not touch it.
    """
    win = torch.zeros((0, 7), dtype=torch.int32, device=DEV)
    empty = torch.zeros((0,), dtype=torch.int32, device=DEV)
    lookup = torch.zeros((1,), dtype=torch.int32, device=DEV)
    padded = torch.full((4, 3), -7, dtype=torch.int32, device=DEV)
    kernel = lambda out: gather_engram_tokens_zos(  # noqa: E731 - one call shape, two outputs
        win, torch.zeros((0, 6), dtype=torch.int32, device=DEV), empty, torch.zeros((0, 5), dtype=torch.int32, device=DEV),
        empty, empty, lookup, empty, empty, out,
        max_seqlen_q=6, max_ngram_size=3, engram_compressed_pad_token=2, image_sentinel=-1)
    kernel(padded)
    assert torch.equal(padded.cpu(), torch.full((4, 3), -7, dtype=torch.int32)), "empty input must not write"
    zero_out = torch.zeros((0, 3), dtype=torch.int32, device=DEV)  # and the zero-row output form
    kernel(zero_out)
    assert zero_out.numel() == 0


def test_gather_engram_tokens_zos_tl_refuses():
    """The ``*_tl`` factory itself has no device implementation (docs/musa/T14C_REVIEW_FIXES.md §3)."""
    with pytest.raises(RuntimeError, match="unavailable on MUSA"):
        ops.gather_engram_tokens_zos_tl(2, 3, 2, -1)(*[torch.zeros(1, dtype=torch.int32, device=DEV)] * 10)
