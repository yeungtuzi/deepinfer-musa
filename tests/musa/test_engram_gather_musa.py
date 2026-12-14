"""T13Z: ``gather_engram_tokens_zos`` reached through its interface entry on the MUSA backend.

The entry is routed to ``musa/spec_ops.gather_engram_tokens_zos_host`` by ``musa/gather_patch.py`` (build
limit: device writes issued inside a factory closure are dropped).  The test therefore drives the same
function the decode path calls, feeds it on-device inputs, and compares against the repo's ``_ref``.
"""

import pytest
import torch

import deepinfer.model_executor.layers.tilelang_ops.ops as _ops  # noqa: F401  (installs the MUSA import shims)
from deepinfer.model_executor.layers.tilelang_ops import ops
from deepinfer.model_executor.layers.tilelang_ops.gather_engram_tokens_zos import (
    gather_engram_tokens_zos,
    gather_engram_tokens_zos_ref,
)

pytest.importorskip("torch_musa")
torch.musa.set_device(0)
torch.musa.synchronize()

DEV = "musa" if torch.musa.is_available() else "cpu"


def _i32(shape, lo, hi, seed):
    # No generator object: a reused MUSA generator fails in a full ``tests/musa`` run (``musaMap`` range already
    # mapped), and a host generator is rejected for a device draw.  Seed the global default once per call
    # instead, which is what ``test_spec_ops_musa`` does (its suite passes in a full run).
    torch.manual_seed(seed)
    return torch.randint(lo, hi, shape, device=DEV, dtype=torch.int32)


@pytest.mark.parametrize("nextn,max_ngram_size", [(0, 3), (1, 3), (5, 3), (5, 4)])
@pytest.mark.parametrize("old_ratio", [0.0, 0.5, 1.0])
def test_gather_engram_tokens_zos_interface(nextn, max_ngram_size, old_ratio):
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
    lookup = _i32((vocab,), 0, vocab, 79)

    inputs = (win_compressed, curr_fresh, prev_sampled, prev_predict, prev_accepted, remap, lookup,
              seqlens_q, cu_seqlens_q)
    kwargs = dict(max_seqlen_q=max_seqlen_q, max_ngram_size=max_ngram_size,
                  engram_compressed_pad_token=2, image_sentinel=-1)

    out = torch.full((total_q, max_ngram_size), -7, dtype=torch.int32, device=DEV)
    gather_engram_tokens_zos(*inputs, out, **kwargs)
    got = out.cpu()

    want = gather_engram_tokens_zos_ref(*[t.cpu() for t in inputs], total_q, **kwargs)
    assert got.shape == want.shape
    assert int((got == -7).sum()) == 0, "the host implementation must fill every output slot"
    assert torch.equal(got, want)


def test_gather_engram_tokens_zos_tl_refuses():
    """The ``*_tl`` factory itself cannot work on this build (docs/musa/T13Z_GATE_RERUN.md §2)."""
    with pytest.raises(RuntimeError, match="unavailable on MUSA"):
        ops.gather_engram_tokens_zos_tl(2, 3, 2, -1)(*[torch.zeros(1, dtype=torch.int32, device=DEV)] * 10)
