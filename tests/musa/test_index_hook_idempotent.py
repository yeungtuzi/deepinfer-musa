# SPDX-License-Identifier: Apache-2.0
"""T13P: ``MQA._get_sparse_prefill_metadata`` on a cache hit has to state the ids again.

T13k stashed them after the ``if schedule_key not in sparse_cache`` block, so a hit read
``absolute_candidate_blocks`` before it was bound. ``importorskip`` keeps the case off hosts without
torch or the MUSA replacement package; no accelerator is touched.
"""
from __future__ import annotations

import inspect

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")  # the replacement package imports torch_musa
index_attn = pytest.importorskip("deepinfer.model_executor.models.v4_modules.index_attn")
from deepinfer.musa_ops.shims import deep_gemm_shim as dg  # noqa: E402


class _Meta:                     # InputMetadataV4 as the prefill path reads it: ks/ke per ratio
    def __init__(self, ks, ke): self.ks, self.ke = {"4": ks}, {"4": ke}


class _Runtime:                  # CrossLayerRuntime as the prefill path reads it
    def __init__(self, blocks): self.block_candidate_idxs, self.candidate_mqa_schedule_metadata = blocks, {}


def _ids(first=False):  # ids as ints (this build cannot list its tensors); True: the first schedule's
    return [int(v) for v in (dg._mqa_cand(first) if first else dg._MQA_CAND[0]).reshape(-1).tolist()]


def _call(meta: _Meta, runtime: _Runtime, chunk: slice) -> torch.Tensor:
    mqa = object.__new__(index_attn.MQA)        # the hooks are module-level: no in-layer state
    mqa.ratio_key = "4"
    return index_attn.MQA._get_sparse_prefill_metadata(
        mqa, torch.float8_e4m3fn, 4096, meta, chunk, runtime.block_candidate_idxs, 512, runtime
    )


@pytest.fixture(autouse=True)
def _clean_side_channel():
    """``_MQA_CAND``/``_MQA_CAND_BY_KEY`` are process globals: reset before and after."""
    dg._MQA_CAND[0], _ = None, dg._MQA_CAND_BY_KEY.clear()
    yield
    dg._MQA_CAND[0], _ = None, dg._MQA_CAND_BY_KEY.clear()


def test_cache_hit_rebinds_candidate_blocks() -> None:
    ks, ke = torch.tensor([0, 2000], dtype=torch.int32), torch.tensor([1000, 3000], dtype=torch.int32)
    runtime = _Runtime(torch.tensor([[7, 9], [11, 13]], dtype=torch.int32))

    first = _call(_Meta(ks, ke), runtime, slice(0, 2))
    assert _ids() == [7, 9, 14, 16]               # floor(2000/512)=3 anchors row 1 (11+3, 13+3)
    for _ in range(3):                             # a cache hit used to raise UnboundLocalError here
        assert _call(_Meta(ks, ke), runtime, slice(0, 2)) is first, "hit must reuse the schedule"
        assert _ids() == [7, 9, 14, 16], "the newest call must still record its candidates"
    assert _ids(first=True) == [7, 9, 14, 16]      # archived under the schedule it produced


def test_group_rewrite_keeps_this_calls_ids() -> None:
    """Groups rewrite ``block_candidate_idxs`` in place under one key: the archive answers by schedule."""
    meta = _Meta(torch.tensor([0, 0], dtype=torch.int32), torch.tensor([1, 1], dtype=torch.int32))
    runtime = _Runtime(torch.tensor([[7, 9], [11, 13]], dtype=torch.int32))

    schedule = _call(meta, runtime, slice(0, 2))
    assert _ids() == [7, 9, 11, 13]
    runtime.block_candidate_idxs.fill_(21)         # next group, same key
    assert _call(meta, runtime, slice(0, 2)) is schedule
    assert _ids() == [21, 21, 21, 21]


def test_hooks_stay_inside_the_cache_blocks() -> None:
    """A guarded hook left outside its ``if`` is the defect this file pins: check the placement."""
    for name in ("_get_sparse_prefill_metadata", "_get_decode_metadata"):
        src = inspect.getsource(getattr(index_attn.MQA, name)).splitlines()
        head = next(i for i, line in enumerate(src) if "if schedule_key not in sparse_cache:" in line)
        call = next(i for i in range(head, len(src)) if "_remember_candidate_blocks(" in src[i])
        assert len(src[call]) - len(src[call].lstrip()) > len(src[head]) - len(src[head].lstrip())
