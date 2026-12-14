# SPDX-License-Identifier: Apache-2.0
"""T13V: `deep_select.interface.topk` return contract when ``return_value=False``.

Upstream annotates the adapter ``-> tuple[torch.Tensor | None, torch.Tensor]``
(`npu_ops/deep_select.py:21`) and only skips the *values*; `index_attn.py:503` reads ``[1]`` off it.
The oracle follows the public DeepSelect interface (`deep_select.py:203-243`): ``end`` is the per-row
exclusive valid length, ``sorted_index=True`` keeps score order with ties broken by ascending index,
lanes past ``min(k, end)`` carry the oob fill values. Two different inputs, so a stale-buffer read
(AGENTS.md §2.15) cannot pass.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

NINF = float("-inf")
INT32_MAX = 2147483647


@pytest.fixture(scope="module")
def topk():
    from deepinfer.musa_ops import patch_imports

    patch_imports.install_shims(force=True)
    from deep_select.interface import topk  # noqa: F401  (shim submodule served by the hook)

    return topk


def oracle(x, k, end, oob_idx):
    """(values, score-ordered indices): score-desc live lanes, then lanes pinned at `oob_idx`."""
    vals, idx = [], []
    for i, e in enumerate(end.tolist()):
        live = x[i, :e].tolist()
        order = sorted(range(e), key=lambda j: (-live[j], j))[:k]  # ties: ascending index
        vals.append([live[j] for j in order] + [NINF] * (k - len(order)))
        idx.append([j if j < e else oob_idx for j in order] + [oob_idx] * (k - len(order)))
    return torch.tensor(vals, dtype=x.dtype), torch.tensor(idx, dtype=torch.int32)


# two inputs: distinct scores with one tie, and a tie-heavy grid (incl. truncated rows)
A = torch.tensor([[0.5, 3.0, -1.0, 3.0, 2.0, 7.25], [9.0, 1.0, 1.0, 1.0, 5.0, 0.0]])
A_END = torch.tensor([6, 4])  # row 1 drops "5.0": valid length 4 < column width 6
B = torch.tensor([[4.0, 4.0, 4.0, -2.0], [1.0, 8.0, 8.0, 3.0], [0.0, 0.0, -3.0, 6.5]])
B_END = torch.tensor([3, 4, 1])  # row 2 keeps a single lane
CASES = [pytest.param(A, A_END, 3, id="A-end_in[6,4]-k3"), pytest.param(B, B_END, 2, id="B-end_in[3,4,1]-k2")]


@pytest.mark.parametrize("x, end, k", CASES)
@pytest.mark.parametrize("inplace", [False, True], ids=["fresh", "output_idx"])
def test_return_value_false_returns_pair_with_none_values(topk, x, end, k, inplace):
    ref_vals, ref_idx = oracle(x, k, end, oob_idx=-1)
    out = torch.full((x.shape[0], k), -7, dtype=torch.int32) if inplace else None
    ret = topk(x, k, False, end=end, indices_type=torch.int32, sorted_index=True,
               output_idx=out, idx_oob_fill_value=-1, return_value=False)
    assert isinstance(ret, tuple) and len(ret) == 2, f"return_value=False must stay a 2-tuple, got {type(ret)}"
    assert ret[0] is None, "return_value=False skips the values, not the index slot"
    idx = ret[1]
    assert idx is not None and idx.shape == (x.shape[0], k) and idx.dtype is torch.int32
    if inplace:
        assert idx.data_ptr() == out.data_ptr(), "output_idx must be written in place and be the return"
    assert idx.tolist() == ref_idx.tolist()
    vals, idx2 = topk(x, k, False, end=end, indices_type=torch.int32, sorted_index=True, idx_oob_fill_value=-1)
    assert vals.tolist() == ref_vals.tolist() and idx2.tolist() == ref_idx.tolist(), "return_value=True agrees"


@pytest.mark.parametrize("x, end, k", CASES)
def test_return_value_true_sorted_both_ways(topk, x, end, k):
    ref_vals, ref_idx = oracle(x, k, end, oob_idx=-1)
    os_vals, os_idx = topk(x, k, True, end=end, indices_type=torch.int32, idx_oob_fill_value=-1)
    assert os_vals.tolist() == ref_vals.tolist() and os_idx.tolist() == ref_idx.tolist()
    us_vals, us_idx = topk(x, k, False, end=end, indices_type=torch.int32, idx_oob_fill_value=-1)
    assert sorted(us_idx.tolist()[0]) == sorted(ref_idx.tolist()[0]), "sorted=False relaxes order only"
    assert sorted(us_vals.tolist()[0], reverse=True) == sorted(ref_vals.tolist()[0], reverse=True)


@pytest.mark.parametrize("x, end, k", CASES)
@pytest.mark.parametrize("inplace", [False, True], ids=["fresh", "output_idx"])
def test_oob_fill_value_both_states_and_ties_ascend(topk, x, end, k, inplace):
    """Explicit fill (`-1`, the index_attn.py:501 call) and the upstream default (int32 max)."""
    out = torch.full((x.shape[0], k), -7, dtype=torch.int32) if inplace else None
    for fill in (-1, INT32_MAX):  # default is deep_select.py:216; the site passes -1
        _, ref_idx = oracle(x, k, end, oob_idx=fill)
        idx = topk(x, k, False, end=end, indices_type=torch.int32, sorted_index=True,
                   output_idx=out, idx_oob_fill_value=fill, return_value=False)[1]
        assert idx.tolist() == ref_idx.tolist(), f"lanes past `end` must carry fill {fill}"
        for r, row in enumerate(idx.tolist()):
            live = [(j, x[r, j].item()) for j in row if j != fill]
            assert live == sorted(live, key=lambda jv: (-jv[1], jv[0])), "score-desc, ties ascending index"


@pytest.mark.parametrize("x, end, k", CASES)
def test_sorted_false_vals_and_idx_stay_paired(topk, x, end, k):
    xm, endm = x.musa(), end.musa()
    vals, idx = topk(xm, k, False, end=endm, indices_type=torch.int32, idx_oob_fill_value=-1)
    vals_cpu, idx_cpu = vals.cpu(), idx.cpu()
    for r in range(x.shape[0]):
        for j in range(k):
            tok = int(idx_cpu[r, j].item())
            if tok >= 0:
                assert vals_cpu[r, j].item() == x[r, tok].item(), (
                    f"row={r} lane={j}: idx={tok} value mismatch {vals_cpu[r, j].item()} != {x[r, tok].item()}"
                )
            else:
                assert vals_cpu[r, j].item() == NINF
        best_lane = int(vals_cpu[r].argmax().item())
        expected_best_tok = int(x[r, : int(end[r].item())].argmax().item())
        assert int(idx_cpu[r, best_lane].item()) == expected_best_tok


def test_large_vocab_close_logits_not_corrupted(topk):
    x = torch.full((2, 129280), -20.0, dtype=torch.float32, device="musa")
    x[0, 0], x[0, 50000], x[0, 120000] = 15.00, 15.02, 15.05
    x[1, 1], x[1, 128000] = 10.000, 10.001
    vals, idx = topk(x, 4096, False, indices_type=torch.int32)
    assert idx[0, int(vals[0].argmax().item())].item() == 120000
    assert idx[1, int(vals[1].argmax().item())].item() == 128000


def test_large_vocab_ties_and_nan(topk):
    x = torch.zeros((2, 129280), dtype=torch.float32, device="musa")
    x[0, [10, 50000, 120000]] = 3.5
    x[1, [5, 128000]] = float("inf")
    x[1, [120000, 3]] = float("nan")
    vals, idx = topk(x, 4, True, indices_type=torch.int32)
    assert idx[0, :3].cpu().tolist() == [10, 50000, 120000]
    assert idx[1, :4].cpu().tolist() == [3, 120000, 5, 128000]
    assert torch.isnan(vals[1, :2]).all().item()

