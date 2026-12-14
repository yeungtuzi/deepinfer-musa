# SPDX-License-Identifier: Apache-2.0
"""T9: patch_imports registry + deep_select/deep_ep shims (numerics, EP=1 pass-through, import)."""
from __future__ import annotations

import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

NAN, INF = float("nan"), float("inf")


def reference_topk(x, k):
    """CPU oracle: descending (-value, -index), NaN above +inf (see the shim docstring)."""
    v, i = torch.sort(x, dim=-1, descending=True, stable=True)
    return v[..., :k], i[..., :k]


@pytest.fixture(scope="module")
def registry():
    from deepinfer.musa_ops import patch_imports

    installed = patch_imports.install_shims(force=True)
    assert patch_imports.install_shims(force=True) == installed, "install_shims must be idempotent"
    return installed


def test_registry_only_substitutes_missing_modules(registry):
    import importlib.util

    # T12a registered the T10 packages: the model import graph needs deep_gemm/flash_mla
    # (input_metadata.py:9) and the ViT's flash_attn.cute.interface before any of them can run.
    assert set(registry) == {
        "deep_select", "deep_ep", "deep_gemm", "flash_mla", "flash_attn", "flash_attn.cute", "flash_attn.cute.interface",
    }
    # The shim itself is the module now, so find_spec resolves through the hook to its source file.
    assert "deep_gemm_shim" in importlib.util.find_spec("deep_gemm").origin
    assert importlib.util.find_spec("deep_gemm").origin != importlib.util.find_spec("torch").origin


@pytest.mark.parametrize("k", [1, 3, 7, 40])
def test_topk_matches_reference_with_ties(registry, k):
    from deep_select.interface import topk  # noqa: F401  (shim submodule served by the hook)

    x = torch.randint(-3, 4, (4, 40), generator=torch.Generator().manual_seed(k)).float()  # heavy ties
    vals, idx = topk(x, k, True)
    ref_v, ref_i = reference_topk(x, k)
    assert idx.dtype is torch.int32 and torch.equal(idx, ref_i.to(torch.int32)) and torch.equal(vals, ref_v)


def test_topk_sorted_false_is_the_same_set(registry):
    from deep_select.interface import topk  # noqa: F401  (shim submodule served by the hook)

    x = torch.tensor([[1.0, 5.0, 5.0, 2.0]])
    assert sorted(topk(x, 2, True)[1].tolist()[0]) == sorted(topk(x, 2, False)[1].tolist()[0]) == [1, 2]


def test_topk_nan_inf(registry):
    from deep_select.interface import topk  # noqa: F401  (shim submodule served by the hook)

    x = torch.tensor([[NAN, 5.0, 3.0, INF], [NAN, NAN, 4.0, -INF]])
    for k in (1, 2, 4):
        vals, idx = topk(x, k, True)
        ref_v, ref_i = reference_topk(x, k)
        assert torch.equal(idx, ref_i.to(torch.int32))
        assert torch.equal(vals.isnan(), ref_v.isnan()) and torch.equal(vals.nan_to_num(), ref_v.nan_to_num())


def test_topk_edges(registry):
    from deep_select.interface import topk  # noqa: F401  (shim submodule served by the hook)

    vals, idx = topk(torch.tensor([[3.0, 1.0]]), 4, False, idx_oob_fill_value=-1)  # k > n
    assert torch.equal(vals, torch.tensor([[3.0, 1.0, -INF, -INF]])) and idx.tolist() == [[0, 1, 2, 2]]  # pad: oob_value (here -1) + offset == n - oob_value
    x = torch.tensor([[1.0, 9.0, INF, 9.0]])  # end=2 of n=4: 2 live slots, k=4 reaches out of range
    vals, idx = topk(x, 4, True, end=torch.tensor([2]), idx_oob_fill_value=-1)
    assert idx.tolist() == [[1, 0, -1, -1]] and vals[0, 2:].tolist() == [-INF, -INF]
    assert topk(x, 4, True, end=torch.tensor([2]))[1].tolist() == [[1, 0, 4, 4]]  # default: index == n
    out = torch.full((1, 2), -7, dtype=torch.int32)  # in-place output_idx
    # T13V: return_value=False skips only the values; the return remains a 2-tuple.
    vals, idx = topk(torch.tensor([[1.0, 4.0, 2.0]]), 2, True, output_idx=out, return_value=False)
    assert vals is None and idx.data_ptr() == out.data_ptr()
    assert out.tolist() == [[1, 2]]


def test_ep_buffer_single_rank_passthrough():
    from deep_ep import EPBuffer

    buf = EPBuffer(group=None, num_max_tokens_per_rank=8, hidden=4, num_topk=2, explicitly_destroy=True)
    x = torch.arange(12, dtype=torch.float32).view(3, 4)
    weights = torch.rand(3, 2)
    idx = torch.tensor([[0, 3], [1, 2], [0, 1]])
    hidden, out_idx, out_w, handle = buf.dispatch(
        x=x, topk_idx=idx, topk_weights=weights, num_experts=4, expert_alignment=1, do_expand=True
    ).current_stream_wait()
    # do_expand=True: one row per (token, topk) slot, expert-grouped (T13b contract)
    assert hidden.shape == (6, 4) and out_w.shape == (6,) and out_idx.dtype is torch.int32
    want = torch.bincount(idx.reshape(-1), minlength=4).cumsum(0).to(torch.int32)
    assert torch.equal(handle.psum_num_recv_tokens_per_expert, want)  # [1, 2, 4, 6]
    # combine undoes the expansion (mlp.py:601 pairs it with do_expand=True): one row per token
    folded = buf.combine(hidden, handle).current_stream_wait()[0]
    assert folded.shape == (3, 4)
    assert torch.equal(folded, x * 2)
    assert type(buf.capture()).__name__ == "EventHandle"


def test_bucket_buffer_cp_path():
    from deep_ep import BucketBuffer

    buf = BucketBuffer(None, 4096)
    with buf.session() as session:
        region = session.allocate((1, 3), torch.float32)
        region[0].copy_(torch.arange(3).float())
        gathered = buf.all_gather(region[0]).wait().view((1, 3)).flatten(0, 1)
    assert gathered.tolist() == [0.0, 1.0, 2.0]


def test_engram_buffer_handed_over_to_t9b(registry):
    """T9 ships a raising placeholder; install_shims must let T9b's host-resident table take it."""
    import deep_ep
    from deepinfer.musa_ops.shims import deep_ep_shim
    from deepinfer.musa_ops.shims.engram_buffer import HostEngramBuffer

    assert registry["deep_ep"], "the deep_ep shim must be registered for T9b to extend"
    assert deep_ep.EngramBuffer is HostEngramBuffer, "T9b owns Engram storage once available"
    with pytest.raises(NotImplementedError, match="T9b"):  # the fallback when T9b is absent
        deep_ep_shim.PlaceholderEngramBuffer(None)


def test_worker_base_imports_under_musa(registry):
    """Import only: after T12a registered the T10/T12a packages, worker.base imports cleanly."""
    from deepinfer import PLATFORM  # noqa: F401  # BREAK#1: parallel_state needs the package attribute live

    import deepinfer.worker.base  # noqa: F401
    import deepinfer.model_executor.model_loader  # noqa: F401


def test_registry_replaces_and_restores_module(registry):
    """Runs last: the replacement below is deliberately left in place (no restore hook exists)."""
    from deepinfer.musa_ops import patch_imports

    backup = patch_imports._SAVED.get("deep_ep", type(sys)("t9_probe_absent_deep_ep"))
    dropped = sys.modules.pop("deep_ep")
    assert patch_imports.unregister("deep_ep") and "deep_ep" not in patch_imports.active()
    assert patch_imports.register("deep_ep", "deepinfer.musa_ops.shims.deep_ep_shim", force=True)
    assert sys.modules["deep_ep"] is dropped  # the shim again
    assert patch_imports.register("torch", "deepinfer.musa_ops.shims.deep_ep_shim", force=True) is False
    patch_imports._SAVED["deep_ep"] = backup  # cosmetic: restore the pre-test bookkeeping


def test_ep_buffer_destroy(registry):
    from deep_ep import EPBuffer

    buf = EPBuffer(group=None, hidden=64, num_topk=2)
    buf.destroy()
    assert buf.group is None and buf.num_local_experts == 0
