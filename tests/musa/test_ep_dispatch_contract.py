# SPDX-License-Identifier: Apache-2.0
"""T13b: dispatch ``do_expand`` / ``psum`` contract vs grouped-GEMM segmentation.

Contract under test (upstream call sites):
  mlp.py:469-489  ``ep_buffer.dispatch(..., do_expand=True)`` -> ``(x, idx, weights, handle)``
  mlp.py:583      ``current_stream_wait()`` returns those four
  mlp.py:596      ``handle.psum_num_recv_tokens_per_expert`` feeds ``routed_experts_forward``
  mlp.py:119-136  grouped GEMM, ``use_psum_layout=True``; ``d`` row count == ``x`` row count

With ``do_expand=True`` the dispatched activation carries ONE ROW PER (token, topk) SLOT, so
``tokens * topk`` rows and ``psum[-1]`` == that count; the grouped GEMM's slice ``e`` is rows
``[psum[e-1], psum[e])`` = expert ``e``'s slots. ``do_expand=False`` keeps one row per token.
"""
from __future__ import annotations

import socket

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.musa_ops.shims import deep_ep_shim as dep  # noqa: E402
from deepinfer.musa_ops.shims import deep_gemm_shim as dg  # noqa: E402

TOKENS, TOPK, HIDDEN, EXPERTS = 4, 6, 8, 4


@pytest.fixture(scope="module")
def dev():
    if not torch.musa.is_available():
        pytest.skip("torch.musa not available")
    return torch.device("musa", 0)


def _cos(a, b) -> float:
    a, b = a.detach().cpu().float().reshape(-1), b.detach().cpu().float().reshape(-1)
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def _routing(dev):
    g = torch.Generator(device="cpu").manual_seed(7)
    x = torch.randn(TOKENS, HIDDEN, generator=g, dtype=torch.float32).to(dev)
    idx = torch.arange(TOKENS * TOPK, dtype=torch.int64).remainder(EXPERTS).reshape(TOKENS, TOPK).to(dev)
    return x, idx, torch.rand(TOKENS, TOPK, generator=g, dtype=torch.float32).to(dev)


def _dispatch(dev, idx, w, x=None, do_expand: bool = True, group=None):
    x = x if x is not None else torch.randn(TOKENS, HIDDEN, device=dev)
    return dep.EPBuffer(group=group, num_max_tokens_per_rank=TOKENS, hidden=HIDDEN, num_topk=TOPK,
                        num_experts=EXPERTS, explicitly_destroy=True).dispatch(
        x=x, topk_idx=idx, topk_weights=w, num_experts=EXPERTS, do_expand=do_expand).current_stream_wait()


def _check(hidden, ow, psum, idx, n_local: int, world: int, rank: int) -> None:
    """EP=1/EP=2: one row per owned slot, psum = cumulative per local expert."""
    flat = idx.reshape(-1)
    owned = flat if world == 1 else flat[flat // n_local == rank]
    assert hidden.shape == (owned.numel(), HIDDEN), tuple(hidden.shape)
    assert psum.dtype is torch.int32 and psum.numel() == n_local
    assert int(psum[-1]) == owned.numel(), f"psum[-1]={int(psum[-1])} != owned {owned.numel()}"
    assert bool(torch.all(psum[1:] >= psum[:-1])), "psum must be cumulative"
    want = torch.bincount(owned.remainder(n_local).cpu(), minlength=n_local).cumsum(0).to(torch.int32)
    assert torch.equal(want, psum.cpu()), (want.tolist(), psum.tolist())
    assert ow.numel() == hidden.shape[0], f"weights {tuple(ow.shape)} vs rows {hidden.shape[0]}"


@pytest.mark.parametrize("do_expand,rows", [(True, TOKENS * TOPK), (False, TOKENS)])
def test_ep1_do_expand_row_count(dev, do_expand, rows):
    x, idx, w = _routing(dev)
    hidden, _oi, ow, handle = _dispatch(dev, idx, w, x, do_expand=do_expand)
    assert hidden.shape == (rows, HIDDEN), f"do_expand={do_expand} rows {tuple(hidden.shape)}"
    if do_expand:
        _check(hidden, ow, handle.psum_num_recv_tokens_per_expert, idx, EXPERTS, 1, 0)


def test_grouped_gemm_psum_segmentation_matches_reference(dev):
    """Block ``e`` of ``d`` computes expert ``e``'s slots; compared against pure-torch routing."""
    g = torch.Generator(device="cpu").manual_seed(11)
    wmat = torch.randn(EXPERTS, HIDDEN, HIDDEN, generator=g, dtype=torch.float32).to(dev)
    x, idx, w = _routing(dev)
    hidden, _oi, ow, handle = _dispatch(dev, idx, w, x)
    psum = handle.psum_num_recv_tokens_per_expert
    d = torch.empty((hidden.shape[0], HIDDEN), dtype=torch.bfloat16, device=dev)
    dg._grouped_gemm_impl(hidden.to(torch.bfloat16), list(wmat), None, d, psum, True, (1, 32), d.dtype)
    combined = torch.zeros(TOKENS, HIDDEN, dtype=torch.float32, device=dev)
    flat = idx.reshape(-1)
    for e in range(EXPERTS):
        lo = 0 if e == 0 else int(psum[e - 1])
        for row, slot in enumerate([s for s in range(TOKENS * TOPK) if int(flat[s]) == e]):
            combined[slot // TOPK] += ow[lo + row].float() * d[lo + row].float()
    t = torch.arange(TOKENS, device=dev)
    ref = torch.zeros(TOKENS, HIDDEN, dtype=torch.float32, device=dev)
    for k in range(TOPK):  # sum_k w[t,k] * (x[t] @ W[idx[t,k]])
        ref += w[:, k : k + 1] * torch.einsum(
            "th,toh->to", x.float(), wmat[idx[:, k]].float())
    assert _cos(combined, ref) >= 0.9995, f"cos={_cos(combined, ref)}"
    assert torch.allclose(combined, ref, atol=0.06, rtol=0.06), "grouped GEMM block mismatch"


def _ep2_worker(rank: int, out_path: str, port: str) -> None:
    import torch.distributed as dist

    torch.musa.set_device(rank)
    dist.init_process_group("mccl", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}")
    try:
        dev = torch.device("musa", rank)
        x, idx, w = _routing(dev)
        hidden, _oi, ow, handle = _dispatch(dev, idx, w, x, group=dist.group.WORLD)
        _check(hidden, ow, handle.psum_num_recv_tokens_per_expert, idx, EXPERTS // 2, 2, rank)
        torch.save({"rows": list(hidden.shape), "psum": handle.psum_num_recv_tokens_per_expert.tolist()},
                   out_path.replace(".pt", f".{rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_ep2_dispatch_rows_split_and_psum_sums(tmp_path):
    """EP=2: each rank holds only the slots of its own experts; psum sums to ``tokens * topk``."""
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "ep2.pt")
    mp.spawn(_ep2_worker, args=(out, port), nprocs=2, join=True)
    res = [torch.load(out.replace(".pt", f".{r}.pt")) for r in range(2)]
    assert sum(r["psum"][-1] for r in res) == TOKENS * TOPK, res
    assert sum(r["rows"][0] for r in res) == TOKENS * TOPK, res
