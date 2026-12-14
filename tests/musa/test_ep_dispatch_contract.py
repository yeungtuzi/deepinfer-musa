# SPDX-License-Identifier: Apache-2.0
"""T13b / T15: dispatch ``do_expand`` / ``psum`` / DP+EP combine contract tests.

Contract under test (upstream call sites):
  mlp.py:469-489  ``ep_buffer.dispatch(..., do_expand=True)`` -> ``(x, idx, weights, handle)``
  mlp.py:586      ``current_stream_wait()`` returns those four
  mlp.py:597      ``handle.psum_num_recv_tokens_per_expert`` feeds ``routed_experts_forward``
  mlp.py:119-136  grouped GEMM, ``use_psum_layout=True``; ``d`` row count == ``x`` row count
  mlp.py:605-611  ``ep_buffer.combine(moe_out, shared_out, handle)`` folds owned slots back to each
                  rank's own token rows without cross-rank leakage across DP ranks.
"""
from __future__ import annotations

import json
import socket

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.model_executor.layers.linear import get_fp8_cast_params  # noqa: E402
from deepinfer.musa_ops.shims import deep_ep_shim as dep  # noqa: E402
from deepinfer.musa_ops.shims import deep_gemm_shim as dg  # noqa: E402
from deepinfer.musa_ops.shims import tile_kernels_shim as tk  # noqa: E402

TOKENS, TOPK, HIDDEN, EXPERTS = 4, 6, 8, 4


@pytest.fixture(scope="module")
def dev():
    if not torch.musa.is_available():
        pytest.skip("torch.musa not available")
    return torch.device("musa", 0)


def _cos(a, b) -> float:
    a, b = a.detach().cpu().float().reshape(-1), b.detach().cpu().float().reshape(-1)
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def _routing(dev, seed: int = 7):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(TOKENS, HIDDEN, generator=g, dtype=torch.float32).to(dev)
    # Non-trivial routing (not equal to slot_id % EXPERTS) including duplicate experts per token.
    idx = torch.tensor(
        [
            [3, 1, 2, 0, 3, 1],
            [2, 2, 0, 1, 3, 0],
            [1, 0, 3, 2, 1, 2],
            [0, 3, 1, 0, 2, 3],
        ],
        dtype=torch.int64,
        device=dev,
    )
    return x, idx, torch.rand(TOKENS, TOPK, generator=g, dtype=torch.float32).to(dev)


def _dispatch(dev, idx, w, x=None, do_expand: bool = True, group=None):
    x = x if x is not None else torch.randn(TOKENS, HIDDEN, device=dev)
    return dep.EPBuffer(group=group, num_max_tokens_per_rank=TOKENS, hidden=HIDDEN, num_topk=TOPK,
                        num_experts=EXPERTS, explicitly_destroy=True).dispatch(
        x=x, topk_idx=idx, topk_weights=w, num_experts=EXPERTS, do_expand=do_expand).current_stream_wait()


def _check(hidden, ow, psum, all_idx, all_w, n_local: int, world: int, rank: int) -> None:
    """EP=1/EP>1: one row per valid owned slot, psum = cumulative per local expert."""
    flat = all_idx.reshape(-1)
    valid = (flat >= 0) & (flat < world * n_local)
    owned_mask = valid & (torch.div(flat, n_local, rounding_mode="floor") == rank)
    owned_exp = flat[owned_mask]
    assert hidden.shape[0] == owned_exp.numel(), tuple(hidden.shape)
    assert psum.dtype is torch.int32 and psum.numel() == n_local
    assert int(psum[-1]) == owned_exp.numel(), f"psum[-1]={int(psum[-1])} != owned {owned_exp.numel()}"
    assert bool(torch.all(psum[1:] >= psum[:-1])), "psum must be cumulative"
    local_ids = owned_exp - rank * n_local
    want = torch.bincount(local_ids.cpu(), minlength=n_local).cumsum(0).to(torch.int32)
    assert torch.equal(want, psum.cpu()), (want.tolist(), psum.tolist())
    assert ow.numel() == hidden.shape[0], f"weights {tuple(ow.shape)} vs rows {hidden.shape[0]}"
    # Verify non-trivial weight ordering matches stable expert-ID sort (not slot-ID modulo).
    flat_w = all_w.reshape(-1)[owned_mask]
    perm = torch.argsort(local_ids, stable=True)
    assert torch.equal(ow.cpu(), flat_w[perm].cpu())


@pytest.mark.parametrize("do_expand,rows", [(True, TOKENS * TOPK), (False, TOKENS)])
def test_ep1_do_expand_row_count(dev, do_expand, rows):
    x, idx, w = _routing(dev)
    hidden, _oi, ow, handle = _dispatch(dev, idx, w, x, do_expand=do_expand)
    assert hidden.shape == (rows, HIDDEN), f"do_expand={do_expand} rows {tuple(hidden.shape)}"
    if do_expand:
        _check(hidden, ow, handle.psum_num_recv_tokens_per_expert, idx, w, EXPERTS, 1, 0)


def test_combine_folds_slot_rows_back_to_tokens(dev):
    """``mlp.py:601-611``: combine folds each token's slot rows back by token (even with non-trivial routing) then adds bias."""
    x, idx, w = _routing(dev)
    idx[0, -1] = -1  # test masked -1 slot alongside non-trivial routing
    hidden, _oi, _ow, handle = _dispatch(dev, idx, w, x)
    bias = torch.randn(TOKENS, HIDDEN, device=dev)
    out, _wt = dep.EPBuffer(num_max_tokens_per_rank=TOKENS, hidden=HIDDEN, num_topk=TOPK,
                             num_experts=EXPERTS).combine(hidden, handle, bias=bias).current_stream_wait()
    assert out.shape == (TOKENS, HIDDEN), f"combine rows {tuple(out.shape)}"
    valid_counts = (idx >= 0).sum(dim=1, keepdim=True).float()
    expected = x.float() * valid_counts + bias.float()
    assert torch.allclose(out.float(), expected, atol=1e-5), "combine must sum each token's valid slots then add bias"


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
    ref = torch.zeros(TOKENS, HIDDEN, dtype=torch.float32, device=dev)
    for k in range(TOPK):  # sum_k w[t,k] * (x[t] @ W[idx[t,k]])
        ref += w[:, k : k + 1] * torch.einsum(
            "th,toh->to", x.float(), wmat[idx[:, k]].float())
    assert _cos(combined, ref) >= 0.9995, f"cos={_cos(combined, ref)}"
    assert torch.allclose(combined, ref, atol=0.06, rtol=0.06), "grouped GEMM block mismatch"


def _ep2_combine_worker(rank: int, out_path: str, port: int) -> None:
    """EP>1 combine must return each rank's own folded tokens with zero cross-rank leakage."""
    import torch.distributed as dist

    torch.musa.set_device(rank)
    dist.init_process_group("mccl", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}")
    try:
        dev = torch.device("musa", rank)
        x, idx, w = _routing(dev, seed=7 + rank)
        if rank == 1:
            idx[0, :2] = -1
        buf = dep.EPBuffer(group=dist.group.WORLD, num_max_tokens_per_rank=TOKENS, hidden=HIDDEN,
                           num_topk=TOPK, num_experts=EXPERTS)
        hidden, _oi, _ow, handle = buf.dispatch(
            x=x, topk_idx=idx, topk_weights=w, num_experts=EXPERTS, do_expand=True).current_stream_wait()
        bias = torch.randn(TOKENS, HIDDEN, generator=torch.Generator("cpu").manual_seed(99 + rank)).to(dev)
        out, _wt = buf.combine(hidden, handle, bias=bias).current_stream_wait()
        assert out.shape == (TOKENS, HIDDEN), f"combine rows {tuple(out.shape)}"
        ref = x.float() * (idx >= 0).sum(dim=1, keepdim=True).float() + bias.float()
        np.savez(out_path.replace(".npz", f".{rank}.npz"), out=out.float().cpu().numpy(), ref=ref.cpu().numpy())
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _ep2_fp8_worker(rank: int, out_path: str, port: int) -> None:
    """FP8 activation dispatch: (float8_e4m3fn, non-contiguous int32 col-major scales) survives bit-for-bit."""
    import torch.distributed as dist

    torch.musa.set_device(rank)
    dist.init_process_group("mccl", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}")
    try:
        dev = torch.device("musa", rank)
        _x, idx, w = _routing(dev, seed=10 + rank)
        data = torch.randint(-120, 120, (TOKENS, HIDDEN), generator=torch.Generator("cpu").manual_seed(20 + rank), dtype=torch.int8).to(dev).view(torch.float8_e4m3fn)
        # Non-contiguous col-major int32 sf matching norm_tl output layout (stride=(1, TOKENS))
        sf_backing = torch.randint(0x10000000, 0x70000000, (1, TOKENS), generator=torch.Generator("cpu").manual_seed(30 + rank), dtype=torch.int32).to(dev)
        sf = sf_backing.mT
        assert sf.shape == (TOKENS, 1) and sf.stride() == (1, TOKENS)
        hidden, _oi, ow, handle = _dispatch(dev, idx, w, (data, sf), group=dist.group.WORLD)
        assert isinstance(hidden, tuple) and hidden[0].dtype is torch.float8_e4m3fn
        assert hidden[1].dtype is torch.int32, f"expected int32 sf, got {hidden[1].dtype}"

        all_idx = torch.cat([_routing(dev, seed=10 + r)[1] for r in range(2)], dim=0)
        all_w = torch.cat([_routing(dev, seed=10 + r)[2] for r in range(2)], dim=0)
        all_data = torch.cat(
            [torch.randint(-120, 120, (TOKENS, HIDDEN), generator=torch.Generator("cpu").manual_seed(20 + r), dtype=torch.int8).to(dev).view(torch.float8_e4m3fn) for r in range(2)],
            dim=0,
        )
        all_sf = torch.cat(
            [torch.randint(0x10000000, 0x70000000, (1, TOKENS), generator=torch.Generator("cpu").manual_seed(30 + r), dtype=torch.int32).to(dev).mT for r in range(2)],
            dim=0,
        )
        _check(hidden[0], ow, handle.psum_num_recv_tokens_per_expert, all_idx, all_w, EXPERTS // 2, 2, rank)
        flat = all_idx.reshape(-1)
        mine = torch.nonzero(torch.div(flat, EXPERTS // 2, rounding_mode="floor") == rank, as_tuple=False).reshape(-1)
        perm = torch.argsort(flat[mine] - rank * (EXPERTS // 2), stable=True)
        toks = torch.div(mine[perm], TOPK, rounding_mode="floor")
        assert torch.equal(hidden[0].contiguous().view(torch.uint8).cpu(), all_data.contiguous().view(torch.uint8)[toks].cpu())
        assert torch.equal(hidden[1].contiguous().cpu(), all_sf[toks].contiguous().cpu())
        with open(out_path.replace(".json", f".{rank}.json"), "w") as f:
            json.dump({"rows": list(hidden[0].shape), "sf": list(hidden[1].shape)}, f)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _ep2_worker(rank: int, out_path: str, port: int) -> None:
    import torch.distributed as dist

    torch.musa.set_device(rank)
    dist.init_process_group("mccl", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}")
    try:
        dev = torch.device("musa", rank)
        x, idx, w = _routing(dev, seed=7 + rank)
        hidden, _oi, ow, handle = _dispatch(dev, idx, w, x, group=dist.group.WORLD)
        all_idx = torch.cat([_routing(dev, seed=7 + r)[1] for r in range(2)], dim=0)
        all_w = torch.cat([_routing(dev, seed=7 + r)[2] for r in range(2)], dim=0)
        _check(hidden, ow, handle.psum_num_recv_tokens_per_expert, all_idx, all_w, EXPERTS // 2, 2, rank)
        with open(out_path.replace(".json", f".{rank}.json"), "w") as f:
            json.dump({"rows": list(hidden.shape), "psum": handle.psum_num_recv_tokens_per_expert.tolist()}, f)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _ep2_moe_e2e_worker(rank: int, out_path: str, port: int) -> None:
    """Full EP=2 DP-distinct variable-length MoE test: fp8+int32_sf -> dispatch -> grouped_gemm -> swiglu -> gemm -> combine."""
    import torch.distributed as dist

    torch.musa.set_device(rank)
    dist.init_process_group("mccl", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}")
    try:
        dev = torch.device("musa", rank)
        H, I, E, TK = 128, 64, 4, 2
        g_w = torch.Generator("cpu").manual_seed(1234)
        w1_all = (torch.randn(E, I * 2, H, generator=g_w, dtype=torch.float32) * 0.1).to(torch.bfloat16).to(dev)
        w2_all = (torch.randn(E, H, I, generator=g_w, dtype=torch.float32) * 0.1).to(torch.bfloat16).to(dev)
        T = 5 if rank == 0 else 3
        g_r = torch.Generator("cpu").manual_seed(500 + rank)
        x = (torch.randn(T, H, generator=g_r, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(dev)
        idx = torch.tensor([[3, 0], [1, 2], [2, 3], [0, -1], [1, 3]], dtype=torch.int64, device=dev) if rank == 0 else torch.tensor([[2, 1], [0, 3], [3, 2]], dtype=torch.int64, device=dev)
        w = torch.rand(T, TK, generator=g_r, dtype=torch.float32).to(dev)
        bias = torch.randn(T, H, generator=g_r, dtype=torch.float32).to(torch.bfloat16).to(dev)

        x_fp8, x_sf = tk.per_token_cast(x, **get_fp8_cast_params())
        buf = dep.EPBuffer(group=dist.group.WORLD, num_max_tokens_per_rank=8, hidden=H, num_topk=TK, num_experts=E)
        moe_in, _oi, disp_w, handle = buf.dispatch(x=(x_fp8, x_sf), topk_idx=idx, topk_weights=w, num_experts=E, do_expand=True).current_stream_wait()
        psum = handle.psum_num_recv_tokens_per_expert
        n_recv = int(moe_in[0].shape[0])
        local_w1 = w1_all[rank * 2 : (rank + 1) * 2]
        local_w2 = w2_all[rank * 2 : (rank + 1) * 2]
        d1 = torch.empty((n_recv, I * 2), dtype=torch.bfloat16, device=dev)
        dg.m_grouped_fp8_fp4_gemm_nt_contiguous(moe_in, local_w1, d1, psum, recipe_a=(1, 32), recipe_b=(1, 32), use_psum_layout=True)
        act = tk.swiglu_forward_and_per_token_cast(d1, **get_fp8_cast_params(), psum_num_tokens_per_expert=psum, topk_weights=disp_w)
        d2 = torch.empty((n_recv, H), dtype=torch.bfloat16, device=dev)
        dg.m_grouped_fp8_fp4_gemm_nt_contiguous(act, local_w2, d2, psum, recipe_a=(1, 32), recipe_b=(1, 32), use_psum_layout=True)
        out, _wt = buf.combine(d2, handle, bias=bias).current_stream_wait()

        ref = bias.float().clone()
        for t in range(T):
            for k in range(TK):
                e = int(idx[t, k].item())
                if e >= 0:
                    h1 = torch.matmul(x[t].float(), w1_all[e].float().t())
                    g0, u0 = h1[:I], h1[I:]
                    sw = torch.nn.functional.silu(g0) * u0 * w[t, k]
                    ref[t] += torch.matmul(sw, w2_all[e].float().t())
        np.savez(out_path.replace(".npz", f".{rank}.npz"), out=out.float().cpu().numpy(), ref=ref.cpu().numpy())
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_ep2_dispatch_rows_split_and_psum_sums(tmp_path):
    """EP=2: each rank holds only the slots of its own experts; psum sums to ``2 * tokens * topk``."""
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "ep2.json")
    mp.spawn(_ep2_worker, args=(out, port), nprocs=2, join=True)
    res = [json.loads(open(out.replace(".json", f".{r}.json")).read()) for r in range(2)]
    assert sum(r["psum"][-1] for r in res) == 2 * TOKENS * TOPK, res
    assert sum(r["rows"][0] for r in res) == 2 * TOKENS * TOPK, res


def test_ep2_fp8_tuple_dispatch_routes_slots(tmp_path):
    """FP8 activation (data + col-major int32 scales) survives slot routing bit-exact on both ranks."""
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "fp8.json")
    mp.spawn(_ep2_fp8_worker, args=(out, port), nprocs=2, join=True)
    res = [json.loads(open(out.replace(".json", f".{r}.json")).read()) for r in range(2)]
    assert sum(r["rows"][0] for r in res) == 2 * TOKENS * TOPK, res


def test_ep2_combine_returns_one_row_per_token(tmp_path):
    """EP>1: combine folds each rank's slots back to its own ``tokens`` rows cleanly."""
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "cmb.npz")
    mp.spawn(_ep2_combine_worker, args=(out, port), nprocs=2, join=True)
    for r in range(2):
        d = np.load(out.replace(".npz", f".{r}.npz"))
        assert d["out"].shape == (TOKENS, HIDDEN)
        assert np.allclose(d["out"], d["ref"], atol=1e-5, rtol=1e-5), f"rank {r} combine mismatch"


def test_ep2_fp8_moe_gemm_combine_distinct_batches(tmp_path):
    """EP=2 distinct variable-length batches through FP8+int32_sf dispatch -> grouped GEMM -> combine."""
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "moe_e2e.npz")
    mp.spawn(_ep2_moe_e2e_worker, args=(out, port), nprocs=2, join=True)
    for r in range(2):
        d = np.load(out.replace(".npz", f".{r}.npz"))
        got, ref = torch.from_numpy(d["out"]), torch.from_numpy(d["ref"])
        assert not torch.isnan(got).any() and not torch.isinf(got).any()
        assert _cos(got, ref) >= 0.998, f"rank {r} cos={_cos(got, ref)}"


def test_bf16_mega_gate_mask_and_physical_map(dev):
    """bf16_mega_gate sets masked rows to -1 / 0 weight and maps logical -> physical slots."""
    g = torch.Generator("cpu").manual_seed(42)
    x = torch.randn(4, 32, generator=g, dtype=torch.bfloat16).to(dev)
    w = torch.randn(8, 32, generator=g, dtype=torch.bfloat16).to(dev)
    mask = torch.tensor([True, False, True, True], device=dev)
    to_phys = torch.arange(16, dtype=torch.int32, device=dev).view(8, 2) + 100
    lcnt = torch.full((8,), 2, dtype=torch.int32, device=dev)
    idx, wt = dg.bf16_mega_gate(
        x, w, num_topk=3, routed_scaling_factor=2.0, ep_rank=1, mask=mask, to_physical_map=to_phys, logical_count=lcnt,
    )
    assert idx.shape == (4, 3) and idx.dtype == torch.int32 and wt.shape == (4, 3)
    assert (idx[1].cpu() == -1).all() and (wt[1].cpu() == 0).all()
    assert (idx[[0, 2, 3]].cpu() >= 100).all()
    assert torch.allclose(wt[[0, 2, 3]].sum(dim=-1).cpu(), torch.full((3,), 2.0), atol=1e-4)
