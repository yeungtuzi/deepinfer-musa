# SPDX-License-Identifier: Apache-2.0
"""T13j / T15: EP=8 dispatch/combine over typed ``all_gather_into_tensor`` + ``reduce_scatter_tensor``."""
from __future__ import annotations

import socket

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.musa_ops.shims import deep_ep_shim as dep  # noqa: E402

WORLD = 8
TOKENS, TOPK, HIDDEN, EXPERTS = 16, 4, 32, 16  # 2 experts per rank
DEADLINE_S = 60.0


def _global_routing() -> torch.Tensor:
    """One table shared by every rank: token 0 and the last token to rank 0, middle tokens split."""
    n_local = EXPERTS // WORLD
    rows = []
    for t in range(TOKENS):
        if t in (0, TOKENS - 1):                       # both route entirely to rank 0
            rows.append(torch.full((TOPK,), 0 if t == 0 else n_local - 1, dtype=torch.int64))
        else:
            spread = ((t - 1) % (WORLD - 2)) + 1       # half on rank 0, half on another rank
            other = spread * n_local + (t % n_local)
            rows.append(torch.tensor([0, other] * (TOPK // 2), dtype=torch.int64))
    return torch.stack(rows)


def _worker(rank: int, path: str, port: int, shared_batch: int) -> None:
    import torch.distributed as dist

    torch.musa.set_device(rank)
    dist.init_process_group("mccl", rank=rank, world_size=WORLD, init_method=f"tcp://127.0.0.1:{port}")
    try:
        dev = torch.device("musa", rank)
        seed = 7 if shared_batch else 7 + rank
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn(TOKENS, HIDDEN, generator=g).to(dev)
        weights = torch.rand(TOKENS, TOPK, generator=g).to(dev)
        idx = _global_routing().to(dev)
        buf = dep.EPBuffer(group=dist.group.WORLD, num_max_tokens_per_rank=TOKENS, hidden=HIDDEN,
                           num_topk=TOPK, num_experts=EXPERTS)
        hidden, _oi, _ow, handle = buf.dispatch(
            x=x, topk_idx=idx, topk_weights=weights, num_experts=EXPERTS,
            do_expand=True).current_stream_wait()
        psum = handle.psum_num_recv_tokens_per_expert
        out, _wt = buf.combine(hidden, handle, bias=None).current_stream_wait()
        torch.musa.synchronize()
        # DP+EP: every rank sends TOKENS*TOPK slots, so owned total across WORLD identical tables is WORLD * local_own.
        own = WORLD * int((idx.reshape(-1) // (EXPERTS // WORLD) == rank).sum())
        np.savez(
            path.replace(".npz", f".{rank}.npz"),
            rows=np.array([int(hidden.shape[0])]),
            own=np.array([own]),
            psum=psum.detach().cpu().numpy(),
            out=out.detach().cpu().float().numpy(),
            x=x.detach().cpu().float().numpy(),
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _run_ep8(tmp_path, shared_batch: bool):
    import multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "ep8.npz")
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(r, out, port, int(shared_batch)))
             for r in range(WORLD)]
    try:
        for p in procs:
            p.start()
        for p in procs:
            p.join(DEADLINE_S)
        live = [i for i, p in enumerate(procs) if p.is_alive()]
        assert not live, (f"world=8 did not finish in {DEADLINE_S}s: live={live} -- a rank returned "
                          f"early and left the others in the collective")
        bad = [(i, p.exitcode) for i, p in enumerate(procs) if p.exitcode != 0]
        assert not bad, f"ranks exited non-zero: {bad}"
        out_list = []
        for r in range(WORLD):
            d = np.load(out.replace(".npz", f".{r}.npz"))
            out_list.append({
                "rows": int(d["rows"][0]),
                "own": int(d["own"][0]),
                "psum": d["psum"].tolist(),
                "out": torch.from_numpy(d["out"]),
                "x": torch.from_numpy(d["x"]),
            })
        return out_list
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(5)


def test_ep8_dispatch_and_combine(tmp_path):
    """8/8 ranks finish in time, own a partition of all WORLD*TOKENS*TOPK slots, and match the reference."""
    results = _run_ep8(tmp_path, shared_batch=True)
    owned = [r["own"] for r in results]
    assert owned[-1] == 0, f"last rank owns nothing, got {owned[-1]}"
    assert len(set(owned[:-1])) > 1, f"routing must be non-uniform, got {owned}"
    assert sum(owned) == WORLD * TOKENS * TOPK, f"every slot across DP ranks has one owner, got {owned}"
    assert [int(r["rows"]) for r in results] == owned, f"dispatch rows {[r['rows'] for r in results]}"
    assert sum(r["psum"][-1] for r in results) == sum(owned), f"psum {owned}"
    ref = results[0]["x"].float() * float(TOPK)
    for rank, r in enumerate(results):
        assert r["out"].shape == (TOKENS, HIDDEN), f"rank {rank} rows {tuple(r['out'].shape)}"
        cos = torch.nn.functional.cosine_similarity(r["out"].reshape(-1), ref.reshape(-1), dim=0).item()
        assert cos >= 0.9995, f"rank {rank} cos {cos:.6f} vs torch reference"
        assert torch.allclose(r["out"], results[0]["out"], atol=1e-5), f"rank {rank} differs from rank 0"


def test_ep8_rank_local_batches(tmp_path):
    """Ranks on different batches must not leak each other's tokens into their combined rows."""
    results = _run_ep8(tmp_path, shared_batch=False)
    for rank, r in enumerate(results):
        ref = r["x"].float() * float(TOPK)
        cos = torch.nn.functional.cosine_similarity(r["out"].reshape(-1), ref.reshape(-1), dim=0).item()
        assert cos >= 0.9995, f"rank {rank} cos {cos:.6f} vs its own batch"
        assert torch.allclose(r["out"], ref, atol=1e-5), f"rank {rank} leaked peer tokens"


def _worker_round4(rank: int, path: str, port: int) -> None:
    import os
    import torch.distributed as dist

    os.environ["DEEPINFER_MUSA_EP_ZERO_SYNC"] = "1"
    os.environ["DEEPINFER_MUSA_EP_CACHE_TMAX"] = "1"
    os.environ["DEEPINFER_MUSA_EP_BF16_COMBINE"] = "1"
    torch.musa.set_device(rank)
    dist.init_process_group("mccl", rank=rank, world_size=WORLD, init_method=f"tcp://127.0.0.1:{port}")
    try:
        dev = torch.device("musa", rank)
        H_R4 = 64

        # (a) Multi-layer Decode zero-sync (T=4 -> n_slots=128 <= 256) + unanimous t_max cache
        T_DEC = 4
        g = torch.Generator(device="cpu").manual_seed(700 + rank)
        x_dec = (torch.randn(T_DEC, H_R4, generator=g) * 0.5).to(dev, torch.bfloat16)
        w_dec = torch.rand(T_DEC, TOPK, generator=g, dtype=torch.float32).to(dev)
        bias_dec = (torch.randn(T_DEC, H_R4, generator=g) * 0.25).to(dev, torch.bfloat16)
        idx_dec = torch.tensor(
            [[(t * TOPK + k + rank) % EXPERTS for k in range(TOPK)] for t in range(T_DEC)],
            dtype=torch.int64,
            device=dev,
        )
        stats_layers = [torch.zeros((EXPERTS // WORLD,), dtype=torch.int32, device=dev) for _ in range(3)]
        buf_dec = dep.EPBuffer(group=dist.group.WORLD, num_max_tokens_per_rank=T_DEC, hidden=H_R4,
                               num_topk=TOPK, num_experts=EXPERTS)

        # Step 0: L0 populates cache, L1 & L2 reuse cache
        h0, _, _, hd0 = buf_dec.dispatch(
            x=x_dec, topk_idx=idx_dec, topk_weights=w_dec,
            cumulative_local_expert_recv_stats=stats_layers[0], num_experts=EXPERTS,
            do_expand=True, do_cpu_sync=False,
        ).current_stream_wait()
        assert buf_dec._cached_step_tmax == T_DEC
        assert len(buf_dec._seen_layer_ptrs) == 1

        buf_dec.dispatch(
            x=x_dec, topk_idx=idx_dec, topk_weights=w_dec,
            cumulative_local_expert_recv_stats=stats_layers[1], num_experts=EXPERTS,
            do_expand=True, do_cpu_sync=False,
        ).current_stream_wait()
        assert len(buf_dec._seen_layer_ptrs) == 2

        h2, _, _, hd2 = buf_dec.dispatch(
            x=x_dec, topk_idx=idx_dec, topk_weights=w_dec,
            cumulative_local_expert_recv_stats=stats_layers[2], num_experts=EXPERTS,
            do_expand=True, do_cpu_sync=False,
        ).current_stream_wait()
        assert len(buf_dec._seen_layer_ptrs) == 3
        out_dec, _ = buf_dec.combine(h2, hd2, bias=bias_dec).current_stream_wait()

        # Step 1: L0 pointer is already seen -> clean reset + re-sync without deadlock
        _, _, _, _ = buf_dec.dispatch(
            x=x_dec, topk_idx=idx_dec, topk_weights=w_dec,
            cumulative_local_expert_recv_stats=stats_layers[0], num_experts=EXPERTS,
            do_expand=True, do_cpu_sync=False,
        ).current_stream_wait()
        assert len(buf_dec._seen_layer_ptrs) == 1 and buf_dec._cached_step_tmax == T_DEC

        # (b) Mixed do_cpu_sync (rank 0 sync=True, ranks 1..7 sync=False) must agree & not deadlock
        buf_mix = dep.EPBuffer(group=dist.group.WORLD, num_max_tokens_per_rank=T_DEC, hidden=H_R4,
                               num_topk=TOPK, num_experts=EXPERTS)
        h_mix, _, _, hd_mix = buf_mix.dispatch(
            x=x_dec, topk_idx=idx_dec, topk_weights=w_dec,
            cumulative_local_expert_recv_stats=stats_layers[0], num_experts=EXPERTS,
            do_expand=True, do_cpu_sync=(rank == 0),
        ).current_stream_wait()
        assert buf_mix._cached_step_tmax is None
        out_mix, _ = buf_mix.combine(h_mix, hd_mix, bias=None).current_stream_wait()

        # (c) Prefill T=128 (world * t_max = 1024 > 64) BF16 combine
        T_PRE = 128
        gp = torch.Generator(device="cpu").manual_seed(900 + rank)
        x_pre = (torch.randn(T_PRE, H_R4, generator=gp) * 0.4).to(dev, torch.bfloat16)
        w_pre = torch.rand(T_PRE, TOPK, generator=gp, dtype=torch.float32).to(dev)
        bias_pre = (torch.randn(T_PRE, H_R4, generator=gp) * 0.2).to(dev, torch.bfloat16)
        idx_pre = torch.tensor(
            [[(t * TOPK + k + rank) % EXPERTS for k in range(TOPK)] for t in range(T_PRE)],
            dtype=torch.int64,
            device=dev,
        )
        buf_pre = dep.EPBuffer(group=dist.group.WORLD, num_max_tokens_per_rank=T_PRE, hidden=H_R4,
                               num_topk=TOPK, num_experts=EXPERTS)
        h_pre, _, _, hd_pre = buf_pre.dispatch(
            x=x_pre, topk_idx=idx_pre, topk_weights=w_pre,
            num_experts=EXPERTS, do_expand=True, do_cpu_sync=True,
        ).current_stream_wait()
        out_pre, _ = buf_pre.combine(h_pre, hd_pre, bias=bias_pre).current_stream_wait()

        torch.musa.synchronize(dev)
        np.savez(
            path.replace(".npz", f".{rank}.npz"),
            out_dec=out_dec.cpu().float().numpy(),
            ref_dec=(x_dec.float() * float(TOPK) + bias_dec.float()).cpu().numpy(),
            out_mix=out_mix.cpu().float().numpy(),
            ref_mix=(x_dec.float() * float(TOPK)).cpu().numpy(),
            out_pre=out_pre.cpu().float().numpy(),
            ref_pre=(x_pre.float() * float(TOPK) + bias_pre.float()).cpu().numpy(),
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_ep8_zero_sync_cache_and_bf16_combine(tmp_path):
    """World=8: unanimous multi-layer t_max cache, mixed do_cpu_sync safety, and T=128 BF16 combine."""
    import multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "ep8_r4.npz")
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_worker_round4, args=(r, out, port)) for r in range(WORLD)]
    try:
        for p in procs:
            p.start()
        for p in procs:
            p.join(DEADLINE_S)
        live = [i for i, p in enumerate(procs) if p.is_alive()]
        assert not live, f"world=8 Round 4 EP test did not finish in {DEADLINE_S}s: live={live}"
        bad = [(i, p.exitcode) for i, p in enumerate(procs) if p.exitcode != 0]
        assert not bad, f"ranks exited non-zero: {bad}"
        for r in range(WORLD):
            d = np.load(out.replace(".npz", f".{r}.npz"))
            for key in ("dec", "mix", "pre"):
                got = torch.from_numpy(d[f"out_{key}"]).reshape(-1)
                ref = torch.from_numpy(d[f"ref_{key}"]).reshape(-1)
                cos = torch.nn.functional.cosine_similarity(got, ref, dim=0).item()
                assert cos >= 0.9995, f"rank {r} {key} cos={cos:.6f}"
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(5)
