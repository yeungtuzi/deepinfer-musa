# SPDX-License-Identifier: Apache-2.0
"""T13j: EP=8 dispatch/combine over the single ``all_gather_into_tensor`` exchange.

T13i replaced the per-peer ``all_to_all_single`` with one equal-sized gather plus a local selection
(MCCL's split check rejects the old shape; per-rank splits take the SendRecv path the T13h core dumps
name). That shape can hang: all eight ranks must issue the same collective in the same order, so the
tests run under an external deadline and report which ranks finished.

Model follows the gate (``--data-parallel-size 0 --expert-parallel-size 8``): every rank holds the
SAME batch and routing table, only the experts are sharded. Routing is non-uniform -- token 0 and the
last token go entirely to rank 0 (the last rank owns nothing and must still join the gather), middle
tokens split between rank 0 and another rank. With the expert left as the identity a token's combined
result is its activation once per slot (``TOPK * x[t]``); ``topk_weights`` are applied inside the
expert (``mlp.py:440``), never by combine.
"""
from __future__ import annotations

import socket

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


def _worker(rank: int, path: str, port: str, shared_batch: int) -> None:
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
        own = int((idx.reshape(-1) // (EXPERTS // WORLD) == rank).sum())
        torch.save({"rows": int(hidden.shape[0]), "own": own, "psum": psum.tolist(),
                    "out": out.detach().cpu().float(), "x": x.detach().cpu().float()}, path)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _run_ep8(tmp_path, shared_batch: bool):
    import multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "ep8.pt")
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(r, out.replace(".pt", f".{r}.pt"), port, int(shared_batch)))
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
        return [torch.load(out.replace(".pt", f".{r}.pt")) for r in range(WORLD)]
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(5)


def test_ep8_dispatch_and_combine(tmp_path):
    """8/8 ranks finish in time, own a partition of the slots, and match the reference."""
    results = _run_ep8(tmp_path, shared_batch=True)
    owned = [r["own"] for r in results]
    assert owned[-1] == 0, f"last rank owns nothing, got {owned[-1]}"
    assert len(set(owned[:-1])) > 1, f"routing must be non-uniform, got {owned}"
    assert sum(owned) == TOKENS * TOPK, f"every slot has exactly one owner, got {owned}"
    assert [int(r["rows"]) for r in results] == owned, f"dispatch rows {[r['rows'] for r in results]}"
    assert sum(r["psum"][-1] for r in results) == sum(owned), f"psum {owned}"
    ref = results[0]["x"].float() * float(TOPK)
    for rank, r in enumerate(results):
        assert r["out"].shape == (TOKENS, HIDDEN), f"rank {rank} rows {tuple(r['out'].shape)}"
        cos = torch.nn.functional.cosine_similarity(r["out"].reshape(-1), ref.reshape(-1), dim=0).item()
        assert cos >= 0.9995, f"rank {rank} cos {cos:.6f} vs torch reference"
        # shared batch: every rank must agree exactly, i.e. the old symmetric result is unchanged
        assert torch.allclose(r["out"], results[0]["out"], atol=1e-5), f"rank {rank} differs from rank 0"


@pytest.mark.xfail(
    strict=False,
    reason="per-rank batch needs a token id in the wire format (dispatch ships activations only); "
           "DP>0 out of scope -- docs/musa/T13_FIRST_RUN.md '已知限制：EP 交换协议不携带 token 身份'",
)
def test_ep8_rank_local_batches(tmp_path):
    """Ranks on different batches must not leak each other's tokens into their combined rows."""
    results = _run_ep8(tmp_path, shared_batch=False)
    for rank, r in enumerate(results):
        ref = r["x"].float() * float(TOPK)          # each rank's own batch, once per slot
        cos = torch.nn.functional.cosine_similarity(r["out"].reshape(-1), ref.reshape(-1), dim=0).item()
        assert cos >= 0.9995, f"rank {rank} cos {cos:.6f} vs its own batch"