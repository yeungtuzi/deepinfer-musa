"""T13c: cross-rank EngramBuffer.fetch (hash -> owner rank / local index) over a real 2-rank group.

Runs one collective-capable process per rank on the visible MUSA cards. The group is built with
`mccl` when available, else `gloo` (the shim only uses CPU collectives: `all_gather` of counts and
two `all_to_all`s per table).
"""
import os
import sys
import pytest
import torch

pytest.importorskip("torch.distributed")

ENP, PER, H, LAYERS = 2, 4096, 64, 2
PADDED = ENP * PER


def _make_tables(seed=0):
    """Global tables, rank-major: rows [rank*PER:(rank+1)*PER] belong to `rank`."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(LAYERS, PADDED, H, generator=g).to(torch.float8_e4m3fn)
    sf = torch.randint(1, 250, (LAYERS, PADDED, 1), generator=g, dtype=torch.uint8)  # one ue8m0 pack per row
    return w, sf


def _cpu_reference(w, sf, hashes):
    """Rows straight out of the global tables: the definition the shim must reproduce."""
    out = []
    for lid in range(LAYERS):
        idx = [int(h) for h in hashes[lid]]
        out.append((w[lid].index_select(0, torch.tensor(idx)).contiguous(),
                    sf[lid].index_select(0, torch.tensor(idx)).contiguous()))
    return out


def _run_child(rank, world, port):
    # One card per rank, renumbered from 0 locally (MUSA renumbers visible cards).
    cards = [c for c in (os.environ.get("MUSA_VISIBLE_DEVICES") or "").replace(" ", ",").split(",") if c]
    if len(cards) >= world:
        os.environ["MUSA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = cards[rank]
    import torch.distributed as dist
    from deepinfer.musa_ops.shims.engram_buffer import HostEngramBuffer

    init = {"init_method": f"tcp://127.0.0.1:{port}", "rank": rank, "world_size": world, "timeout": __import__("datetime").timedelta(seconds=120)}
    # Upstream brings up the worker group with gloo (`worker/base.py:334`) and the shim's exchange
    # runs on CPU tensors, so gloo is the meaningful backend here; T13C_BACKEND=mccl opts into MCCL.
    backend = os.environ.get("T13C_BACKEND", "gloo")
    dist.init_process_group(backend, **init)
    try:
        w, sf = _make_tables()
        # This rank stores only its own contiguous block, as upstream does (engram_parameters.py:27-31).
        lo, hi = rank * PER, (rank + 1) * PER
        buf = HostEngramBuffer(group=dist.group.WORLD)
        buf.padded_rows_per_layer = [PADDED] * LAYERS
        buf.write([w[lid, lo:hi].contiguous() for lid in range(LAYERS)],
                  sfs=[sf[lid, lo:hi].contiguous() for lid in range(LAYERS)])

        # Local-only, remote-only and mixed hashes; identical on every rank (collective fetch).
        local_rows = [rank * PER + 1, rank * PER + PER - 1]
        remote_rows = [(1 - rank) * PER + 0, (1 - rank) * PER + PER // 3]
        mixed = [local_rows[0], remote_rows[0], rank * PER + 2, remote_rows[1], PADDED - 1]
        cases = {"local": [local_rows] * LAYERS, "remote": [remote_rows] * LAYERS, "mixed": [mixed] * LAYERS}

        results = {}
        for name, hashes in cases.items():
            hooks = buf.fetch(torch.tensor(hashes, dtype=torch.int32))
            rows = []
            for h in hooks:
                out = h()
                emb, sfc = (out, None) if not isinstance(out, tuple) else out
                rows.append((emb.cpu(), None if sfc is None else sfc.cpu()))
            results[name] = rows
        ref = {name: _cpu_reference(w, sf, hashes) for name, hashes in cases.items()}

        for name in cases:
            for lid in range(LAYERS):
                (emb, sfc), (rw, rsf) = results[name][lid], ref[name][lid]
                assert emb.shape == (len(cases[name][lid]), H), (name, lid, emb.shape)
                assert torch.equal(emb.view(torch.uint8), rw.view(torch.uint8)), f"{name} L{lid}: weight rows differ"
                if sfc is not None:
                    assert torch.equal(sfc.view(torch.uint8), rsf.view(torch.uint8)), f"{name} L{lid}: sf rows differ"

        # Out-of-range hashes must fail loudly, not silently clamp.
        if rank == 0:
            try:
                buf.fetch(torch.tensor([[PADDED]] * LAYERS, dtype=torch.int32))
                raise SystemExit("out-of-range hash did not raise")
            except IndexError:
                pass
        print(f"CHILD_OK rank={rank}")
    finally:
        dist.destroy_process_group()


def test_cross_rank_fetch_local_remote_mixed():
    import subprocess
    import torch.multiprocessing as mp
    port = 29650 + (os.getpid() % 40)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_run_child, args=(r, ENP, port)) for r in range(ENP)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(300)
    codes = [p.exitcode for p in procs]
    assert codes == [0] * ENP, f"child exit codes {codes}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
