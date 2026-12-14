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
        # T13f: `gather_sf` now hands `write` this rank's own sf rows (host), not an all-gathered
        # table; `write`/`fetch` must take both shapes. Alternate the two per test run.
        sfs = ([sf[lid, lo:hi].contiguous() for lid in range(LAYERS)] if os.environ.get("T13C_SF", "local") == "local"
               else [sf[lid].contiguous() for lid in range(LAYERS)])
        buf.write([w[lid, lo:hi].contiguous() for lid in range(LAYERS)], sfs=sfs)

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


def _run_sf_device_child(rank, world, port):
    """T13f: a device-resident sf handed to `write` must land on host and still fetch correctly.

    Reproduces the production split exactly: weights and index on host, sf coming back from an
    `all_gather_into_tensor` on the MCCL `engram_group`, i.e. on `musa:rank`. Before the fix the
    hook mixed a pinned `index_select(out=)` with a device sf and MUSA raised
    `Index should be on GPU device` (docs/musa/T13_FIRST_RUN.md, T13f).
    """
    cards = [c for c in (os.environ.get("MUSA_VISIBLE_DEVICES") or "").replace(" ", ",").split(",") if c]
    if len(cards) >= world:
        os.environ["MUSA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = cards[rank]
    import torch.distributed as dist
    from deepinfer.musa_ops.shims.engram_buffer import HostEngramBuffer

    init = {"init_method": f"tcp://127.0.0.1:{port}", "rank": rank, "world_size": world,
            "timeout": __import__("datetime").timedelta(seconds=120)}
    dist.init_process_group("gloo", **init)
    try:
        w, sf = _make_tables()
        lo, hi = rank * PER, (rank + 1) * PER
        # Stand-in for `gather_sf`'s all-gather: the full table, materialised on this rank's device.
        sf_dev = sf.to("musa", non_blocking=False)
        assert sf_dev.device.type == "musa"
        buf = HostEngramBuffer(group=dist.group.WORLD)
        buf.padded_rows_per_layer = [PADDED] * LAYERS
        buf.write([w[lid, lo:hi].contiguous() for lid in range(LAYERS)], sfs=[sf_dev[lid] for lid in range(LAYERS)])
        # `write` must have landed every stored sf row on the host.
        assert all(t.device.type == "cpu" for t in buf._sfs_u8), [str(t.device) for t in buf._sfs_u8]

        local_rows = [rank * PER + 1, rank * PER + PER - 1]
        remote_rows = [(1 - rank) * PER + 0, (1 - rank) * PER + PER // 3]
        cases = {"local": [local_rows] * LAYERS, "remote": [remote_rows] * LAYERS,
                 "mixed": [[local_rows[0], remote_rows[0], remote_rows[1], PADDED - 1]] * LAYERS}
        for name, hashes in cases.items():
            hooks = buf.fetch(torch.tensor(hashes, dtype=torch.int32))
            ref = _cpu_reference(w, sf, hashes)
            for lid, h in enumerate(hooks):
                emb, sfc = h()
                rw, rsf = ref[lid]
                assert torch.equal(emb.cpu().view(torch.uint8), rw.view(torch.uint8)), f"{name} L{lid}: weight rows differ"
                assert torch.equal(sfc.cpu().view(torch.uint8), rsf.view(torch.uint8)), f"{name} L{lid}: sf rows differ"
        print(f"CHILD_OK_SF_DEVICE rank={rank}")
    finally:
        dist.destroy_process_group()


def test_alloc_pinned_never_returns_a_device_tensor():
    """T13f: `pin_memory=True` can hand back `musa:N` on this build; staging must stay on host.

    The gate runs hit exactly that: an 11.45 GiB "pinned" table came back as `musa:0`, which is
    what made `fetch()` fail with `Index should be on GPU device`.
    """
    from deepinfer.musa_ops.shims.engram_buffer import _alloc_pinned

    for shape, dtype in (((64, 256), torch.float8_e4m3fn), ((64, 8), torch.int32), ((4, 3), torch.uint8)):
        t, _ptr = _alloc_pinned(shape, dtype)
        assert t.device.type == "cpu", f"{shape}: staging landed on {t.device}"
        assert tuple(t.shape) == shape and t.dtype == dtype


def test_pack_sf_host_matches_upstream_formula_and_stays_on_host():
    """T13f: the host packer must equal upstream `_pack_ue8m0_to_int` and never return a device tensor."""
    from deepinfer.musa_ops.shims.engram_buffer import pack_sf_host

    g = torch.Generator().manual_seed(7)
    sf = torch.ldexp(torch.ones(16, 8, dtype=torch.float32), torch.randint(-6, 7, (16, 8), generator=g))
    want = torch.floor_divide(sf.contiguous().view(torch.int32), 1 << 23).to(torch.uint8).view(torch.int32)
    got = pack_sf_host(sf)
    assert got.device.type == "cpu" and got.dtype == torch.int32
    assert torch.equal(got, want)


def test_cross_rank_fetch_local_remote_mixed():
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


def test_cross_rank_fetch_device_sf_shard():
    """T13f: device-side sf shard is coerced to host and fetches stay bit-exact."""
    import torch.multiprocessing as mp
    port = 29690 + (os.getpid() % 40)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_run_sf_device_child, args=(r, ENP, port)) for r in range(ENP)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(300)
    codes = [p.exitcode for p in procs]
    assert codes == [0] * ENP, f"child exit codes {codes}"


def _run_interleaved_4rank_child(rank, world, port):
    cards = [c for c in (os.environ.get("MUSA_VISIBLE_DEVICES") or "").replace(" ", ",").split(",") if c]
    if len(cards) >= world:
        os.environ["MUSA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = cards[rank]
    import torch.distributed as dist
    from deepinfer.musa_ops.shims.engram_buffer import HostEngramBuffer

    per, h, layers = 1024, 64, 2
    padded = world * per
    g = torch.Generator().manual_seed(123)
    w = torch.randn(layers, padded, h, generator=g).to(torch.float8_e4m3fn)
    sf = torch.randint(1, 250, (layers, padded, 1), generator=g, dtype=torch.uint8)
    init = {"init_method": f"tcp://127.0.0.1:{port}", "rank": rank, "world_size": world,
            "timeout": __import__("datetime").timedelta(seconds=120)}
    dist.init_process_group("gloo", **init)
    try:
        lo, hi = rank * per, (rank + 1) * per
        buf = HostEngramBuffer(group=dist.group.WORLD)
        buf.padded_rows_per_layer = [padded] * layers
        buf.write([w[lid, lo:hi].contiguous() for lid in range(layers)],
                  sfs=[sf[lid, lo:hi].contiguous() for lid in range(layers)])

        # Deliberately uneven per-owner counts & interleaved order (Catches fixed [:n] offset
        # and owner-order placement bugs that ENP=2 misses).
        per_rank_hashes = {
            0: [
                [3 * per + 5, 1 * per + 11, 2 * per + 7, rank * per + 1, 2 * per + 99, 3 * per + 400, 2 * per + 3, -1],
                [2 * per + 10, 3 * per + 20, 1 * per + 30, 0 * per + 2, 3 * per + 21, 1 * per + 31, 2 * per + 12, 3 * per + 22],
            ],
            1: [
                [0 * per + 17, 3 * per + 88, 0 * per + 5, 2 * per + 61, 1 * per + 4, 0 * per + 900, 3 * per + 12, 2 * per + 45],
                [3 * per + 50, 0 * per + 60, 2 * per + 70, 0 * per + 61, 3 * per + 51, 1 * per + 9, -1, 0 * per + 62],
            ],
            2: [
                [1 * per + 44, 0 * per + 33, 3 * per + 22, 1 * per + 45, 0 * per + 34, 2 * per + 8, 1 * per + 46, 0 * per + 35],
                [0 * per + 77, 1 * per + 88, 3 * per + 99, 1 * per + 89, 2 * per + 1, 3 * per + 100, 0 * per + 78, 1 * per + 90],
            ],
            3: [
                [2 * per + 15, 0 * per + 25, 1 * per + 35, 3 * per + 45, 2 * per + 16, 1 * per + 36, 0 * per + 26, 2 * per + 17],
                [-1, 2 * per + 250, 1 * per + 150, 0 * per + 50, 1 * per + 151, 2 * per + 251, 1 * per + 152, 0 * per + 51],
            ],
        }
        hashes = per_rank_hashes[rank]
        hooks = buf.fetch(torch.tensor(hashes, dtype=torch.int32))
        for lid, hook in enumerate(hooks):
            emb, sfc = hook()
            got_w = emb.cpu().view(torch.uint8)
            got_sf = sfc.cpu().view(torch.uint8)
            for pos, hid in enumerate(hashes[lid]):
                if hid < 0:
                    assert torch.all(got_w[pos] == 0), f"rank={rank} L{lid} pos={pos}: expected 0 for -1"
                    assert torch.all(got_sf[pos] == 127), f"rank={rank} L{lid} pos={pos}: expected 127 sf for -1"
                else:
                    assert torch.equal(got_w[pos], w[lid, hid].view(torch.uint8)), f"rank={rank} L{lid} pos={pos} hid={hid}: weight mismatch"
                    assert torch.equal(got_sf[pos], sf[lid, hid].view(torch.uint8)), f"rank={rank} L{lid} pos={pos} hid={hid}: sf mismatch"
        buf.destroy()
        print(f"CHILD_OK_4RANK rank={rank}")
    finally:
        dist.destroy_process_group()


def test_cross_rank_fetch_interleaved_4ranks():
    import torch.multiprocessing as mp
    port = 29730 + (os.getpid() % 40)
    ctx = mp.get_context("spawn")
    world = 4
    procs = [ctx.Process(target=_run_interleaved_4rank_child, args=(r, world, port)) for r in range(world)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(300)
    codes = [p.exitcode for p in procs]
    assert codes == [0] * world, f"4-rank child exit codes {codes}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
