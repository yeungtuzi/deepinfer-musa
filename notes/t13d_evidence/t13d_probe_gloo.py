"""T13d probe: is the gloo mismatch caused by per-rank *local counts* diverging?

Reproduces the only structure in `HostEngramBuffer._exchange_table` (engram_buffer.py:237-247) that
can make ranks disagree on a collective's tensor size. Runs under CPU-only gloo, no model, no MUSA.

  round A: counts derived from a per-rank random hash set  (mirrors real fetch())
  round B: counts forced equal on every rank               (control)

A breaks, B passes => the exchange must not size collectives from local data.
"""
import os, sys
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ENP, ROWS, WIDTH = 4, 64, 256


def worker(rank, world, port, outdir):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    tok = torch.Generator().manual_seed(1234)
    res = {}
    for rnd, divergent in (("A", True), ("B", False)):
        torch.manual_seed(rank + 7)  # each rank sees a different request stream
        hashes = torch.randint(0, ROWS, (64,))
        owner = hashes // (ROWS // ENP)
        remote = owner != rank
        counts = torch.zeros(ENP, dtype=torch.int32)
        for r in range(ENP):
            counts[r] = int((remote & (owner == r)).sum())
        if not divergent:
            counts = torch.full((ENP,), 8, dtype=torch.int32)
        all_counts = [torch.empty(ENP, dtype=torch.int32) for _ in range(ENP)]
        try:
            dist.all_gather(all_counts, counts)  # chunk 1
            width_idx = max(1, max(int(c.max()) for c in all_counts))
            req = torch.zeros(ENP, width_idx, dtype=torch.int32)
            reqs = [torch.empty(ENP, width_idx, dtype=torch.int32) for _ in range(ENP)]
            dist.all_gather(reqs, req)  # chunk 2: width now differs per rank
            res[rnd] = f"OK   local_counts={counts.tolist()} width_idx={width_idx}"
        except Exception as e:
            res[rnd] = f"FAIL local_counts={counts.tolist()} {type(e).__name__}: {str(e)[:160]}"
    with open(os.path.join(outdir, f"probe_rank{rank}.txt"), "w") as f:
        for k, v in res.items():
            f.write(f"round{k} rank{rank} {v}\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    outdir = sys.argv[1]
    mp.spawn(worker, args=(4, 29631, outdir), nprocs=4, join=True)
