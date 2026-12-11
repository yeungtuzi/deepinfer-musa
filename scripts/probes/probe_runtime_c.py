#!/usr/bin/env python3
"""T3 probe C — PRB-12 MCCL all-reduce latency matrix.
world sizes {2,4,8} x payloads {5 KiB,64 KiB,256 KiB,1 MiB}; >=20 iters per
cell or 30 s wall clock, whichever first; median reported. Run inside
container deepinfer-musa; normally launched via `docker exec -d` writing to
notes/probe_raw_prb12.log."""
import os
import statistics
import subprocess
import sys
import time

PAYLOADS = [5 * 1024, 64 * 1024, 256 * 1024, 1 * 1024 * 1024]
MIN_ITERS = 100
CELL_WALL_S = 30.0


def _rank(world, rank, port):
    import torch
    import torch_musa
    torch.musa.set_device(rank)
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world),
                     MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    import torch.distributed as dist
    dist.init_process_group(backend="mccl", rank=rank, world_size=world)
    dist.barrier()
    for nb in PAYLOADS:
        t = torch.empty(nb, dtype=torch.uint8, device="musa")  # outside timing
        for _ in range(5):
            dist.all_reduce(t)
        torch.musa.synchronize()
        dist.barrier()
        e0 = torch.musa.Event(enable_timing=True)
        e1 = torch.musa.Event(enable_timing=True)
        # device tensor created OUTSIDE the timing loop; events recorded per
        # iteration, sync once after the loop to keep per-AR cost visible.
        ev = [(torch.musa.Event(enable_timing=True),
               torch.musa.Event(enable_timing=True)) for _ in range(MIN_ITERS)]
        t0 = time.monotonic()
        for i in range(MIN_ITERS):
            ev[i][0].record()
            dist.all_reduce(t)
            ev[i][1].record()
        torch.musa.synchronize()
        dts = [a.elapsed_time(b) * 1000.0 for a, b in ev]  # us
        if rank == 0:
            med = statistics.median(dts)
            d = sorted(dts)
            print(f"PRB12 world={world} payload={nb} median_us={med:.2f} "
                  f"iters={len(dts)} p10={d[len(d)//10]:.2f} "
                  f"p90={d[9*len(d)//10]:.2f} min_us={d[0]:.2f} "
                  f"max_us={d[-1]:.2f} wall_s={time.monotonic() - t0:.1f}",
                  flush=True)
        dist.barrier()
    dist.destroy_process_group()


def main():
    for world in (2, 4, 8):
        port = 29620 + world
        print(f"== world={world} (port {port}) ==", flush=True)
        procs = [
            subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--rank", str(r),
                 "--world", str(world), "--port", str(port)],
                stdout=None, stderr=subprocess.STDOUT)
            for r in range(world)
        ]
        deadline = time.monotonic() + 240
        for p in procs:
            p.wait()
            if time.monotonic() > deadline:
                print(f"world={world}: past deadline", flush=True)
                break
        print(f"== world={world} done ==", flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--rank":
        # argv: --rank R --world W --port P
        _rank(int(sys.argv[4]), int(sys.argv[2]), int(sys.argv[6]))
    else:
        main()
