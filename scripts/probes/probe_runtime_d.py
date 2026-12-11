#!/usr/bin/env python3
"""T3b probe D — PRB-13 MCCL all-to-all latency (DeepEP-equivalent path).

--op alltoall : torch.distributed.all_to_all_single (backend mccl), world in
{2,4,8} x payload in {64,128,256,512 KiB,1 MiB}; median per-cell latency in us,
>=20 timed iters after 5 warmups, device tensors allocated outside the timing
loop; per-cell wall clock capped at 30 s.
--op step86   : same tensor, 86 serial all_to_all_single calls in one timed
region (one decode step = 43 MoE layers x (dispatch+combine), see PRB-12 12.2),
reporting median per-step time AND median per-call time inside that region.

Run inside container deepinfer-musa (env_musa.sh sourced by the caller),
normally via `docker exec -d`. MUST be launched detached: a single-rank
init_process_group blocks until all ranks join.
"""
import os
import statistics
import subprocess
import sys
import time

PAYLOADS = [64, 128, 256, 512, 1024]          # KiB
WARMP   = 5
MIN_ITERS = 20
MAX_ITERS = 4000
CELL_WALL_S = 30.0
STEP_COMMS = 86                               # 43 MoE layers x (dispatch, combine)
HIDDEN = 5120                                 # config.json text_config.hidden_size
TOPK = 6                                      # config.json num_experts_per_tok -> mlp.py:167


def _payload_table() -> str:
    rows = ["payload table (bytes = bs x topk x hidden x 2, bf16 hidden pre-dispatch;",
            "DEEPINFER fp8_mlp default = dp='fp8' (config.py:305), dispatch carries bf16 only",
            "when use_fp8_act=0; fp8 activation would halve it):"]
    for bs in (1, 4):
        for tk in (TOPK, 8):
            rows.append(f"  bs={bs} topk={tk} -> {bs*tk*HIDDEN*2:>9} B "
                        f"({bs*tk*HIDDEN*2/1024:>8.1f} KiB)")
    return "\n".join(rows)


def _cell(rank, world, nbytes, step86):
    import torch
    import torch.distributed as dist
    t = torch.empty(nbytes, dtype=torch.uint8, device="musa")   # outside timing
    out = torch.empty(nbytes, dtype=torch.uint8, device="musa")
    n_calls = STEP_COMMS if step86 else 1
    n_ev = 64 if step86 else MAX_ITERS          # bounded iteration count
    for _ in range(WARMP):                                       # warmup
        dist.all_to_all_single(out, t)
    torch.musa.synchronize()
    dist.barrier()
    t0 = time.monotonic()
    ev = []
    while len(ev) < n_ev and time.monotonic() - t0 < CELL_WALL_S:
        a, b = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
        a.record()
        for _ in range(n_calls):
            dist.all_to_all_single(out, t)
        b.record()
        ev.append((a, b))
    torch.musa.synchronize()
    dts = [a.elapsed_time(b) * 1000.0 for a, b in ev]            # us
    dist.barrier()
    tag = "STEP86" if step86 else "A2A"
    need = MIN_ITERS if not step86 else 10
    if rank == 0 and len(dts) >= need:
        d = sorted(dts)
        n = len(d)
        med = statistics.median(d)
        print(f"PRB13 {tag} world={world} payload={nbytes} median_us={med:.2f} "
              f"iters={n} p10={d[n//10]:.2f} p90={d[9*n//10]:.2f} "
              f"per_call_us={med/n_calls:.2f} "
              f"wall_s={time.monotonic()-t0:.1f}", flush=True)
    elif rank == 0:
        print(f"PRB13 {tag} world={world} payload={nbytes} FAILED iters={len(dts)}"
              f" (need >={need})", flush=True)
    return len(dts) >= need


def _rank(world, rank, port, op):
    import torch
    import torch_musa
    torch.musa.set_device(rank)
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    import torch.distributed as dist
    dist.init_process_group(backend="mccl", rank=rank, world_size=world)
    dist.barrier()
    step86 = op == "step86"
    ok = True
    for kb in PAYLOADS:
        start = time.monotonic()
        ok &= _cell(rank, world, kb * 1024, step86)
        if time.monotonic() - start > CELL_WALL_S + 30:
            if rank == 0:
                print(f"PRB13 WARN world={world} payload={kb} KiB exceeded "
                      f"cell budget {time.monotonic()-start:.0f}s", flush=True)
            break
    dist.destroy_process_group()
    return ok


def main(argv):
    if len(argv) >= 2 and argv[0] == "--rank":
        rank = int(argv[1])
        world = int(os.environ["W"])
        port = int(os.environ["P"])
        ok = _rank(world, rank, port, os.environ["OP"])
        sys.stdout.flush()
        os._exit(0 if ok else 1)
    op = "step86" if "--op" in argv and argv[argv.index("--op") + 1] == "step86" else "alltoall"
    worlds = [int(x) for x in os.environ.get("WORLDS", "2,4,8").split(",")]
    print(_payload_table(), flush=True)
    print(f"probe_d op={op} worlds={worlds} payloads_KiB={PAYLOADS}", flush=True)
    fail = []
    for world in worlds:
        port = 29660 + world
        w = os.environ.copy()
        w.update(W=str(world), P=str(port), OP=op)
        t0 = time.monotonic()
        procs = [subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--rank", str(r)], env=w,
            stdout=None, stderr=subprocess.STDOUT) for r in range(world)]
        rcs = [p.wait(timeout=900) for p in procs]   # bound: 900 s per world
        print(f"== world={world} rc={rcs} wall_s={time.monotonic()-t0:.1f}", flush=True)
        if any(rcs):
            fail.append(world)
    print(f"PROBE_D_DONE op={op} exit={1 if fail else 0} failed_worlds={fail}", flush=True)
    return 1 if fail else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    sys.exit(main(sys.argv[1:]))
