"""T13h: which collective hangs in the EP8 profile run?

Evidence so far (T13f/T13g/T13h, see docs/musa/T13_FIRST_RUN.md §15): every gate run dies at
~520 s with `musaFree(rc=702)` x N. The device-side core dumps (`core_*.mudmp`) record the first
command that reported the timeout -- always in stream 61, never in a compute stream:

  t13b 12:43 / 12:58 / 13:11  imcclDevKernel_SendRecv
  t13g 13:44:43-44            imcclDevKernel_SendRecv, imcclDevKernel_AllGather_RING_S

The Python traceback (`kv_ops.py:111` -> `nonzero`) is the host thread that happened to call into
MUSA next; it is not the kernel that has to complete first. This probe asks the device directly,
without touching the gate: run the peer-created MUSA process group the same way the engine does and
synchronize a launch-blocking device on a lone rank. A kernel that never gets its token rounds from
its peers shows up as `MUSA error: the launch timed out and was terminated` at the synchronize, with
a core dump naming the kernel that is still resident.

Usage (inside container deepinfer-musa, from the repo root):
  WORLD=8 python3 scripts/probes/probe_mccl_hang.py          # full EP8 group
  WORLD=2 python3 scripts/probes/probe_mccl_hang.py          # 2-rank control
Findings (kept here so the next round does not repeat them, see T13_FIRST_RUN.md §15):
  * `import deepinfer` + `deepinfer.PLATFORM` is required first: the MUSA bridge is what makes the
    engine's default gloo group + `new_group(mccl)` pattern work; a bare torch_musa import
    fails MCCL collectives with "invalid usage" (or "unhandled musa error" under launch blocking).
  * `T13H_ATTRS=1` prints MU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT (=1: a per-launch watchdog is on).
  * `T13H_CREATE_STREAMS=N` creates N streams before the collective (stream-index hypothesis).
  * `T13H_NO_OP=1` skips the group-wide all-reduce (isolates the peer-creation step).
"""
from __future__ import annotations

import os
import time
import traceback

import torch  # noqa: F401
import torch.distributed as dist
import torch_musa  # noqa: F401

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _log(rank: int, msg: str) -> None:
    print(f"[t13h rank {rank}] {msg}", flush=True)


def _init_deepinfer(rank: int) -> None:
    """Let `deepinfer` (package __init__ / platform) initialise MUSA and MCCL the way the engine does."""
    sys_path = [os.path.join(REPO_ROOT, "examples"), REPO_ROOT]
    for p in sys_path:
        if p not in sys.path:
            sys.path.insert(0, p)
    t0 = time.perf_counter()
    import deepinfer  # noqa: F401  (loads platform patch_imports + torch_cuda_bridge + process group shim)

    deepinfer.PLATFORM  # noqa: B018  (forces get_platform(): binds ParallelProcessGroup + bridges torch.cuda)
    _log(rank, f"PLATFORM={deepinfer.PLATFORM.name} backend={deepinfer.PLATFORM.distributed_backend}")

    from deepinfer.model_executor.parallel_utils.parallel_state import (
        ParallelProcessGroup,
    )

    _log(rank, f"import deepinfer ok in {time.perf_counter() - t0:.2f}s pg_class={type(ParallelProcessGroup()).__name__}")


def _init(rank: int, world: int) -> tuple:
    """Same call pattern as `deepinfer/worker/base.py:334` + `parallel_state.create_process_groups`:
    a gloo default group over TCP, then every device group created with `dist.new_group(backend=...)`.
    """
    os.environ["MUSA_VISIBLE_DEVICES"] = str(rank)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    if os.environ.get("T13H_IMPORT_DEEPINFER") == "1":
        _init_deepinfer(rank)
    torch.musa.set_device(0)
    port = os.environ.get("MASTER_PORT", "29621")
    backend = os.environ.get("T13H_BACKEND", "mccl")
    t0 = time.perf_counter()
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world,
        init_method=f"tcp://127.0.0.1:{port}",
    )
    _log(rank, f"init_process_group(gloo) ok world={world} in {time.perf_counter() - t0:.2f}s")
    # create_process_groups calls new_group once for the world, once per (trivial) local group, ...
    t1 = time.perf_counter()
    groups = [dist.new_group(list(range(world)), backend=backend, pg_options=dist.ProcessGroupMCCL.Options())]
    for r in range(world):
        groups.append(dist.new_group([r], backend=backend, pg_options=dist.ProcessGroupMCCL.Options()))
    _log(rank, f"new_group({backend}) x{len(groups)} ok in {time.perf_counter() - t1:.2f}s")
    return groups


def _sync(rank: int, tag: str, arrh: torch.Tensor) -> None:
    torch.musa.synchronize()
    _log(rank, f"{tag} synced first={float(arrh[0]):.4f} device={arrh.device}")


def _spawn(world: int, port: str) -> int:
    """Spawn `world` independent processes, one per card, exactly like the engine's runner."""
    import subprocess
    import sys

    env = dict(os.environ)
    env.update({"WORLD": str(world), "MASTER_PORT": port, "PYTHONPATH": REPO_ROOT + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")})
    procs = []
    for rank in range(world):
        child = dict(env, RANK=str(rank))
        procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__)], env=child))
    codes = [p.wait() for p in procs]
    print(f"[t13h parent] world={world} exit_codes={codes}", flush=True)
    return 0 if all(c == 0 for c in codes) else 1


def main() -> None:
    if "RANK" not in os.environ:
        world = int(os.environ.get("WORLD", "8"))
        port = os.environ.get("MASTER_PORT", "29622")
        raise SystemExit(_spawn(world, port))
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD"])
    groups = _init(rank, world)
    world_group = groups[0]
    t = torch.arange(4096, dtype=torch.float32, device="musa") * (rank + 1)
    _sync(rank, "before-group-op", t)
    if int(os.environ.get("T13H_CREATE_STREAMS", "0") or 0):
        n = int(os.environ["T13H_CREATE_STREAMS"])
        torch.musa.synchronize()
        streams = [torch.musa.Stream() for _ in range(n)]
        _sync(rank, f"after-create-{n}-streams", t)

    if os.environ.get("T13H_NO_OP") != "1":
        # The engine issues every device group's work as process-group collectives on the device
        # tensors (`dist.all_reduce(..., group=...)`); MCCL is the only backend used for them.
        buf = t.clone()
        for tag, grp in (("world", world_group),) + tuple((f"local{r}", g) for r, g in enumerate(groups[1:])):
            t0 = time.perf_counter()
            try:
                dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=grp)
                _log(rank, f"all_reduce[{tag}] returned in {time.perf_counter() - t0:.3f}s")
            except BaseException:
                _log(rank, f"all_reduce[{tag}] raised:\n" + traceback.format_exc(limit=2))
                raise
            _sync(rank, f"after-all_reduce[{tag}]", buf)

    # Advanced indexing / nonzero on the synchronizing device: the call the gate's traceback blamed.
    seg = torch.arange(128, device="musa", dtype=torch.int64)
    mask = seg < (128 - rank)
    _log(rank, f"before-nonzero mask_sum={int(mask.sum())}")
    nz = mask.nonzero()
    _sync(rank, "after-nonzero", nz.flatten().float().clamp(min=0)[:1] if nz.numel() else torch.zeros(1, device="musa"))
    _log(rank, f"nonzero ok rows={nz.shape[0]}")
    dist.barrier()
    _log(rank, "barrier ok DONE")
    dist.destroy_process_group()


if __name__ == "__main__":
    import sys

    sys.path.insert(0, REPO_ROOT)
    main()

# --- T13h follow-up: why does MCCL return "invalid usage" in an isolated probe? -------------------
# The gate's MCCL stream is #61; a fresh process starts its device streams at low numbers. If a group
# collective needs a stream index the runtime cannot serve, the same `invalid usage` appears. This
# mode reports the device attributes and the stream/collective indices seen from a bare process.

def _attrs() -> None:
    import ctypes

    import torch_musa

    print(f"torch_musa={torch_musa.__version__}")
    for name in ("MU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED",):
        print(name, getattr(torch_musa, name, "n/a"))
    print("have_musaSetDeviceFlags", hasattr(torch_musa, "musaSetDeviceFlags"))
    lib = os.environ.get("MUSA_HOME", "/usr/local/musa") + "/lib/libmusart.so"
    try:
        rt = ctypes.CDLL(lib)
        for attr, label in ((17, "KERNEL_EXEC_TIMEOUT"), (32, "CONCURRENT_KERNELS"), (37, "CAN_MAP_HOST_MEMORY")):
            out = ctypes.c_int(0)
            rc = rt.musaDeviceGetAttribute(ctypes.byref(out), attr, 0)
            print(f"attr[{attr}]={label} rc={rc} value={out.value}")
    except Exception as exc:  # noqa: BLE001
        print("musart attr probe failed", exc)
    for key in dir(torch_musa):
        if key.startswith("MU_DEVICE_ATTRIBUTE_") and ("STREAM" in key or "CONCURRENT" in key or "TIMEOUT" in key):
            try:
                print(key, torch_musa.musaDeviceGetAttribute(getattr(torch_musa, key)))
            except Exception as exc:  # noqa: BLE001
                print(key, "err", exc)
    print("initial_stream", torch.musa.current_stream().cuda_stream if hasattr(torch.musa.current_stream(), "cuda_stream") else "n/a")
    x = torch.ones(8, device="musa")
    print("after_alloc_stream", torch.musa.current_stream())
    s2 = torch.musa.Stream()
    print("new_stream", s2)
    del x


if os.environ.get("T13H_ATTRS") == "1":
    _attrs()
