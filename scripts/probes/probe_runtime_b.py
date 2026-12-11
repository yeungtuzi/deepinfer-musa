#!/usr/bin/env python3
"""T3 probe B — PRB-06 (MUSAGraph), PRB-07 (Event timing / capture state),
PRB-08 (MCCL backend name + pg options, two processes). Run inside container
deepinfer-musa after `source scripts/env_musa.sh`."""
import ctypes
import inspect
import os
import subprocess
import sys

import torch
import torch_musa


def sec(title):
    print(f"\n=== {title} ===", flush=True)


def prb06():
    sec("PRB-06 MUSAGraph")
    G = torch.musa.MUSAGraph
    print("graph class:", G.__module__ + "." + G.__name__)
    print("torch.cuda.CUDAGraph is MUSAGraph:", torch.cuda.CUDAGraph is G)
    cb = inspect.signature(G.capture_begin)
    ce = inspect.signature(G.capture_end)
    print("capture_begin signature:", cb)
    print("capture_end signature:", ce)
    print("keep_graph accepted:", "keep_graph" in cb.parameters)
    print("public attrs:", [n for n in dir(G) if not n.startswith("_")])
    rt = ctypes.CDLL("/usr/local/musa/lib/libmusart.so")
    for n in ("musaGraphCreate", "musaGraphGetNodes", "musaGraphInstantiate",
              "musaGraphLaunch"):
        print(f"  libmusart.{n}:", "found" if hasattr(rt, n) else "MISSING")
    # zero-allocation capture of a minimal op chain
    x = torch.ones(2048, device="musa")
    y = torch.empty_like(x)
    with torch.musa.stream(torch.musa.Stream()):
        torch.add(x, 1.0, out=y)
    torch.musa.synchronize()
    g = G()
    mem0 = torch.musa.memory_allocated()
    with torch.musa.graph(g):
        torch.add(x, 1.0, out=y)
    mem1 = torch.musa.memory_allocated()
    y.zero_()
    g.replay()
    torch.musa.synchronize()
    print(f"capture mem_allocated delta: {mem1 - mem0} bytes; "
          f"replay verify all==2.0: {bool(torch.all(y == 2.0).item())}")
    print("instance raw-graph attrs:",
          [n for n in dir(g) if "raw" in n.lower()])


def prb07():
    sec("PRB-07 Event timing / capture-period state")
    x = torch.randn(1 << 20, device="musa")
    y = torch.empty_like(x)
    e0 = torch.musa.Event(enable_timing=True)
    e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(50):
        torch.add(x, 1.0, out=y)
    e1.record()
    torch.musa.synchronize()
    dt = e0.elapsed_time(e1)
    print(f"normal stream: elapsed_time={dt:.3f} ms (>0: {dt > 0})")
    ce0 = torch.musa.Event(enable_timing=True)
    ce1 = torch.musa.Event(enable_timing=True)
    g2 = torch.musa.MUSAGraph()
    with torch.musa.graph(g2):
        print("is_current_stream_capturing torch.musa:",
              torch.musa.is_current_stream_capturing())
        try:
            print("is_current_stream_capturing torch.cuda:",
                  torch.cuda.is_current_stream_capturing())
        except Exception as e:
            print("torch.cuda.is_current_stream_capturing raised:",
                  type(e).__name__, str(e)[:120])
        ce0.record()
        torch.add(x, 2.0, out=y)
        ce1.record()
    torch.musa.synchronize()
    try:
        print(f"captured-period events elapsed_time: {ce0.elapsed_time(ce1):.3f} ms")
    except Exception as e:
        print("captured elapsed_time raised:", type(e).__name__, e)


def _rank(backend, rank, port):
    os.environ.update(RANK=str(rank), WORLD_SIZE="2",
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.musa.set_device(rank)
    import torch.distributed as dist
    dist.init_process_group(backend=backend, rank=rank, world_size=2)
    t = torch.ones(64, device="musa")
    dist.all_reduce(t)
    total = float(t.sum().item())
    dist.barrier()
    dist.destroy_process_group()
    print(f"RANK{rank} backend={backend} all_reduce_sum={total} "
          f"ok={total == 128.0}", flush=True)


def prb08():
    sec("PRB-08 MCCL backend name + pg options")
    import torch.distributed as dist
    print("dist.ProcessGroupNCCL present:", hasattr(dist, "ProcessGroupNCCL"))
    try:
        o = dist.ProcessGroupNCCL.Options()
        o.config.max_ctas = 16
        o.config.min_ctas = 16
        print("ProcessGroupNCCL.Options()+config ctas: OK")
    except Exception as e:
        print("PlatformGPU.get_distributed_options path:",
              type(e).__name__, e)
    me = os.path.abspath(__file__)
    for backend, port in (("mccl", 29611), ("nccl", 29612)):
        print(f"-- backend={backend} (2 procs, devices 0/1) --")
        procs = []
        for r in (0, 1):
            procs.append(subprocess.Popen(
                [sys.executable, me, "--rank", str(r), "--backend", backend,
                 "--port", str(port)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
        for r, p in zip((0, 1), procs):
            try:
                out = p.communicate(timeout=80)[0]
            except subprocess.TimeoutExpired:
                p.kill()
                out = f"RANK{r} TIMEOUT(80s)"
            print((out or "").strip()[-500:])


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--rank":
        # argv: --rank R --backend B --port P
        _rank(sys.argv[4], int(sys.argv[2]), int(sys.argv[6]))
        sys.exit(0)
    prb06()
    prb07()
    prb08()
