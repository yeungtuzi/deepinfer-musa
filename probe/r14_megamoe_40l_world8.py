"""R14-D2: world=8 (E=384) 40-layer MegaMoE decode microbenchmark.

For BS_total in {1 (asym), 4 (asym), 8, 32, 128} measures three numbers per rank:
  * per-op eager us/layer (warmup 4, iters 20) — directly comparable to R12 logs
  * eager 40-layer wall: 40 consecutive `mxfp4_mega_moe_decode` calls, one sync,
    3 reps, median/min reported (wall = slowest rank, max across ranks)
  * MUSA Graph 40-layer: capture one call, replay 40x, 3 reps, median/min

Theoretical floor (task statement): BS=1 40L = 6 experts x 16.875 MiB x 40 layers
= 3.955 GiB routed weight bytes; at 1300 GB/s => 3.3 ms.

Read-only probe: modifies nothing under deepinfer/ or tests/.
Run inside container deepinfer-musa (all 8 cards idle):
  source /h/deepinfer-musa/scripts/env_musa.sh
  /h/deepinfer-musa/.venv/bin/python probe/r14_megamoe_40l_world8.py
Result JSON: probe/r14_40l_result.json (rank 0).
"""
from __future__ import annotations

import json
import os
import socket
import statistics
import sys
import time

import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

WORLD = 8
E_TOTAL = 384
E_LOCAL = E_TOTAL // WORLD  # 48
H = 5120
I = 2304
TOPK = 6
CLAMP_VAL = 10.0
DEADLINE_S = 300.0

SPECS = [
    ("bs1_asym", [1, 0, 0, 0, 0, 0, 0, 0]),
    ("bs4_asym", [4, 0, 0, 0, 0, 0, 0, 0]),
    ("bs8", [1, 1, 1, 1, 1, 1, 1, 1]),
    ("bs32", [4, 4, 4, 4, 4, 4, 4, 4]),
    ("bs128", [16, 16, 16, 16, 16, 16, 16, 16]),
]


def make_local_mxfp4_weights_gpu(rank: int, e_local: int, n: int, k: int, seed_base: int, device):
    torch.musa.manual_seed(seed_base + rank * 97)
    nib_lo = torch.randint(0, 16, (e_local, n, k // 2), dtype=torch.int32, device=device)
    nib_hi = torch.randint(0, 16, (e_local, n, k // 2), dtype=torch.int32, device=device)
    w_q = ((nib_hi << 4) | nib_lo).to(torch.uint8).contiguous()
    sf_u8 = torch.randint(111, 128, (e_local, n, k // 32), dtype=torch.int32, device=device).to(torch.uint8)
    w_sf = sf_u8.view(torch.int32).transpose(-1, -2).contiguous().transpose(-1, -2)
    return w_q, w_sf


def quant_act_gk32(x_bf16: torch.Tensor):
    t, h = x_bf16.shape
    blk = x_bf16.float().reshape(t, h // 32, 32)
    amax = blk.abs().amax(dim=-1).clamp_min(1e-6)
    raw_sf = amax / 448.0
    exp_u8 = torch.ceil(torch.log2(raw_sf)).clamp(-126, 127).to(torch.int32) + 127
    pow2 = torch.pow(2.0, exp_u8.to(torch.float32) - 127.0)
    q = (blk / pow2.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(t, h)
    sf_i32 = exp_u8.to(torch.uint8).view(torch.int32).contiguous()
    return q.contiguous(), sf_i32


def _worker(rank: int, out_json: str, port: int) -> None:
    import torch.distributed as dist
    from deepinfer.musa_ops import torch_cuda_bridge
    from deepinfer.musa_ops.kernels import mp31_mega_moe_musa

    torch.set_num_threads(1)
    torch_cuda_bridge.install()
    torch.musa.set_device(rank)
    dist.init_process_group("mccl", rank=rank, world_size=WORLD, init_method=f"tcp://127.0.0.1:{port}")
    sym = None
    try:
        dev = torch.device("musa", rank)
        l1_q, l1_sf = make_local_mxfp4_weights_gpu(rank, E_LOCAL, I * 2, H, seed_base=11000, device=dev)
        l2_q, l2_sf = make_local_mxfp4_weights_gpu(rank, E_LOCAL, H, I, seed_base=51000, device=dev)
        sym = mp31_mega_moe_musa.MusaMegaMoESymmBuffer(
            dist.group.WORLD, E_TOTAL, 256, TOPK, H, I, device=dev
        )

        local_results = []
        for idx_s, (label, counts) in enumerate(SPECS):
            t = counts[rank]
            torch.musa.manual_seed(7700 + idx_s * 50 + rank)
            if t > 0:
                x_bf = (torch.randn((t, H), dtype=torch.float32, device=dev) * 1.1).to(torch.bfloat16)
                x_fp8, x_sf = quant_act_gk32(x_bf)
                idx = torch.randint(0, E_TOTAL, (t, TOPK), dtype=torch.int64, device=dev)
                if t >= 2:
                    idx[-1, -1] = -1
                elif rank == 0 and label == "bs1_asym":
                    idx[0, -1] = -1
                tw = torch.rand((t, TOPK), dtype=torch.float32, device=dev) * 0.4 + 0.1
                sym.x[:t].copy_(x_fp8)
                sym.x_sf[:t].copy_(x_sf)
                sym.topk_idx[:t].copy_(idx)
                sym.topk_weights[:t].copy_(tw)
            out = torch.empty((t, H), dtype=torch.bfloat16, device=dev)

            def fn():
                assert mp31_mega_moe_musa.mxfp4_mega_moe_decode(
                    out, l1_q, l1_sf, l2_q, l2_sf, sym, activation_clamp=CLAMP_VAL
                )

            # --- per-op eager (R12-comparable): warmup 4, iters 20 ---
            for _ in range(4):
                fn()
            torch.musa.synchronize(dev)
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(20):
                fn()
            torch.musa.synchronize(dev)
            dist.barrier()
            per_op_us = (time.perf_counter() - t0) * 1e6 / 20

            # --- eager 40-layer wall, 3 reps ---
            eager_reps_ms = []
            for _ in range(3):
                torch.musa.synchronize(dev)
                dist.barrier()
                t0 = time.perf_counter()
                for _ in range(40):
                    fn()
                torch.musa.synchronize(dev)
                eager_reps_ms.append((time.perf_counter() - t0) * 1e3)

            # --- graph 40-layer: capture once, replay 40x, 3 reps ---
            cap_s = torch.cuda.Stream()
            cap_s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(cap_s):
                fn()
            cap_s.synchronize()
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=cap_s):
                fn()
            torch.cuda.current_stream().wait_stream(cap_s)
            dist.barrier()
            graph_reps_ms = []
            for _ in range(3):
                torch.musa.synchronize(dev)
                dist.barrier()
                t0 = time.perf_counter()
                for _ in range(40):
                    g.replay()
                torch.musa.synchronize(dev)
                graph_reps_ms.append((time.perf_counter() - t0) * 1e3)
            del g

            local_results.append({
                "label": label,
                "bs_total": sum(counts),
                "t_local": t,
                "per_op_eager_us": per_op_us,
                "eager40l_ms": eager_reps_ms,
                "graph40l_ms": graph_reps_ms,
            })
            print(f"[rank{rank}] {label}: per_op={per_op_us:.1f}us "
                  f"eager40L={[round(x, 2) for x in eager_reps_ms]}ms "
                  f"graph40L={[round(x, 2) for x in graph_reps_ms]}ms", flush=True)

        all_res = [None] * WORLD
        dist.all_gather_object(all_res, local_results, group=dist.group.WORLD)
        torch.musa.synchronize(dev)
        dist.barrier()
        if rank == 0:
            merged = []
            for j, (label, counts) in enumerate(SPECS):
                per_rank = [r[j] for r in all_res if r is not None]
                # wall = slowest rank
                per_op_us = max(p["per_op_eager_us"] for p in per_rank)
                eager_ms = [max(p["eager40l_ms"][k] for p in per_rank) for k in range(3)]
                graph_ms = [max(p["graph40l_ms"][k] for p in per_rank) for k in range(3)]
                merged.append({
                    "label": label,
                    "bs_total": sum(counts),
                    "per_op_eager_us": per_op_us,
                    "eager40l_ms_median": statistics.median(eager_ms),
                    "eager40l_ms_min": min(eager_ms),
                    "graph40l_ms_median": statistics.median(graph_ms),
                    "graph40l_ms_min": min(graph_ms),
                    "per_rank_t_local": [p["t_local"] for p in per_rank],
                })
            with open(out_json, "w") as f:
                json.dump(merged, f, indent=2)
            print("\n[R14-D2 world=8 40L] (wall = max across ranks)")
            print(f"{'label':10s} | {'BS':>4s} | {'per-op us':>9s} | {'eager40L ms (med/min)':>24s} | {'graph40L ms (med/min)':>24s}")
            for m in merged:
                print(f"{m['label']:10s} | {m['bs_total']:4d} | {m['per_op_eager_us']:9.1f} | "
                      f"{m['eager40l_ms_median']:10.2f}/{m['eager40l_ms_min']:<10.2f}      | "
                      f"{m['graph40l_ms_median']:10.2f}/{m['graph40l_ms_min']:<10.2f}")
    finally:
        try:
            torch.musa.synchronize()
            dist.barrier()
        except Exception:
            pass
        if sym is not None:
            sym.destroy()
        dist.destroy_process_group()


def main() -> None:
    import multiprocessing as mp

    out_json = os.path.join(_PROJECT_ROOT, "probe", "r14_40l_result.json")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(r, out_json, port)) for r in range(WORLD)]
    try:
        for p in procs:
            p.start()
        deadline = time.monotonic() + DEADLINE_S
        for p in procs:
            rem = max(0.1, deadline - time.monotonic())
            p.join(rem)
        live = [i for i, p in enumerate(procs) if p.is_alive()]
        assert not live, f"world=8 worker hung past {DEADLINE_S}s: live={live}"
        bad = [(i, p.exitcode) for i, p in enumerate(procs) if p.exitcode != 0]
        assert not bad, f"world=8 worker exited non-zero: {bad}"
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(5)


if __name__ == "__main__":
    main()