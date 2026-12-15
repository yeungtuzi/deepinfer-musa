"""8-GPU (world=8) accuracy, MUSA Graph, and head-to-head Decode benchmark for native MP31 MXFP4 MegaMoE."""
from __future__ import annotations

import json
import os
import socket
import time

import pytest
import torch
import torch.nn.functional as F

if not hasattr(torch, "musa") or not torch.musa.is_available():
    pytest.skip("MUSA device required", allow_module_level=True)


WORLD = 8
E_TOTAL = 384
E_LOCAL = E_TOTAL // WORLD
H = 5120
I = 2304
TOPK = 6
CLAMP_VAL = 10.0
DEADLINE_S = 180.0

_FP4_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _make_local_mxfp4_weights_gpu(rank: int, E_local: int, N: int, K: int, *, seed_base: int, device: torch.device):
    """Fast GPU-side generation of rank's E_local MXFP4 weights in TMA col-major SF layout."""
    torch.musa.manual_seed(seed_base + rank * 97)
    nib_lo = torch.randint(0, 16, (E_local, N, K // 2), dtype=torch.int32, device=device)
    nib_hi = torch.randint(0, 16, (E_local, N, K // 2), dtype=torch.int32, device=device)
    w_q = ((nib_hi << 4) | nib_lo).to(torch.uint8).contiguous()
    sf_u8 = torch.randint(111, 128, (E_local, N, K // 32), dtype=torch.int32, device=device).to(torch.uint8)
    # Match TMA col-major [E_local, N, K//128] int32 view used by process_moe_weight
    w_sf = sf_u8.view(torch.int32).transpose(-1, -2).contiguous().transpose(-1, -2)
    return w_q, w_sf


def _dequant_local_expert_gpu(q_e: torch.Tensor, sf_e: torch.Tensor, lut_gpu: torch.Tensor) -> torch.Tensor:
    N, K_half = q_e.shape
    K = K_half * 2
    lo = (q_e & 0x0F).to(torch.int64)
    hi = ((q_e >> 4) & 0x0F).to(torch.int64)
    nib_all = torch.stack([lo, hi], dim=-1).reshape(N, K)
    vals = lut_gpu[nib_all]
    sf_u8 = sf_e.contiguous().view(torch.uint8).reshape(N, K // 32)
    scales = torch.pow(2.0, sf_u8.to(torch.float32) - 127.0).unsqueeze(-1).expand(N, K // 32, 32).reshape(N, K)
    return vals * scales


def _quant_act_gk32(x_bf16: torch.Tensor):
    T, hidden = x_bf16.shape
    if T == 0:
        dev = x_bf16.device
        return (
            torch.empty((0, hidden), dtype=torch.float8_e4m3fn, device=dev),
            torch.empty((0, hidden // 128), dtype=torch.int32, device=dev),
            torch.empty((0, hidden), dtype=torch.float32, device=dev),
        )
    blk = x_bf16.float().reshape(T, hidden // 32, 32)
    amax = blk.abs().amax(dim=-1).clamp_min(1e-6)
    raw_sf = amax / 448.0
    exp_u8 = torch.ceil(torch.log2(raw_sf)).clamp(-126, 127).to(torch.int32) + 127
    pow2 = torch.pow(2.0, exp_u8.to(torch.float32) - 127.0)
    q = (blk / pow2.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(T, hidden)
    sf_i32 = exp_u8.to(torch.uint8).view(torch.int32).contiguous()
    deq = (q.float().reshape(T, hidden // 32, 32) * pow2.unsqueeze(-1)).reshape(T, hidden)
    return q.contiguous(), sf_i32, deq


def _distributed_ref_moe_gpu(
    x_deq: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    l1_q: torch.Tensor,
    l1_sf: torch.Tensor,
    l2_q: torch.Tensor,
    l2_sf: torch.Tensor,
    lut_gpu: torch.Tensor,
    counts: list[int],
    rank: int,
    clamp_val: float,
    e_local: int = E_LOCAL,
) -> torch.Tensor:
    """Compute exact 8-GPU FP32 reference distributedly: each rank evaluates its local experts on GPU."""
    import torch.distributed as dist

    dev = l1_q.device
    t_local = counts[rank]
    t_max = max(counts)
    x_pad = torch.zeros((t_max, H), dtype=torch.float32, device=dev)
    idx_pad = torch.full((t_max, TOPK), -1, dtype=torch.int64, device=dev)
    w_pad = torch.zeros((t_max, TOPK), dtype=torch.float32, device=dev)
    if t_local > 0:
        x_pad[:t_local].copy_(x_deq)
        idx_pad[:t_local].copy_(topk_idx)
        w_pad[:t_local].copy_(topk_w)

    all_x = torch.empty((WORLD, t_max, H), dtype=torch.float32, device=dev)
    all_idx = torch.empty((WORLD, t_max, TOPK), dtype=torch.int64, device=dev)
    all_w = torch.empty((WORLD, t_max, TOPK), dtype=torch.float32, device=dev)
    dist.all_gather_into_tensor(all_x, x_pad, group=dist.group.WORLD)
    dist.all_gather_into_tensor(all_idx, idx_pad, group=dist.group.WORLD)
    dist.all_gather_into_tensor(all_w, w_pad, group=dist.group.WORLD)

    # Global partial output [WORLD, t_max, H] flattened to [WORLD * t_max, H]
    flat_x = all_x.reshape(WORLD * t_max, H)
    flat_idx = all_idx.reshape(WORLD * t_max, TOPK)
    flat_w = all_w.reshape(WORLD * t_max, TOPK)
    partial = torch.zeros((WORLD * t_max, H), dtype=torch.float32, device=dev)

    e_lo = rank * e_local
    e_hi = e_lo + e_local
    flat_slots = flat_idx.reshape(-1)
    mine_mask = (flat_slots >= e_lo) & (flat_slots < e_hi)
    if bool(mine_mask.any().item()):
        active_experts = sorted({int(v) - e_lo for v in flat_slots[mine_mask].tolist()})
        for le in active_experts:
            ge = e_lo + le
            w1 = _dequant_local_expert_gpu(l1_q[le], l1_sf[le], lut_gpu)
            w2 = _dequant_local_expert_gpu(l2_q[le], l2_sf[le], lut_gpu)
            tok_pos, slot_pos = torch.nonzero(flat_idx == ge, as_tuple=True)
            xin = flat_x.index_select(0, tok_pos)
            gu = xin @ w1.t()
            gate = gu[:, :I].clamp(max=clamp_val)
            up = gu[:, I:].clamp(min=-clamp_val, max=clamp_val)
            act = F.silu(gate) * up
            dn = act @ w2.t()
            wt = flat_w[tok_pos, slot_pos].unsqueeze(-1)
            contrib = dn * wt
            for j, tp in enumerate(tok_pos.tolist()):
                partial[tp].add_(contrib[j])

    dist.all_reduce(partial, op=dist.ReduceOp.SUM, group=dist.group.WORLD)
    partial_view = partial.reshape(WORLD, t_max, H)
    return partial_view[rank, :t_local].contiguous()


def _accuracy_worker(rank: int, out_json: str, port: int) -> None:
    import torch.distributed as dist
    from deepinfer.musa_ops.kernels import mp31_mega_moe_musa

    torch.set_num_threads(1)
    torch.musa.set_device(rank)
    dist.init_process_group("mccl", rank=rank, world_size=WORLD, init_method=f"tcp://127.0.0.1:{port}")
    sym = None
    try:
        dev = torch.device("musa", rank)
        lut_gpu = torch.tensor(_FP4_LUT, dtype=torch.float32, device=dev)
        l1_q, l1_sf = _make_local_mxfp4_weights_gpu(rank, E_LOCAL, I * 2, H, seed_base=10000, device=dev)
        l2_q, l2_sf = _make_local_mxfp4_weights_gpu(rank, E_LOCAL, H, I, seed_base=50000, device=dev)
        sym = mp31_mega_moe_musa.MusaMegaMoESymmBuffer(
            dist.group.WORLD, E_TOTAL, 256, TOPK, H, I, device=dev
        )

        cases = [
            ("bs1_asym", [1 if r == 0 else 0 for r in range(WORLD)]),
            ("bs8", [1] * WORLD),
            ("bs32", [4] * WORLD),
            ("bs128", [16] * WORLD),
            ("bs256", [32] * WORLD),
        ]

        local_results = {}
        for case_idx, (label, counts) in enumerate(cases):
            T = counts[rank]
            torch.musa.manual_seed(900 + case_idx * 100 + rank)
            if T > 0:
                x_bf16 = (torch.randn((T, H), dtype=torch.float32, device=dev) * 1.5).to(torch.bfloat16)
                x_fp8, x_sf, x_deq = _quant_act_gk32(x_bf16)
                topk_idx = torch.randint(0, E_TOTAL, (T, TOPK), dtype=torch.int64, device=dev)
                if T >= 2:
                    topk_idx[-1, -1] = -1
                elif rank == 0 and label == "bs1_asym":
                    topk_idx[0, -1] = -1
                topk_w = torch.rand((T, TOPK), dtype=torch.float32, device=dev) * 0.5 + 0.1
                sym.x[:T].copy_(x_fp8)
                sym.x_sf[:T].copy_(x_sf)
                sym.topk_idx[:T].copy_(topk_idx)
                sym.topk_weights[:T].copy_(topk_w)
                out = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
            else:
                x_deq = torch.empty((0, H), dtype=torch.float32, device=dev)
                topk_idx = torch.empty((0, TOPK), dtype=torch.int64, device=dev)
                topk_w = torch.empty((0, TOPK), dtype=torch.float32, device=dev)
                out = torch.empty((0, H), dtype=torch.bfloat16, device=dev)

            ok = mp31_mega_moe_musa.mxfp4_mega_moe_decode(
                out, l1_q, l1_sf, l2_q, l2_sf, sym, activation_clamp=CLAMP_VAL
            )
            assert ok, f"rank {rank} {label} returned False"
            torch.musa.synchronize(dev)

            ref = _distributed_ref_moe_gpu(
                x_deq, topk_idx, topk_w, l1_q, l1_sf, l2_q, l2_sf, lut_gpu, counts, rank, CLAMP_VAL
            )
            if T > 0:
                out_f = out.float()
                assert torch.isfinite(out_f).all(), f"rank {rank} {label} non-finite"
                cos = float(F.cosine_similarity(out_f.reshape(-1), ref.reshape(-1), dim=0).item())
                local_results[label] = cos

        all_res: list[dict[str, float] | None] = [None] * WORLD
        dist.all_gather_object(all_res, local_results, group=dist.group.WORLD)
        torch.musa.synchronize(dev)
        dist.barrier()
        if rank == 0:
            summary = {}
            for label, _ in cases:
                vals = [d[label] for d in all_res if d is not None and label in d]
                summary[label] = {
                    "min_cos": min(vals),
                    "mean_cos": sum(vals) / len(vals),
                    "per_rank": vals,
                }
            with open(out_json, "w") as f:
                json.dump(summary, f, indent=2)
    finally:
        try:
            torch.musa.synchronize()
            dist.barrier()
        except Exception:
            pass
        if sym is not None:
            sym.destroy()
        dist.destroy_process_group()


def _bench_worker(rank: int, out_json: str, port: int) -> None:
    import torch.distributed as dist
    from deepinfer.musa_ops import torch_cuda_bridge
    from deepinfer.musa_ops.kernels import mp31_mega_moe_musa
    from deepinfer.musa_ops.shims import deep_ep_shim as dep
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg
    from deepinfer.musa_ops.shims import tile_kernels_shim as tk_shim

    torch.set_num_threads(1)
    torch_cuda_bridge.install()
    torch.musa.set_device(rank)
    dist.init_process_group("mccl", rank=rank, world_size=WORLD, init_method=f"tcp://127.0.0.1:{port}")
    sym = None
    ep_buf = None
    try:
        dev = torch.device("musa", rank)
        l1_q, l1_sf = _make_local_mxfp4_weights_gpu(rank, E_LOCAL, I * 2, H, seed_base=11000, device=dev)
        l2_q, l2_sf = _make_local_mxfp4_weights_gpu(rank, E_LOCAL, H, I, seed_base=51000, device=dev)

        sym = mp31_mega_moe_musa.MusaMegaMoESymmBuffer(
            dist.group.WORLD, E_TOTAL, 256, TOPK, H, I, device=dev
        )
        ep_buf = dep.EPBuffer(
            group=dist.group.WORLD,
            num_max_tokens_per_rank=64,
            hidden=H,
            num_topk=TOPK,
            use_fp8_dispatch=True,
            allow_hybrid_mode=True,
            explicitly_destroy=True,
        )
        stats_dummy = torch.zeros((E_LOCAL,), dtype=torch.int32, device=dev)

        # ---- Test 2: 8-GPU MUSA Graph capture + 20x replay at BS_total=32 (T=4/rank) ----
        T_g = 4
        torch.musa.manual_seed(4200 + rank)
        xg_bf = (torch.randn((T_g, H), dtype=torch.float32, device=dev) * 1.2).to(torch.bfloat16)
        xg_fp8, xg_sf, _ = _quant_act_gk32(xg_bf)
        idx_g = torch.randint(0, E_TOTAL, (T_g, TOPK), dtype=torch.int64, device=dev)
        w_g = torch.rand((T_g, TOPK), dtype=torch.float32, device=dev) * 0.4 + 0.1
        sym.x[:T_g].copy_(xg_fp8)
        sym.x_sf[:T_g].copy_(xg_sf)
        sym.topk_idx[:T_g].copy_(idx_g)
        sym.topk_weights[:T_g].copy_(w_g)

        out_eager = torch.empty((T_g, H), dtype=torch.bfloat16, device=dev)
        out_graph = torch.empty((T_g, H), dtype=torch.bfloat16, device=dev)
        assert mp31_mega_moe_musa.mxfp4_mega_moe_decode(
            out_eager, l1_q, l1_sf, l2_q, l2_sf, sym, activation_clamp=CLAMP_VAL
        )
        torch.musa.synchronize(dev)
        dist.barrier()

        cap_stream = torch.cuda.Stream()
        cap_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap_stream):
            assert mp31_mega_moe_musa.mxfp4_mega_moe_decode(
                out_graph, l1_q, l1_sf, l2_q, l2_sf, sym, activation_clamp=CLAMP_VAL
            )
        cap_stream.synchronize()
        dist.barrier()

        g_t4 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_t4, stream=cap_stream):
            assert mp31_mega_moe_musa.mxfp4_mega_moe_decode(
                out_graph, l1_q, l1_sf, l2_q, l2_sf, sym, activation_clamp=CLAMP_VAL
            )
        torch.cuda.current_stream().wait_stream(cap_stream)
        dist.barrier()

        for _ in range(20):
            out_graph.zero_()
            g_t4.replay()
        torch.musa.synchronize(dev)
        dist.barrier()
        graph_bitwise_ok = bool(torch.equal(out_graph, out_eager))
        del g_t4

        # ---- Test 3: Head-to-head 8-GPU Decode Latency Microbenchmark ----
        bench_specs = [
            ("bs1_asym", [1 if r == 0 else 0 for r in range(WORLD)], False),
            ("bs8", [1] * WORLD, True),
            ("bs16", [2] * WORLD, True),
            ("bs32", [4] * WORLD, True),
            ("bs64", [8] * WORLD, True),
            ("bs128", [16] * WORLD, True),
            ("bs256", [32] * WORLD, True),
        ]

        swiglu_kwargs = {
            "fmt": "e4m3",
            "num_per_channels": 32,
            "round_sf": True,
            "use_packed_ue8m0": True,
            "use_tma_aligned_col_major_sf": True,
        }

        def _time_op(fn, warmup: int = 5, iters: int = 20) -> float:
            for _ in range(warmup):
                fn()
            torch.musa.synchronize(dev)
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.musa.synchronize(dev)
            dist.barrier()
            return (time.perf_counter() - t0) * 1e6 / iters

        bench_results: list[dict] = []
        for idx_s, (label, counts, allow_r11_graph) in enumerate(bench_specs):
            T = counts[rank]
            torch.musa.manual_seed(7700 + idx_s * 50 + rank)
            x_bf = (torch.randn((T, H), dtype=torch.float32, device=dev) * 1.1).to(torch.bfloat16)
            x_fp8, x_sf, _ = _quant_act_gk32(x_bf)
            idx_b = torch.randint(0, E_TOTAL, (T, TOPK), dtype=torch.int64, device=dev)
            w_b = torch.rand((T, TOPK), dtype=torch.float32, device=dev) * 0.4 + 0.1

            sym.x[:T].copy_(x_fp8)
            sym.x_sf[:T].copy_(x_sf)
            sym.topk_idx[:T].copy_(idx_b)
            sym.topk_weights[:T].copy_(w_b)
            out_m = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
            ep_buf._cached_step_tmax = None
            ep_buf._seen_layer_ptrs.clear()

            def _mega_fn():
                assert mp31_mega_moe_musa.mxfp4_mega_moe_decode(
                    out_m, l1_q, l1_sf, l2_q, l2_sf, sym, activation_clamp=CLAMP_VAL
                )

            def _r11_fn():
                moe_in, _di, dw, handle = ep_buf.dispatch(
                    x=(x_fp8, x_sf),
                    num_sms=0,
                    topk_idx=idx_b,
                    topk_weights=w_b,
                    cumulative_local_expert_recv_stats=stats_dummy,
                    num_experts=E_TOTAL,
                    num_max_tokens_per_rank=64,
                    expert_alignment=128,
                    do_cpu_sync=False,
                    do_expand=True,
                    use_tma_aligned_col_major_sf=True,
                    defer_epilogue=True,
                ).current_stream_wait()
                n_exp = int(moe_in[0].shape[0])
                gu_out = torch.empty((n_exp, I * 2), dtype=torch.bfloat16, device=dev)
                dg.m_grouped_fp8_fp4_gemm_nt_contiguous(
                    moe_in, (l1_q, l1_sf), gu_out, handle.psum_num_recv_tokens_per_expert,
                    recipe_a=(1, 32), recipe_b=(1, 32), use_psum_layout=True,
                )
                dn_in = tk_shim.swiglu_forward_and_per_token_cast(
                    gu_out, **swiglu_kwargs,
                    psum_num_tokens_per_expert=handle.psum_num_recv_tokens_per_expert,
                    topk_weights=dw,
                    clamp_value=CLAMP_VAL,
                )
                dn_out = torch.empty((n_exp, H), dtype=torch.bfloat16, device=dev)
                dg.m_grouped_fp8_fp4_gemm_nt_contiguous(
                    dn_in, (l2_q, l2_sf), dn_out, handle.psum_num_recv_tokens_per_expert,
                    recipe_a=(1, 32), recipe_b=(1, 32), use_psum_layout=True,
                )
                cmb, _ = ep_buf.combine(dn_out, handle, bias=None, defer_epilogue=True).current_stream_wait()
                return cmb

            mega_eager_us = _time_op(_mega_fn, warmup=4, iters=20)
            r11_eager_us = _time_op(_r11_fn, warmup=4, iters=20)

            cap_s = torch.cuda.Stream()
            cap_s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(cap_s):
                _mega_fn()
            cap_s.synchronize()
            dist.barrier()
            gm = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gm, stream=cap_s):
                _mega_fn()
            torch.cuda.current_stream().wait_stream(cap_s)
            dist.barrier()
            mega_graph_us = _time_op(gm.replay, warmup=5, iters=30)
            del gm

            r11_graph_us = None
            if allow_r11_graph:
                cap_r = torch.cuda.Stream()
                cap_r.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(cap_r):
                    _r11_fn()
                cap_r.synchronize()
                dist.barrier()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, stream=cap_r):
                    _r11_fn()
                torch.cuda.current_stream().wait_stream(cap_r)
                dist.barrier()
                r11_graph_us = _time_op(gr.replay, warmup=5, iters=30)
                del gr

            bench_results.append({
                "label": label,
                "bs_total": sum(counts),
                "mega_eager_us": mega_eager_us,
                "mega_graph_us": mega_graph_us,
                "r11_eager_us": r11_eager_us,
                "r11_graph_us": r11_graph_us,
            })

        all_gok = [None] * WORLD
        dist.all_gather_object(all_gok, graph_bitwise_ok, group=dist.group.WORLD)
        if rank == 0:
            with open(out_json, "w") as f:
                json.dump({
                    "graph_bitwise_ok_all_ranks": all(bool(x) for x in all_gok),
                    "bench": bench_results,
                }, f, indent=2)
    finally:
        try:
            torch.musa.synchronize()
            dist.barrier()
        except Exception:
            pass
        if ep_buf is not None:
            ep_buf.destroy()
        if sym is not None:
            sym.destroy()
        dist.destroy_process_group()


def _launch_world8(worker_fn, out_json: str) -> None:
    import multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker_fn, args=(r, out_json, port)) for r in range(WORLD)]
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


def test_mp31_mega_moe_world8_accuracy(tmp_path):
    if torch.musa.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} MUSA GPUs")
    out_json = str(tmp_path / "world8_acc.json")
    _launch_world8(_accuracy_worker, out_json)
    with open(out_json) as f:
        summary = json.load(f)

    print("\n[World=8 Accuracy] MegaMoE MXFP4 (E=384, H=5120, I=2304, clamp=10.0):")
    for label, stats in summary.items():
        print(f"  {label:10s}: min_cos={stats['min_cos']:.6f}, mean_cos={stats['mean_cos']:.6f}, ranks={[round(x, 6) for x in stats['per_rank']]}")
        assert stats["min_cos"] >= 0.999, f"{label} accuracy failed: min_cos={stats['min_cos']:.6f}"


def test_mp31_mega_moe_world8_graph_and_bench(tmp_path):
    if torch.musa.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} MUSA GPUs")
    out_json = str(tmp_path / "world8_bench.json")
    _launch_world8(_bench_worker, out_json)
    with open(out_json) as f:
        data = json.load(f)

    assert data["graph_bitwise_ok_all_ranks"] is True, "8-GPU MUSA Graph replay bitwise mismatch"

    print("\n[World=8 Decode Benchmark] MegaMoE MXFP4 vs Round11 (deep_ep+SWAR112+SwiGLU+combine):")
    print(f"{'Case':10s} | {'BS':>3s} | {'Mega Eager(us)':>14s} | {'Mega Graph(us)':>14s} | {'R11 Eager(us)':>13s} | {'R11 Graph(us)':>13s} | {'40L Mega vs R11 (ms)':>22s}")
    print("-" * 104)
    speedups = {}
    for row in data["bench"]:
        rg = row["r11_graph_us"]
        mg = row["mega_graph_us"]
        rg_s = f"{rg:13.1f}" if rg is not None else "          N/A"
        if rg is not None:
            comp_str = f"{mg * 40 / 1000:6.2f} vs {rg * 40 / 1000:6.2f} ({rg / mg:4.2f}x)"
            speedups[row["label"]] = rg / mg
        else:
            re_ = row["r11_eager_us"]
            comp_str = f"{mg * 40 / 1000:6.2f} vs {re_ * 40 / 1000:6.2f} ({re_ / mg:4.2f}x*)"
            speedups[row["label"]] = re_ / mg
        print(
            f"{row['label']:10s} | {row['bs_total']:3d} | {row['mega_eager_us']:14.1f} | {mg:14.1f} | "
            f"{row['r11_eager_us']:13.1f} | {rg_s} | {comp_str:>22s}"
        )

    for k in ("bs8", "bs16", "bs32", "bs64", "bs128"):
        assert speedups[k] > 1.05, f"Expected MegaMoE speedup on {k}, got {speedups[k]:.3f}x"


def _worker_416_graph_and_asym(rank: int, out_json: str, port: int) -> None:
    import torch.distributed as dist
    from deepinfer.musa_ops import torch_cuda_bridge
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    e_total_416 = 416
    e_local_416 = e_total_416 // WORLD
    torch.set_num_threads(1)
    torch_cuda_bridge.install()
    torch.musa.set_device(rank)
    dist.init_process_group("mccl", rank=rank, world_size=WORLD, init_method=f"tcp://127.0.0.1:{port}")
    sym = None
    try:
        dev = torch.device("musa", rank)
        lut_gpu = torch.tensor(_FP4_LUT, dtype=torch.float32, device=dev)
        l1_q, l1_sf = _make_local_mxfp4_weights_gpu(rank, e_local_416, I * 2, H, seed_base=71000, device=dev)
        l2_q, l2_sf = _make_local_mxfp4_weights_gpu(rank, e_local_416, H, I, seed_base=81000, device=dev)
        sym = dg.SymmBuffer(
            dist.group.WORLD, e_total_416, 256, TOPK, H, I,
            num_shared_experts=0, mma_type="fp8xfp4", activation="swiglu",
        )
        assert type(sym).__name__ == "MusaMegaMoESymmBuffer", f"Expected MusaMegaMoESymmBuffer, got {type(sym)}"

        # 1. Graph capture on a non-default stream across bs=[4, 2, 1] after eager warmup (matches CudaGraphRunner)
        graph_stream = torch.musa.Stream(device=dev)
        graphs = {}
        outs_ref_g = {}
        torch.musa.manual_seed(75000 + rank)
        x_full_bf16 = (torch.randn((4, H), dtype=torch.float32, device=dev) * 1.5).to(torch.bfloat16)
        x_full_fp8, x_full_sf, x_full_deq = _quant_act_gk32(x_full_bf16)
        idx_full = torch.randint(0, e_total_416, (4, TOPK), dtype=torch.int64, device=dev)
        idx_full[-1, -1] = -1
        w_full = torch.rand((4, TOPK), dtype=torch.float32, device=dev) * 0.5 + 0.1

        for bs in (4, 2, 1):
            sym.x[:bs].copy_(x_full_fp8[:bs])
            sym.x_sf[:bs].copy_(x_full_sf[:bs])
            sym.topk_idx[:bs].copy_(idx_full[:bs])
            sym.topk_weights[:bs].copy_(w_full[:bs])
            out_bs = torch.empty((bs, H), dtype=torch.bfloat16, device=dev)

            graph_stream.wait_stream(torch.musa.current_stream(dev))
            with torch.musa.stream(graph_stream):
                dg.fp8_fp4_mega_moe(
                    out_bs, (l1_q, l1_sf), (l2_q, l2_sf), sym,
                    activation="swiglu", activation_clamp=CLAMP_VAL,
                )
            g = torch.musa.MUSAGraph()
            with torch.musa.graph(g, stream=graph_stream):
                dg.fp8_fp4_mega_moe(
                    out_bs, (l1_q, l1_sf), (l2_q, l2_sf), sym,
                    activation="swiglu", activation_clamp=CLAMP_VAL,
                )
            torch.musa.current_stream(dev).wait_stream(graph_stream)
            ref_bs = _distributed_ref_moe_gpu(
                x_full_deq[:bs], idx_full[:bs], w_full[:bs], l1_q, l1_sf, l2_q, l2_sf, lut_gpu,
                [bs] * WORLD, rank, CLAMP_VAL, e_local=e_local_416,
            )
            graphs[bs] = (g, out_bs)
            outs_ref_g[bs] = ref_bs

        torch.musa.synchronize(dev)
        dist.barrier()

        graph_cos = {}
        graph_bitwise_ok = True
        for bs in (1, 2, 4):
            g, out_bs = graphs[bs]
            sym.x[:bs].copy_(x_full_fp8[:bs])
            sym.x_sf[:bs].copy_(x_full_sf[:bs])
            sym.topk_idx[:bs].copy_(idx_full[:bs])
            sym.topk_weights[:bs].copy_(w_full[:bs])
            g.replay()
            torch.musa.synchronize(dev)
            first = out_bs.clone()
            graph_cos[f"bs{bs}"] = float(F.cosine_similarity(first.float().reshape(-1), outs_ref_g[bs].reshape(-1), dim=0).item())
            for _ in range(4):
                g.replay()
            torch.musa.synchronize(dev)
            if not torch.equal(first, out_bs):
                graph_bitwise_ok = False

        # 2. Eager asymmetric prompt-style T=[20, 0, 0, 0, 0, 0, 0, 0] right after graph replays
        counts_asym = [20 if r == 0 else 0 for r in range(WORLD)]
        t_local = counts_asym[rank]
        if t_local > 0:
            x_a_bf16 = (torch.randn((t_local, H), dtype=torch.float32, device=dev) * 1.5).to(torch.bfloat16)
            x_a_fp8, x_a_sf, x_a_deq = _quant_act_gk32(x_a_bf16)
            idx_a = torch.randint(0, e_total_416, (t_local, TOPK), dtype=torch.int64, device=dev)
            idx_a[0, -1] = -1
            w_a = torch.rand((t_local, TOPK), dtype=torch.float32, device=dev) * 0.5 + 0.1
            sym.x[:t_local].copy_(x_a_fp8)
            sym.x_sf[:t_local].copy_(x_a_sf)
            sym.topk_idx[:t_local].copy_(idx_a)
            sym.topk_weights[:t_local].copy_(w_a)
            out_a = torch.empty((t_local, H), dtype=torch.bfloat16, device=dev)
        else:
            x_a_deq = torch.empty((0, H), dtype=torch.float32, device=dev)
            idx_a = torch.empty((0, TOPK), dtype=torch.int64, device=dev)
            w_a = torch.empty((0, TOPK), dtype=torch.float32, device=dev)
            out_a = torch.empty((0, H), dtype=torch.bfloat16, device=dev)

        dg.fp8_fp4_mega_moe(
            out_a, (l1_q, l1_sf), (l2_q, l2_sf), sym,
            activation="swiglu", activation_clamp=CLAMP_VAL,
        )
        torch.musa.synchronize(dev)
        ref_a = _distributed_ref_moe_gpu(
            x_a_deq, idx_a, w_a, l1_q, l1_sf, l2_q, l2_sf, lut_gpu,
            counts_asym, rank, CLAMP_VAL, e_local=e_local_416,
        )
        asym_cos = float(F.cosine_similarity(out_a.float().reshape(-1), ref_a.reshape(-1), dim=0).item()) if t_local > 0 else 1.0

        all_stats = [None] * WORLD
        dist.all_gather_object(all_stats, {"graph_cos": graph_cos, "bitwise": graph_bitwise_ok, "asym_cos": asym_cos}, group=dist.group.WORLD)
        torch.musa.synchronize(dev)
        dist.barrier()
        if rank == 0:
            summary = {
                "bitwise_all_ranks": all(bool(s["bitwise"]) for s in all_stats),
                "min_bs1_cos": min(s["graph_cos"]["bs1"] for s in all_stats),
                "min_bs2_cos": min(s["graph_cos"]["bs2"] for s in all_stats),
                "min_bs4_cos": min(s["graph_cos"]["bs4"] for s in all_stats),
                "rank0_asym20_cos": all_stats[0]["asym_cos"],
            }
            with open(out_json, "w") as f:
                json.dump(summary, f, indent=2)
    finally:
        try:
            torch.musa.synchronize()
            dist.barrier()
        except Exception:
            pass
        if sym is not None:
            sym.destroy()
        dist.destroy_process_group()


def test_mp31_mega_moe_world8_416_graph_and_asym(tmp_path):
    if torch.musa.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} MUSA GPUs")
    out_json = str(tmp_path / "world8_416.json")
    _launch_world8(_worker_416_graph_and_asym, out_json)
    with open(out_json) as f:
        s = json.load(f)
    print(f"\n[World=8 E=416 + Graph + Asym20]: {s}")
    assert s["bitwise_all_ranks"] is True
    assert s["min_bs1_cos"] >= 0.999
    assert s["min_bs2_cos"] >= 0.999
    assert s["min_bs4_cos"] >= 0.999
    assert s["rank0_asym20_cos"] >= 0.999
