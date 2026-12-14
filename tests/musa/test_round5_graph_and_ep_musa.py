# SPDX-License-Identifier: Apache-2.0
"""Round 5 unit, 2-GPU MCCL+Gloo Engram batch exchange, and MUSA Graph capture tests."""
from __future__ import annotations

import os
import socket
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.model_executor.layers.tilelang_ops import ops  # noqa: E402
from deepinfer.musa_ops import torch_cuda_bridge  # noqa: E402
from deepinfer.musa_ops.kernels import mp31_gemm_musa  # noqa: E402
from deepinfer.musa_ops.kernels.mqa_logits_musa import fp8_fp4_paged_mqa_logits  # noqa: E402
from deepinfer.musa_ops.shims import deep_ep_shim as dep  # noqa: E402
from deepinfer.musa_ops.shims import deep_gemm_shim as dg  # noqa: E402
from deepinfer.musa_ops.shims import engram_buffer as eb  # noqa: E402
from deepinfer.musa_ops.shims import tile_kernels_shim as tk_shim  # noqa: E402


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().float().reshape(-1)
    bf = b.detach().cpu().float().reshape(-1)
    return torch.nn.functional.cosine_similarity(af, bf, dim=0).item()


@pytest.fixture(scope="module")
def dev():
    if not torch.musa.is_available():
        pytest.skip("torch.musa not available")
    return torch.device("musa", 0)


# ---------------------------------------------------------------------------
# 1. ep_route_plan large SMEM rewrite: parity + < 0.5 ms @ n_slots=65536
# ---------------------------------------------------------------------------

def test_ep_route_plan_large_smem_parity_and_speed(dev):
    n_tok, topk, rank, n_local, E = 8192, 8, 3, 48, 384
    n_slots = n_tok * topk
    row_bytes, off_idx = 5344, 5280
    g = torch.Generator("cpu").manual_seed(550)
    idx_fill = torch.randint(-2, E + 2, (n_tok, topk), generator=g, dtype=torch.int32).to(dev)
    recv_slab = torch.zeros((n_tok, row_bytes), dtype=torch.uint8, device=dev)
    recv_slab[:, off_idx : off_idx + topk * 4].copy_(idx_fill.view(torch.uint8))

    counts = torch.empty((n_local,), dtype=torch.int32, device=dev)
    tot_buf = torch.empty((1,), dtype=torch.int32, device=dev)
    ms_buf = torch.empty((n_slots,), dtype=torch.int64, device=dev)
    mt_buf = torch.empty((n_slots,), dtype=torch.int64, device=dev)
    blk_tmp = torch.empty((256 * n_local,), dtype=torch.int32, device=dev)

    assert mp31_gemm_musa.ep_route_plan_musa(
        recv_slab, off_idx, row_bytes, n_tok, topk, rank, n_local, E,
        counts, tot_buf, blk_tmp, ms_buf, mt_buf, fill_tail=True,
    )
    tot = int(tot_buf.item())

    flat = idx_fill.reshape(-1).to(torch.int64)
    lo = rank * n_local
    mine_mask = (flat >= lo) & (flat < lo + n_local)
    ref_slots = torch.nonzero(mine_mask, as_tuple=False).reshape(-1)
    perm = torch.argsort(flat[ref_slots] - lo, stable=True)
    ref_slots = ref_slots[perm]
    ref_tok = torch.div(ref_slots, topk, rounding_mode="floor")
    ref_counts = torch.bincount(flat[ref_slots] - lo, minlength=n_local).to(torch.int32)

    assert tot == int(ref_slots.numel())
    assert torch.equal(counts.cpu(), ref_counts.cpu())
    assert torch.equal(ms_buf[:tot].cpu(), ref_slots.cpu())
    assert torch.equal(mt_buf[:tot].cpu(), ref_tok.cpu())
    if tot < n_slots:
        assert torch.all(ms_buf[tot:].cpu() == -1)
        assert torch.all(mt_buf[tot:].cpu() == -1)

    # Backwards-compat test when caller passes smaller 64*n_local block_tmp
    blk_small = torch.empty((64 * n_local,), dtype=torch.int32, device=dev)
    assert mp31_gemm_musa.ep_route_plan_musa(
        recv_slab, off_idx, row_bytes, n_tok, topk, rank, n_local, E,
        counts, tot_buf, blk_small, ms_buf, mt_buf, fill_tail=False,
    )
    assert int(tot_buf.item()) == tot
    assert torch.equal(ms_buf[:tot].cpu(), ref_slots.cpu())

    # Speed benchmark (< 0.5 ms/call vs Round 4's 3.92 ms)
    for _ in range(3):
        mp31_gemm_musa.ep_route_plan_musa(
            recv_slab, off_idx, row_bytes, n_tok, topk, rank, n_local, E,
            counts, tot_buf, blk_tmp, ms_buf, mt_buf, fill_tail=False,
        )
    torch.musa.synchronize(dev)
    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        mp31_gemm_musa.ep_route_plan_musa(
            recv_slab, off_idx, row_bytes, n_tok, topk, rank, n_local, E,
            counts, tot_buf, blk_tmp, ms_buf, mt_buf, fill_tail=False,
        )
    torch.musa.synchronize(dev)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"\n[ep_route_plan] n_slots={n_slots}: {avg_ms:.3f} ms/call")
    assert avg_ms < 0.5, f"ep_route_plan too slow: {avg_ms:.3f} ms >= 0.5 ms"


# ---------------------------------------------------------------------------
# 2. fp8_einsum zero-.item() tiny & normal magnitude parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("expr", ["bhr,hdr->bhd", "bhd,hdr->bhr"])
@pytest.mark.parametrize("scale", [1e-6, 1.0])
def test_fp8_einsum_zero_sync_tiny_and_normal(dev, expr, scale):
    B, H, D, R = 4, 16, 64, 128
    g = torch.Generator("cpu").manual_seed(560 + int(scale > 0.01) + len(expr))
    a_cols = R if expr == "bhr,hdr->bhd" else D
    out_cols = D if expr == "bhr,hdr->bhd" else R

    a_bf = (torch.randn((B, H, a_cols), generator=g) * scale).to(dev, torch.bfloat16)
    b_bf = (torch.randn((H, D, R), generator=g) * np.sqrt(scale)).to(dev, torch.bfloat16)
    aq, asf = tk_shim.per_token_cast(a_bf.reshape(-1, a_cols), "e4m3", 32, round_sf=True, use_packed_ue8m0=True)
    bq, bsf = tk_shim.per_token_cast(b_bf.reshape(-1, R), "e4m3", 32, round_sf=True, use_packed_ue8m0=True)

    a_pair = (aq.view(B, H, a_cols), asf.view(B, H, -1))
    b_pair = (bq.view(H, D, R), bsf.view(H, D, -1))
    out_q = torch.empty((B, H, out_cols), dtype=torch.float8_e4m3fn, device=dev)
    out_sf = torch.empty((B, H, (out_cols // 32 + 3) // 4), dtype=torch.int32, device=dev)

    dg.fp8_einsum(expr, a_pair, b_pair, (out_q, out_sf), recipe=(1, 1, 32))

    # Float32 reference from quantized inputs
    af = dg._dequant(a_pair, 1, 32, torch.float32)
    bf = dg._dequant(b_pair, 1, 32, torch.float32)
    ref = torch.einsum(expr, af, bf)

    got_sf_u8 = out_sf.view(torch.uint8)[..., : out_cols // 32]
    got_scale = torch.where(got_sf_u8 == 0, torch.zeros_like(got_sf_u8, dtype=torch.float32), (got_sf_u8.to(torch.int32) << 23).view(torch.float32))
    got = (out_q.float().view(B, H, out_cols // 32, 32) * got_scale.unsqueeze(-1)).reshape(B, H, out_cols)
    assert torch.isfinite(got).all()
    assert _cos(got, ref) >= 0.999


# ---------------------------------------------------------------------------
# 3. HostEngramBuffer batched multi-layer exchange + static prefetch (2 GPUs)
# ---------------------------------------------------------------------------

def _engram_batch_worker(rank: int, out_path: str, port: int) -> None:
    import torch.distributed as dist

    torch.musa.set_device(rank)
    dist.init_process_group("mccl", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}")
    try:
        dev = torch.device("musa", rank)
        L, PER, H, ENP = 2, 256, 64, 2
        PADDED = PER * ENP
        g = torch.Generator("cpu").manual_seed(570)
        w = torch.randn((L, PADDED, H), generator=g).to(torch.float8_e4m3fn)
        sf = torch.randint(120, 134, (L, PADDED, 2), generator=g, dtype=torch.uint8)
        # Pad sf width to 4 for int32 pack
        sf4 = torch.cat([sf, torch.full((L, PADDED, 2), 127, dtype=torch.uint8)], dim=-1).view(torch.int32)

        lo, hi = rank * PER, (rank + 1) * PER
        buf = eb.HostEngramBuffer(group=dist.group.WORLD, device=dev)
        buf.padded_rows_per_layer = [PADDED] * L
        buf.write([w[lid, lo:hi].contiguous() for lid in range(L)], sfs=[sf4[lid, lo:hi].contiguous() for lid in range(L)])

        # 3-D hashes [L, T=4, k_mult=3] including local, remote, and -1 image tokens
        hashes1 = torch.tensor(
            [
                [[1, 257, -1], [260, 2, 511], [0, 300, 10], [500, 15, 256]],
                [[258, 3, 509], [-1, -1, -1], [12, 400, 255], [333, 44, 128]],
            ],
            dtype=torch.int32,
        )
        hashes2 = torch.tensor(
            [
                [[301, 5, 259], [7, 450, 99], [-1, 10, 261], [19, 310, 420]],
                [[11, 270, 500], [401, 20, -1], [3, 280, 9], [100, 350, 490]],
            ],
            dtype=torch.int32,
        )

        # Compare batched vs legacy per-table exchange
        os.environ["DEEPINFER_MUSA_ENGRAM_BATCH_EXCHANGE"] = "1"
        h_batched = [hk() for hk in buf.fetch(hashes1.to(dev))]
        os.environ["DEEPINFER_MUSA_ENGRAM_BATCH_EXCHANGE"] = "0"
        h_legacy = [hk() for hk in buf.fetch(hashes1.to(dev))]

        # Test prefetch_graph_static on hashes1 then hashes2
        os.environ["DEEPINFER_MUSA_ENGRAM_BATCH_EXCHANGE"] = "1"
        buf.prefetch_graph_static(hashes1, dev)
        st1 = [(a.clone(), b.clone()) for a, b in buf._graph_static[(4, 3)]]
        buf.prefetch_graph_static(hashes2, dev)
        st2 = [(a.clone(), b.clone()) for a, b in buf._graph_static[(4, 3)]]
        h2_eager = [hk() for hk in buf.fetch(hashes2.to(dev))]

        torch.musa.synchronize(dev)
        ok = True
        for lid in range(L):
            ok = ok and torch.equal(h_batched[lid][0].view(torch.uint8).cpu(), h_legacy[lid][0].view(torch.uint8).cpu())
            ok = ok and torch.equal(h_batched[lid][1].view(torch.uint8).cpu(), h_legacy[lid][1].view(torch.uint8).cpu())
            ok = ok and torch.equal(st1[lid][0].view(torch.uint8).cpu(), h_legacy[lid][0].view(torch.uint8).cpu())
            ok = ok and torch.equal(st1[lid][1].view(torch.uint8).cpu(), h_legacy[lid][1].view(torch.uint8).cpu())
            ok = ok and torch.equal(st2[lid][0].view(torch.uint8).cpu(), h2_eager[lid][0].view(torch.uint8).cpu())
            ok = ok and torch.equal(st2[lid][1].view(torch.uint8).cpu(), h2_eager[lid][1].view(torch.uint8).cpu())
        np.savez(out_path.replace(".npz", f".{rank}.npz"), ok=np.array([int(ok)]))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_host_engram_batched_exchange_and_static_prefetch(tmp_path):
    if torch.musa.device_count() < 2:
        pytest.skip("requires >= 2 MUSA devices")
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "engram_r5.npz")
    mp.spawn(_engram_batch_worker, args=(out, port), nprocs=2, join=True)
    for r in range(2):
        d = np.load(out.replace(".npz", f".{r}.npz"))
        assert int(d["ok"][0]) == 1, f"rank {r} batched/static Engram mismatch"


# ---------------------------------------------------------------------------
# 4. End-to-end 2-GPU MUSA Graph capture & replay with HostEngram + EP + MQA + YOCO
# ---------------------------------------------------------------------------

def _e2e_graph_worker(rank: int, out_path: str, port: int) -> None:
    import torch.distributed as dist

    torch_cuda_bridge.install()
    torch.musa.set_device(rank)
    dist.init_process_group("mccl", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}")
    try:
        dev = torch.device("musa", rank)
        T, TOPK, E, H = 4, 4, 8, 64  # n_slots = 32 <= 256
        n_local = E // 2

        # Host Engram setup (2 layers, FP8 weights + int32 packed sf)
        L_eng, PER_eng, k_mult = 2, 128, 2
        g_tbl = torch.Generator("cpu").manual_seed(580)
        w_eng = torch.randn((L_eng, PER_eng * 2, H), generator=g_tbl).to(torch.float8_e4m3fn)
        sf_eng = torch.randint(122, 132, (L_eng, PER_eng * 2, 1), generator=g_tbl, dtype=torch.int32)
        eng_buf = eb.HostEngramBuffer(group=dist.group.WORLD, device=dev)
        eng_buf.padded_rows_per_layer = [PER_eng * 2] * L_eng
        lo, hi = rank * PER_eng, (rank + 1) * PER_eng
        eng_buf.write([w_eng[i, lo:hi].contiguous() for i in range(L_eng)], sfs=[sf_eng[i, lo:hi].contiguous() for i in range(L_eng)])

        # EPBuffer + grouped GEMM weights (MXFP4 + uint8/int32 sf) + einsum weights + MQA cache + YOCO compress
        ep_buf = dep.EPBuffer(group=dist.group.WORLD, num_max_tokens_per_rank=T, hidden=H, num_topk=TOPK, num_experts=E)
        bq = torch.randint(0, 255, (n_local, H * 2, H // 2), dtype=torch.uint8, device=dev)
        bsf = torch.full((n_local, H * 2, H // 32), 127, dtype=torch.uint8, device=dev)
        ein_b_q = torch.randint(1, 50, (16, 64, 64), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        ein_b_sf = torch.full((16, 64, 1), 0x7F7F7F7F, dtype=torch.int32, device=dev)
        mqa_cache = torch.full((8, 16, 1, 64 + 2), 0x38, dtype=torch.uint8, device=dev)  # FP8 D=64
        mqa_bt = torch.tensor([[0, 1], [2, 3], [4, 5], [0, 0]], dtype=torch.int32, device=dev)
        mqa_q_u8 = torch.randint(1, 50, (T, 4, 64), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        mqa_q_sf = torch.full((T, 4, 2), 127, dtype=torch.uint8, device=dev)
        mqa_w = torch.ones((T, 4), dtype=torch.bfloat16, device=dev)
        comp_fn = ops.compress_and_update_state_decode_tl(64, 2)
        state_cache = torch.zeros((4, 8, 2, 64), dtype=torch.float32, device=dev)
        state_sidx = torch.tensor([0, 1, 2, 0], dtype=torch.int32, device=dev)

        # Static CPU + GPU input buffers (CPU pinned for non_blocking async H2D)
        cpu_x = torch.empty((T, H), dtype=torch.bfloat16, device="cpu")
        cpu_w = torch.empty((T, TOPK), dtype=torch.float32, device="cpu")
        cpu_idx = torch.empty((T, TOPK), dtype=torch.int64, device="cpu")
        cpu_lens = torch.empty((T,), dtype=torch.int32, device="cpu")
        from deepinfer.platform import get_platform
        for ct in (cpu_x, cpu_w, cpu_idx, cpu_lens):
            get_platform().pin_host_memory(ct)

        gpu_x = torch.empty_like(cpu_x, device=dev)
        gpu_w = torch.empty_like(cpu_w, device=dev)
        gpu_idx = torch.empty_like(cpu_idx, device=dev)
        gpu_lens = torch.empty_like(cpu_lens, device=dev)
        gpu_hashes = torch.zeros((L_eng, T, k_mult), dtype=torch.int32, device=dev)

        # Static output buffers
        out_comb = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        out_ein_q = torch.empty((T, 16, 64), dtype=torch.float8_e4m3fn, device=dev)
        out_ein_sf = torch.empty((T, 16, 1), dtype=torch.int32, device=dev)
        out_mqa = torch.empty((T, 32), dtype=torch.bfloat16, device=dev)
        out_comp = torch.empty((T, 64), dtype=torch.bfloat16, device=dev)
        stats = torch.zeros((n_local,), dtype=torch.int32, device=dev)
        sched_dummy = torch.empty(0, dtype=torch.int32, device=dev)

        def _forward_body(copy_from_cpu: bool, sc_buf: torch.Tensor):
            if copy_from_cpu:
                gpu_x.copy_(cpu_x, non_blocking=True)
                gpu_w.copy_(cpu_w, non_blocking=True)
                gpu_idx.copy_(cpu_idx, non_blocking=True)
                gpu_lens.copy_(cpu_lens, non_blocking=True)
            ehooks = eng_buf.fetch(gpu_hashes)
            e0 = ehooks[0]()[0].float().view(T, k_mult, H).mean(dim=1).to(torch.bfloat16)
            x_in = gpu_x + e0
            hidden, _oi, ow, handle = ep_buf.dispatch(
                x=x_in, topk_idx=gpu_idx, topk_weights=gpu_w,
                cumulative_local_expert_recv_stats=stats, num_experts=E,
                do_expand=True, do_cpu_sync=False,
            ).current_stream_wait()
            gemm1 = torch.empty((hidden.shape[0], H * 2), dtype=torch.bfloat16, device=dev)
            dg.m_grouped_fp8_fp4_gemm_nt_contiguous(
                hidden, (bq, bsf), gemm1, handle.psum_num_recv_tokens_per_expert,
                recipe_a=(1, 32), recipe_b=(1, 32), use_psum_layout=True,
            )
            act = tk_shim.swiglu_forward_and_per_token_cast(
                gemm1, "bf16", None,
                psum_num_tokens_per_expert=handle.psum_num_recv_tokens_per_expert,
                topk_weights=ow,
            )
            cmb, _ = ep_buf.combine(act, handle, bias=None).current_stream_wait()
            out_comb.copy_(cmb)

            # fp8_einsum without .item() sync
            eq, esf = tk_shim.per_token_cast(cmb.unsqueeze(1).expand(T, 16, 64).reshape(-1, 64), "e4m3", 32, round_sf=True, use_packed_ue8m0=True)
            dg.fp8_einsum("bhd,hdr->bhr", (eq.view(T, 16, 64), esf.view(T, 16, 1)), (ein_b_q, ein_b_sf), (out_ein_q, out_ein_sf), recipe=(1, 1, 32))

            # fp8_fp4_paged_mqa_logits (capturing skips lens.max().item())
            mqa_res = fp8_fp4_paged_mqa_logits(
                (mqa_q_u8, mqa_q_sf), mqa_cache, mqa_w, gpu_lens, mqa_bt, sched_dummy, 32, dim=64,
            )
            out_mqa.copy_(mqa_res)

            # YOCO static decode compress (zero torch.nonzero())
            comp_fn(x_in.float(), cmb.float(), sc_buf, state_sidx, gpu_lens, out_comp)

        def _fill_batch(seed_val: int):
            gb = torch.Generator("cpu").manual_seed(seed_val)
            cpu_x.copy_((torch.randn((T, H), generator=gb) * 0.4).to(torch.bfloat16))
            cpu_w.copy_(torch.rand((T, TOPK), generator=gb, dtype=torch.float32))
            cpu_idx.copy_(torch.tensor([[(t * TOPK + k + rank) % E for k in range(TOPK)] for t in range(T)], dtype=torch.int64))
            cpu_lens.copy_(torch.tensor([4, 6, 2, 0], dtype=torch.int32))
            h_cpu = torch.randint(0, PER_eng * 2, (L_eng, T, k_mult), generator=gb, dtype=torch.int32)
            h_cpu[0, 3] = -1
            return h_cpu

        # Step 1 inputs for warmup + capture
        h1_cpu = _fill_batch(600 + rank)
        gpu_hashes.copy_(h1_cpu.to(dev))

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        eng_buf._capturing_warmup = True
        try:
            with torch.cuda.stream(s):
                _forward_body(copy_from_cpu=True, sc_buf=state_cache.clone())
        finally:
            eng_buf._capturing_warmup = False
        s.synchronize()
        dist.barrier()

        state_capture = state_cache.clone()
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g, pool=None, stream=s, capture_error_mode="thread_local"):
            _forward_body(copy_from_cpu=True, sc_buf=state_capture)
        g.instantiate()
        torch.cuda.current_stream().wait_stream(s)
        dist.barrier()

        # Mutate CPU inputs to batch #2, prefetch static Engram, and replay graph!
        h2_cpu = _fill_batch(700 + rank)
        eng_buf.prefetch_graph_static(h2_cpu, dev)
        g.replay()
        torch.musa.synchronize(dev)

        got_comb = out_comb.clone()
        got_ein_q = out_ein_q.clone()
        got_mqa = out_mqa.clone()
        got_comp = out_comp.clone()
        got_eng0 = eng_buf._graph_static[(T, k_mult)][0][0].clone()

        # Eager reference on batch #2
        gpu_hashes.copy_(h2_cpu.to(dev))
        _forward_body(copy_from_cpu=True, sc_buf=state_cache.clone())
        torch.musa.synchronize(dev)

        cos_comb = _cos(got_comb, out_comb)
        eq_ein = bool(torch.equal(got_ein_q.view(torch.uint8).cpu(), out_ein_q.view(torch.uint8).cpu()))
        mqa_eq_mask = bool(torch.equal(torch.isfinite(got_mqa.cpu()), torch.isfinite(out_mqa.cpu())))
        gm_fin = torch.where(torch.isfinite(got_mqa.cpu()), got_mqa.detach().cpu().double(), 0.0)
        om_fin = torch.where(torch.isfinite(out_mqa.cpu()), out_mqa.detach().cpu().double(), 0.0)
        mqa_scale = max(float(gm_fin.abs().max()), float(om_fin.abs().max()), 1e-45)
        cos_mqa = torch.nn.functional.cosine_similarity((gm_fin / mqa_scale).reshape(-1), (om_fin / mqa_scale).reshape(-1), dim=0).item() if mqa_eq_mask else 0.0
        cos_comp = _cos(got_comp, out_comp)
        eq_eng0 = bool(torch.equal(got_eng0.view(torch.uint8).cpu(), [hk() for hk in eng_buf.fetch(h2_cpu.to(dev))][0][0].view(torch.uint8).cpu()))
        ok = (
            cos_comb >= 0.9995
            and eq_ein
            and cos_mqa >= 0.9995
            and cos_comp >= 0.9995
            and eq_eng0
            and got_eng0.shape == (T, k_mult * H)
        )
        if not ok:
            print(f"[r{rank}] cos_comb={cos_comb:.6f} eq_ein={eq_ein} cos_mqa={cos_mqa:.6f} cos_comp={cos_comp:.6f} eq_eng0={eq_eng0}", flush=True)
            print(f"[r{rank}] got_comb={got_comb[0,:4].tolist()} ref={out_comb[0,:4].tolist()}", flush=True)
            print(f"[r{rank}] got_mqa={got_mqa[0,:6].tolist()} ref={out_mqa[0,:6].tolist()}", flush=True)
            print(f"[r{rank}] got_comp={got_comp[1,:4].tolist()} ref={out_comp[1,:4].tolist()}", flush=True)
        np.savez(out_path.replace(".npz", f".{rank}.npz"), ok=np.array([int(ok)]))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_e2e_2gpu_musa_graph_capture_and_replay(tmp_path):
    if torch.musa.device_count() < 2:
        pytest.skip("requires >= 2 MUSA devices")
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "graph_r5.npz")
    mp.spawn(_e2e_graph_worker, args=(out, port), nprocs=2, join=True)
    for r in range(2):
        d = np.load(out.replace(".npz", f".{r}.npz"))
        assert int(d["ok"][0]) == 1, f"rank {r} E2E MUSA Graph capture/replay mismatch"
