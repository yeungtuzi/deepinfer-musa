# SPDX-License-Identifier: Apache-2.0
"""Round 7 unit tests for MTT S5000 (MP31) Decode kernels and 2-Stage TC Graph MoE."""
from __future__ import annotations

import os
import pytest
import torch
import torch.nn.functional as F


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if af.numel() == 0:
        return 1.0
    if float(af.norm()) == 0.0 and float(bf.norm()) == 0.0:
        return 1.0
    return float(F.cosine_similarity(af, bf, dim=0).item())


def _make_psum(E: int, counts_list: list[tuple[int, int]], dev: torch.device) -> torch.Tensor:
    counts = torch.zeros(E, dtype=torch.int32, device=dev)
    for idx, cnt in counts_list:
        counts[idx] = cnt
    return torch.cumsum(counts, 0, dtype=torch.int32)


def _grouped_ref(a_deq: torch.Tensor, bq: torch.Tensor, bsf: torch.Tensor, psum: torch.Tensor) -> torch.Tensor:
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    M = a_deq.shape[0]
    N = bq.shape[1]
    ref = torch.zeros(M, N, dtype=torch.bfloat16, device=a_deq.device)
    start = 0
    for e, end in enumerate(psum.tolist()):
        end_c = min(end, M)
        if end_c > start:
            w_e = dg._dequant((bq[e], bsf[e]), 1, 32, torch.bfloat16)
            dg.bf16_gemm_nt(a_deq[start:end_c], w_e, ref[start:end_c])
        start = max(start, end_c)
    return ref


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_m_grouped_mxfp4_lean_bf16_and_fp8():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg
    from deepinfer.musa_ops.shims import tile_kernels_shim as tk

    dev = torch.device("musa:0")
    torch.manual_seed(701)

    for (E, N, K) in [(48, 512, 512), (8, 513, 512)]:
        bq = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
        bsf_i32 = torch.randint(123, 129, (E, N, ((K // 32) + 3) // 4 * 4), dtype=torch.uint8, device=dev).view(torch.int32)
        bsf_u8 = bsf_i32.view(torch.uint8)[..., : (K // 32)].contiguous()

        cases = [
            (64, []),
            (64, [(3 % E, 8)]),
            (64, [(1 % E, 8), (17 % E, 8), (35 % E, 8)] if E >= 48 else [(1, 8), (3, 8), (5, 8)]),
            (80, [(0, 19), (2 % E, 19), (5 % E, 19), (7 % E, 19)]),
            (3, [(0, 1), (1, 2)]),
            (1, [(0, 1)]),
        ]
        for bsf in (bsf_i32, bsf_u8):
            for M, pattern in cases:
                psum = _make_psum(E, pattern, dev)
                tot = int(psum[-1].item())
                a_bf = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.5
                d_bf = torch.zeros(M, N, dtype=torch.bfloat16, device=dev)
                assert mp31.m_grouped_mxfp4_gemv_musa(a_bf, bq, bsf, psum, d_bf, allow_large=True)
                ref_bf = _grouped_ref(a_bf, bq, bsf, psum)
                if tot > 0:
                    assert _cos(d_bf[:tot], ref_bf[:tot]) >= 0.9999

                for tma_a in (False, True):
                    aq, asf = tk.per_token_cast(
                        a_bf, "e4m3", 32, use_tma_aligned_col_major_sf=tma_a, round_sf=True, use_packed_ue8m0=True
                    )
                    d_fp8 = torch.zeros(M, N, dtype=torch.bfloat16, device=dev)
                    assert mp31.m_grouped_fp8_mxfp4_gemv_musa(aq, asf, bq, bsf, psum, d_fp8, allow_large=True)
                    ref_fp8 = _grouped_ref(dg._dequant((aq, asf), 1, 32, torch.bfloat16), bq, bsf, psum)
                    if tot > 0:
                        assert _cos(d_fp8[:tot], ref_fp8[:tot]) >= 0.9999


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_m_grouped_mxfp4_tc_graph_dynamic_replay_and_shim_routing():
    from deepinfer.musa_ops.kernels import mxfp4_grouped_triton_musa as mg_triton
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg
    from deepinfer.musa_ops.shims import tile_kernels_shim as tk

    dev = torch.device("musa:0")
    torch.manual_seed(702)

    # 1. Eager parity including K=96 (%32==0 but %64!=0) & N=513 unaligned boundary
    for (E, N, K) in [(8, 513, 96), (48, 512, 256)]:
        bq = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
        bsf_i32 = torch.randint(123, 129, (E, N, ((K // 32) + 3) // 4 * 4), dtype=torch.uint8, device=dev).view(torch.int32)
        bsf_u8 = bsf_i32.view(torch.uint8)[..., : (K // 32)].contiguous()
        for bsf in (bsf_i32, bsf_u8):
            a_bf = torch.randn(80, K, dtype=torch.bfloat16, device=dev) * 0.5
            psum = _make_psum(E, [(0, 19), (2 % E, 19), (5 % E, 19), (7 % E, 19)], dev)
            d_tc = torch.zeros(80, N, dtype=torch.bfloat16, device=dev)
            assert mg_triton.m_grouped_mxfp4_tc_graph_musa(a_bf, bq, bsf, psum, d_tc)
            ref = _grouped_ref(a_bf, bq, bsf, psum)
            assert _cos(d_tc[:76], ref[:76]) >= 0.9999

    # 2. Dynamic MUSA Graph capture once & replay with mutating psum & activations
    E, N, K = 48, 512, 256
    bq = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
    bsf_i32 = torch.randint(123, 129, (E, N, ((K // 32) + 3) // 4 * 4), dtype=torch.uint8, device=dev).view(torch.int32)

    for M_cap, replay_cases in [
        (64, [(0, []), (8, [(3, 8)]), (24, [(1, 8), (11, 8), (29, 8)]), (32, [(5, 32)])]),
        (256, [(0, []), (76, [(0, 19), (7, 19), (19, 19), (33, 19)]), (192, [(i * 7, 32) for i in range(6)]), (40, [(2, 40)])]),
    ]:
        a_buf = torch.empty(M_cap, K, dtype=torch.bfloat16, device=dev)
        d_buf = torch.zeros(M_cap, N, dtype=torch.bfloat16, device=dev)
        psum_buf = _make_psum(E, [(0, 8)], dev)

        s = torch.musa.Stream(device=dev)
        with torch.musa.stream(s):
            assert mg_triton.m_grouped_mxfp4_tc_graph_musa(a_buf, bq, bsf_i32, psum_buf, d_buf)
        s.synchronize()
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g, stream=s):
            assert mg_triton.m_grouped_mxfp4_tc_graph_musa(a_buf, bq, bsf_i32, psum_buf, d_buf)
        s.synchronize()

        for expected_tot, pat in replay_cases:
            a_buf.copy_(torch.randn(M_cap, K, dtype=torch.bfloat16, device=dev) * 0.5)
            psum_buf.copy_(_make_psum(E, pat, dev))
            d_buf.zero_()
            g.replay()
            torch.musa.synchronize()
            if expected_tot == 0:
                assert float(d_buf.abs().max().item()) == 0.0
            else:
                ref = _grouped_ref(a_buf, bq, bsf_i32, psum_buf)
                assert _cos(d_buf[:expected_tot], ref[:expected_tot]) >= 0.9999

    # 3. End-to-end deep_gemm_shim routing above & below DEEPINFER_MUSA_GROUPED_TC_MIN_M=65
    prev_tc = os.environ.get("DEEPINFER_MUSA_GROUPED_TC_GRAPH")
    prev_dir = os.environ.get("DEEPINFER_MUSA_DIRECT_FP8_GEMV")
    try:
        for tc_flag, dir_flag in [("1", "0"), ("1", "1"), ("0", "0")]:
            os.environ["DEEPINFER_MUSA_GROUPED_TC_GRAPH"] = tc_flag
            os.environ["DEEPINFER_MUSA_DIRECT_FP8_GEMV"] = dir_flag
            for M_test, pat, tot in [(64, [(1, 8), (11, 8), (29, 8)], 24), (128, [(0, 19), (7, 19), (19, 19), (33, 19)], 76)]:
                a_bf = torch.randn(M_test, K, dtype=torch.bfloat16, device=dev) * 0.5
                aq, asf = tk.per_token_cast(
                    a_bf, "e4m3", 32, use_tma_aligned_col_major_sf=True, round_sf=True, use_packed_ue8m0=True
                )
                psum = _make_psum(E, pat, dev)
                d_bf = torch.zeros(M_test, N, dtype=torch.bfloat16, device=dev)
                d_fp8 = torch.zeros(M_test, N, dtype=torch.bfloat16, device=dev)
                dg.m_grouped_fp8_fp4_gemm_nt_contiguous(a_bf, (bq, bsf_i32), d_bf, psum, use_psum_layout=True)
                dg.m_grouped_fp8_fp4_gemm_nt_contiguous((aq, asf), (bq, bsf_i32), d_fp8, psum, use_psum_layout=True)
                assert _cos(d_bf[:tot], _grouped_ref(a_bf, bq, bsf_i32, psum)[:tot]) >= 0.9999
                a_deq = dg._dequant((aq, asf), 1, 32, torch.bfloat16)
                assert _cos(d_fp8[:tot], _grouped_ref(a_deq, bq, bsf_i32, psum)[:tot]) >= 0.9999
    finally:
        if prev_tc is None:
            os.environ.pop("DEEPINFER_MUSA_GROUPED_TC_GRAPH", None)
        else:
            os.environ["DEEPINFER_MUSA_GROUPED_TC_GRAPH"] = prev_tc
        if prev_dir is None:
            os.environ.pop("DEEPINFER_MUSA_DIRECT_FP8_GEMV", None)
        else:
            os.environ["DEEPINFER_MUSA_DIRECT_FP8_GEMV"] = prev_dir


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_fp8_block_gemv_hybrid_ksplit_and_1warp():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg
    from deepinfer.musa_ops.shims import tile_kernels_shim as tk

    dev = torch.device("musa:0")
    torch.manual_seed(703)

    for (N, K) in [(512, 5120), (513, 4096), (1024, 1536), (513, 1024)]:
        for gn in (1, 32):
            for gk in (32, 128):
                bf_w = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.5
                bq = bf_w.to(torch.float8_e4m3fn)
                n_sf_rows = (N + gn - 1) // gn
                n_sf_cols = ((K // gk) + 3) // 4 * 4
                bsf = torch.randint(123, 129, (n_sf_rows, n_sf_cols), dtype=torch.uint8, device=dev).view(torch.int32)
                b_deq = dg._dequant((bq, bsf), gn, gk, torch.bfloat16)

                for M in (1, 2, 3, 4, 8):
                    a_bf = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.5
                    d_bf = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
                    assert mp31.fp8_block_gemv_musa(a_bf, bq, bsf, d_bf, gn, gk)
                    ref_bf = torch.matmul(a_bf, b_deq.t())
                    assert _cos(d_bf, ref_bf) >= 0.9998

                    for tma_a in (False, True):
                        aq, asf = tk.per_token_cast(
                            a_bf, "e4m3", gk, use_tma_aligned_col_major_sf=tma_a, round_sf=True, use_packed_ue8m0=True
                        )
                        d_fp8 = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
                        assert mp31.fp8_fp8_block_gemv_musa(aq, asf, bq, bsf, d_fp8, gn, gk, gk)
                        a_deq = dg._dequant((aq, asf), 1, gk, torch.bfloat16)
                        ref_fp8 = torch.matmul(a_deq, b_deq.t())
                        assert _cos(d_fp8, ref_fp8) >= 0.9998


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_ep_route_plan_small_and_combine_scatter_add_v2_graph():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31

    dev = torch.device("musa:0")
    torch.manual_seed(704)

    # 1. ep_route_plan small SMEM path
    topk, rank, n_local, E = 8, 2, 48, 384
    row_bytes, off_idx = 5344, 5280
    for n_tok in (1, 8, 32):
        n_slots = n_tok * topk
        idx_fill = torch.randint(-2, E + 2, (n_tok, topk), dtype=torch.int32, device=dev)
        recv_slab = torch.zeros((n_tok, row_bytes), dtype=torch.uint8, device=dev)
        recv_slab[:, off_idx : off_idx + topk * 4].copy_(idx_fill.view(torch.uint8))

        counts = torch.empty((n_local,), dtype=torch.int32, device=dev)
        tot_buf = torch.empty((1,), dtype=torch.int32, device=dev)
        ms_buf = torch.empty((n_slots,), dtype=torch.int64, device=dev)
        mt_buf = torch.empty((n_slots,), dtype=torch.int64, device=dev)
        blk_tmp = torch.empty((64 * n_local,), dtype=torch.int32, device=dev)

        flat = idx_fill.reshape(-1).to(torch.int64)
        lo = rank * n_local
        mine_mask = (flat >= lo) & (flat < lo + n_local)
        ref_slots = torch.nonzero(mine_mask, as_tuple=False).reshape(-1)
        perm = torch.argsort(flat[ref_slots] - lo, stable=True)
        ref_slots = ref_slots[perm]
        ref_tok = torch.div(ref_slots, topk, rounding_mode="floor")
        ref_counts = torch.bincount(flat[ref_slots] - lo, minlength=n_local).to(torch.int32)
        tot_ref = int(ref_slots.numel())

        for fill_tail in (True, False):
            ms_buf.fill_(999)
            mt_buf.fill_(999)
            assert mp31.ep_route_plan_musa(
                recv_slab, off_idx, row_bytes, n_tok, topk, rank, n_local, E,
                counts, tot_buf, blk_tmp, ms_buf, mt_buf, fill_tail=fill_tail,
            )
            assert int(tot_buf.item()) == tot_ref
            assert torch.equal(counts.cpu(), ref_counts.cpu())
            assert torch.equal(ms_buf[:tot_ref].cpu(), ref_slots.cpu())
            assert torch.equal(mt_buf[:tot_ref].cpu(), ref_tok.cpu())
            if fill_tail and tot_ref < n_slots:
                assert torch.all(ms_buf[tot_ref:].cpu() == -1)
                assert torch.all(mt_buf[tot_ref:].cpu() == -1)

    # 2. ep_combine_scatter_add_f32 v2 eager parity (H in {5120, 5123}, M in {0, 8, 64, 512})
    for H in (5120, 5123):
        for N_tok in (1, 4, 64):
            for M_rows in (0, 8, 64, 512):
                x = torch.randn(M_rows, H, dtype=torch.bfloat16, device=dev)
                mt = torch.randint(-1, N_tok, (M_rows,), dtype=torch.int64, device=dev)
                out = torch.full((N_tok, H), 77.0, dtype=torch.float32, device=dev)
                assert mp31.ep_combine_scatter_add_f32_musa(x, mt, out)
                ref = torch.zeros(N_tok, H, dtype=torch.float32, device=dev)
                valid = mt >= 0
                if valid.any():
                    ref.index_add_(0, mt[valid], x[valid].float())
                assert float((out - ref).abs().max().item()) < 1e-3

    # 3. ep_combine_scatter_add_f32 v2 MUSA Graph capture & replay with mutated inputs
    N_tok, M_rows, H = 4, 64, 5120
    x_buf = torch.randn(M_rows, H, dtype=torch.bfloat16, device=dev)
    mt_buf = torch.randint(-1, N_tok, (M_rows,), dtype=torch.int64, device=dev)
    out_buf = torch.empty(N_tok, H, dtype=torch.float32, device=dev)

    s = torch.musa.Stream(device=dev)
    with torch.musa.stream(s):
        assert mp31.ep_combine_scatter_add_f32_musa(x_buf, mt_buf, out_buf)
    s.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g, stream=s):
        assert mp31.ep_combine_scatter_add_f32_musa(x_buf, mt_buf, out_buf)
    s.synchronize()

    for seed in (1, 2):
        torch.manual_seed(seed)
        x_buf.copy_(torch.randn(M_rows, H, dtype=torch.bfloat16, device=dev))
        mt_buf.copy_(torch.randint(-1, N_tok, (M_rows,), dtype=torch.int64, device=dev))
        out_buf.fill_(-123.0)
        g.replay()
        torch.musa.synchronize()
        ref = torch.zeros(N_tok, H, dtype=torch.float32, device=dev)
        valid = mt_buf >= 0
        if valid.any():
            ref.index_add_(0, mt_buf[valid], x_buf[valid].float())
        assert float((out_buf - ref).abs().max().item()) < 1e-3
