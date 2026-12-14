# SPDX-License-Identifier: Apache-2.0
"""Round 6 unit tests and microbenchmarks for MTT S5000 (MP31) P7 optimizations."""
from __future__ import annotations

import glob
import os
import time
import torch
import torch.nn.functional as F
import pytest


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if af.numel() == 0:
        return 1.0
    return float(F.cosine_similarity(af, bf, dim=0).item())


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_fused_norm_rope_fp4_e4m3_and_ue8m0():
    from deepinfer.model_executor.layers.tilelang_ops.cache_common import (
        FP4_INDEX_KV_FORMAT,
        KVCacheTensors,
        V41_FP4_FORMAT,
        alloc_kv_cache,
        ref_cast_to_bf16,
        split_kv_cache,
    )
    from deepinfer.model_executor.layers.tilelang_ops.musa import kv_ops
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31

    assert mp31.is_available()
    dev = torch.device("musa:0")
    torch.manual_seed(42)

    for tag, fmt, D, grp, sf_fmt, rope_off in [
        ("main_kv_fp4_e4m3", V41_FP4_FORMAT, 512, 16, "e4m3", 448),
        ("idx_k_fp4_ue8m0", FP4_INDEX_KV_FORMAT, 128, 32, "ue8m0", 64),
    ]:
        N, bs, nb = 4, 128, 8
        x = torch.randn(N, 1, D, dtype=torch.bfloat16, device=dev) * 1.5
        w = (torch.randn(D, dtype=torch.bfloat16, device=dev) * 0.3 + 1.0)
        pos = torch.tensor([0, 3, 7, 15], dtype=torch.int32, device=dev)
        angles = torch.randn(32, 32, dtype=torch.float32, device=dev) * 0.2
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        slots = torch.tensor([1, 5, 130, 260], dtype=torch.int32, device=dev)

        fn = kv_ops.fused_norm_rope_hadamard_cast_store_kvcache_tl(
            1, D, do_norm=True, norm_eps=1e-20, do_rope=True, rotary_dim=64, rope_offset=rope_off,
            positions_dtype="int32", is_neox=False, conjugate=False, do_hadamard=True, hadamard_scale=1.0 / (D ** 0.5),
            cast_fmt="e2m1", num_per_channels=grp, round_sf=(sf_fmt == "ue8m0"), sf_format=sf_fmt,
            return_bf16=True, bf16_stage="cast_back", return_quant=False, cache_layout=fmt, block_size=bs, small_batch=True,
        )

        # Reference via pure-PyTorch fallback (disable .mu temporarily)
        kv_ref = alloc_kv_cache(fmt, nb, bs, device=dev)
        kv_ref.zero_()
        _, ref_split = split_kv_cache(kv_ref, fmt)
        out_ref = torch.empty_like(x)
        prev_disable = os.environ.get("DEEPINFER_MUSA_DISABLE_MP31_CU")
        os.environ["DEEPINFER_MUSA_DISABLE_MP31_CU"] = "1"
        try:
            fn(x, w, pos, cos, sin, out_ref, None, None, ref_split.quantized_data, ref_split.sf_data, slots)
        finally:
            if prev_disable is None:
                os.environ.pop("DEEPINFER_MUSA_DISABLE_MP31_CU", None)
            else:
                os.environ["DEEPINFER_MUSA_DISABLE_MP31_CU"] = prev_disable

        # Native .mu kernel path
        kv_cur = alloc_kv_cache(fmt, nb, bs, device=dev)
        kv_cur.zero_()
        _, cur_split = split_kv_cache(kv_cur, fmt)
        out_cur = torch.empty_like(x)
        fn(x, w, pos, cos, sin, out_cur, None, None, cur_split.quantized_data, cur_split.sf_data, slots)

        # Compare dequantized cached tokens
        def _prep_sf(sf_blk):
            if sf_fmt == "ue8m0":
                return (sf_blk.to(torch.int32) * (1 << 23)).view(torch.float32)
            return sf_blk

        for s_idx in slots.tolist():
            b, o = s_idx // bs, s_idx % bs
            c_rec = ref_cast_to_bf16(KVCacheTensors(cur_split.quantized_data[b, o], _prep_sf(cur_split.sf_data[b, o]), None), fmt)
            r_rec = ref_cast_to_bf16(KVCacheTensors(ref_split.quantized_data[b, o], _prep_sf(ref_split.sf_data[b, o]), None), fmt)
            c_val = _cos(c_rec, r_rec)
            assert c_val >= 0.9995, f"{tag} slot={s_idx} cos={c_val}"
        assert _cos(out_cur, out_ref) >= 0.9995, f"{tag} cast_back cos"

        # MUSA Graph capture + replay check
        kv_g = alloc_kv_cache(fmt, nb, bs, device=dev)
        kv_g.zero_()
        _, g_split = split_kv_cache(kv_g, fmt)
        out_g = torch.empty_like(x)
        s = torch.musa.Stream()
        with torch.musa.stream(s):
            fn(x, w, pos, cos, sin, out_g, None, None, g_split.quantized_data, g_split.sf_data, slots)
        s.synchronize()
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g, stream=s):
            fn(x, w, pos, cos, sin, out_g, None, None, g_split.quantized_data, g_split.sf_data, slots)
        s.synchronize()
        kv_g.zero_()
        g.replay()
        torch.musa.synchronize()
        assert torch.equal(kv_g, kv_cur), f"{tag} MUSA Graph output mismatch"


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_m_grouped_mxfp4_gemv_v2_fp8_and_bf16():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg
    from deepinfer.musa_ops.shims import tile_kernels_shim as tk

    dev = torch.device("musa:0")
    torch.manual_seed(7)
    E, N, K = 48, 256, 512
    bq = torch.randint(-128, 127, (E, N, K // 2), dtype=torch.int8, device=dev)
    # Random exponent scales in realistic exponent range [122..130]
    bsf = torch.randint(122, 130, (E, N, K // 32), dtype=torch.uint8, device=dev).view(torch.int32)

    for M, active, tma_a in [(48, 0, False), (48, 6, False), (192, 12, True)]:
        a_bf = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.5
        aq, asf = tk.per_token_cast(a_bf, "e4m3", 32, use_tma_aligned_col_major_sf=tma_a, round_sf=True, use_packed_ue8m0=True)
        counts = torch.zeros(E, dtype=torch.int32, device=dev)
        for i in range(active):
            counts[(i * 7) % E] += 1
        psum = torch.cumsum(counts, 0, dtype=torch.int32)

        d_fp8 = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
        d_bf = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
        d_ref = torch.empty(M, N, dtype=torch.bfloat16, device=dev)

        dg.m_grouped_fp8_fp4_gemm_nt_contiguous((aq, asf), (bq, bsf), d_fp8, psum, use_psum_layout=True)
        assert mp31.m_grouped_mxfp4_gemv_musa(dg._dequant((aq, asf), 1, 32, torch.bfloat16), bq, bsf, psum, d_bf)

        # Pure reference via M=300+ bypass (>256) or explicit dequant loop
        a_deq = dg._dequant((aq, asf), 1, 32, torch.bfloat16)
        start = 0
        for g_i, end_i in enumerate(psum.tolist()):
            if end_i > start:
                w_g = dg._dequant((bq[g_i], bsf[g_i]), 1, 32, torch.bfloat16)
                dg.bf16_gemm_nt(a_deq[start:end_i], w_g, d_ref[start:end_i])
            start = end_i

        if active > 0:
            assert _cos(d_fp8[:active], d_ref[:active]) >= 0.9999
            assert _cos(d_bf[:active], d_ref[:active]) >= 0.9999

    # Verify non-capturing M=288 cap is restored (returns False cleanly)
    big_a = torch.randn(288, K, dtype=torch.bfloat16, device=dev)
    big_d = torch.empty(288, N, dtype=torch.bfloat16, device=dev)
    big_p = torch.zeros(E, dtype=torch.int32, device=dev)
    assert mp31.m_grouped_mxfp4_gemv_musa(big_a, bq, bsf, big_p, big_d, allow_large=False) is False
    assert mp31.m_grouped_mxfp4_gemv_musa(big_a, bq, bsf, big_p, big_d, allow_large=True) is True


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_fp8_block_gemv_v2_multi_m_and_direct_fp8():
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg
    from deepinfer.musa_ops.shims import tile_kernels_shim as tk

    dev = torch.device("musa:0")
    torch.manual_seed(11)
    N, K = 512, 1024
    for gk in (32, 128):
        bf_w = torch.randn(N, K, dtype=torch.bfloat16, device=dev)
        bq = (bf_w * 0.25).to(torch.float8_e4m3fn)
        gn = 32
        b_sf_cols = ((K // gk) + 3) // 4
        b_sf = torch.randint(123, 129, (N // gn, b_sf_cols * 4), dtype=torch.uint8, device=dev).view(torch.int32)
        b_deq = dg._dequant((bq, b_sf), gn, gk, torch.bfloat16)

        for M in (1, 2, 3, 4, 8):
            for tma_a in (False, True):
                a_bf = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
                aq, asf = tk.per_token_cast(a_bf, "e4m3", gk, use_tma_aligned_col_major_sf=tma_a, round_sf=True, use_packed_ue8m0=True)
                d_cur = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
                dg.fp8_fp4_gemm_nt((aq, asf), (bq, b_sf), d_cur, recipe=(1, 1, gk))
                a_deq = dg._dequant((aq, asf), 1, gk, torch.bfloat16)
                d_ref = torch.matmul(a_deq, b_deq.t())
                assert _cos(d_cur, d_ref) >= 0.9998, f"gk={gk} M={M} tma={tma_a}"


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_mega_mhc_decode_and_graph():
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    torch.manual_seed(19)
    D, M = 5120, 4
    M3 = M * (2 + M)  # 24

    fn = torch.randn(M3, M * D, dtype=torch.float32, device=dev) * 0.02
    mix_scales = torch.tensor([0.5, 0.4, 0.3], dtype=torch.float32, device=dev)
    mix_bases = torch.randn(M3, dtype=torch.float32, device=dev) * 0.1
    ln_w = (torch.randn(D, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0)

    for T in (1, 4, 16, 128):
        for shifted in (True, False):
            for with_fp8 in (True, False):
                x = torch.randn(T, D, dtype=torch.bfloat16, device=dev) * 0.5
                res = torch.randn(T, M, D, dtype=torch.bfloat16, device=dev) * 0.5
                prev_pre = torch.rand(T, M, 1, dtype=torch.float32, device=dev) if shifted else None
                post_mix = torch.rand(T, M, 1, dtype=torch.float32, device=dev)
                comb_res = torch.rand(T, M, M, dtype=torch.float32, device=dev) * 0.25

                def alloc_outs():
                    nr = torch.empty(T, M, D, dtype=torch.bfloat16, device=dev)
                    npv = torch.empty(T, M, 1, dtype=torch.float32, device=dev) if shifted else None
                    npo = torch.empty(T, M, 1, dtype=torch.float32, device=dev)
                    ncr = torch.empty(T, M, M, dtype=torch.float32, device=dev)
                    yb = torch.empty(T, D, dtype=torch.bfloat16, device=dev)
                    if with_fp8:
                        y8 = torch.empty(T, D, dtype=torch.float8_e4m3fn, device=dev)
                        m_pad = (T + 3) // 4 * 4
                        ysf = torch.empty(D // 128, m_pad, dtype=torch.int32, device=dev).mT[:T]
                    else:
                        y8 = ysf = None
                    return nr, npv, npo, ncr, yb, y8, ysf

                o_cur = alloc_outs()
                o_ref = alloc_outs()
                kwargs = dict(
                    fn=fn, mix_scales=mix_scales, mix_bases=mix_bases,
                    hc_mult=M, hc_norm_eps=1e-20, hc_pre_eps=1e-6, hc_post_scale=2.0,
                    sinkhorn_eps=1e-6, num_sinkhorn_iters=20,
                    rmsnorm_weight=ln_w, rmsnorm_eps=1e-20, rmsnorm_scale=1.0,
                )
                dg.mega_mhc(
                    x, res, prev_pre, post_mix, comb_res, **kwargs,
                    new_residual=o_cur[0], new_prev_mix=o_cur[1], new_post_mix=o_cur[2], new_comb_res_mix=o_cur[3],
                    y_bf16=o_cur[4], y_fp8=o_cur[5], y_gemm_sf=o_cur[6],
                )
                prev_env = os.environ.get("DEEPINFER_MUSA_MEGA_MHC")
                os.environ["DEEPINFER_MUSA_MEGA_MHC"] = "0"
                try:
                    dg.mega_mhc(
                        x, res, prev_pre, post_mix, comb_res, **kwargs,
                        new_residual=o_ref[0], new_prev_mix=o_ref[1], new_post_mix=o_ref[2], new_comb_res_mix=o_ref[3],
                        y_bf16=o_ref[4], y_fp8=o_ref[5], y_gemm_sf=o_ref[6],
                    )
                finally:
                    if prev_env is None:
                        os.environ.pop("DEEPINFER_MUSA_MEGA_MHC", None)
                    else:
                        os.environ["DEEPINFER_MUSA_MEGA_MHC"] = prev_env

                assert _cos(o_cur[0], o_ref[0]) >= 0.9999
                if shifted:
                    assert _cos(o_cur[1], o_ref[1]) >= 0.9999
                assert _cos(o_cur[2], o_ref[2]) >= 0.9999
                assert _cos(o_cur[3], o_ref[3]) >= 0.9999
                assert _cos(o_cur[4], o_ref[4]) >= 0.9999
                if with_fp8:
                    dq_cur = dg._dequant((o_cur[5], o_cur[6]), 1, 32, torch.bfloat16)
                    dq_ref = dg._dequant((o_ref[5], o_ref[6]), 1, 32, torch.bfloat16)
                    assert _cos(dq_cur, dq_ref) >= 0.9998

    # Verify MUSA Graph capture + replay for T=4, shifted=False, with_fp8=True
    T = 4
    xg = torch.randn(T, D, dtype=torch.bfloat16, device=dev) * 0.5
    rg = torch.randn(T, M, D, dtype=torch.bfloat16, device=dev) * 0.5
    pmg = torch.rand(T, M, 1, dtype=torch.float32, device=dev)
    crg = torch.rand(T, M, M, dtype=torch.float32, device=dev) * 0.25
    nr_g = torch.empty(T, M, D, dtype=torch.bfloat16, device=dev)
    npo_g = torch.empty(T, M, 1, dtype=torch.float32, device=dev)
    ncr_g = torch.empty(T, M, M, dtype=torch.float32, device=dev)
    yb_g = torch.empty(T, D, dtype=torch.bfloat16, device=dev)
    y8_g = torch.empty(T, D, dtype=torch.float8_e4m3fn, device=dev)
    ysf_g = torch.empty(D // 128, 4, dtype=torch.int32, device=dev).mT[:T]
    kw = dict(
        fn=fn, mix_scales=mix_scales, mix_bases=mix_bases,
        hc_mult=M, hc_norm_eps=1e-20, hc_pre_eps=1e-6, hc_post_scale=2.0,
        sinkhorn_eps=1e-6, num_sinkhorn_iters=20,
        rmsnorm_weight=ln_w, rmsnorm_eps=1e-20, rmsnorm_scale=1.0,
        new_residual=nr_g, new_prev_mix=None, new_post_mix=npo_g, new_comb_res_mix=ncr_g,
        y_bf16=yb_g, y_fp8=y8_g, y_gemm_sf=ysf_g,
    )
    s = torch.musa.Stream()
    with torch.musa.stream(s):
        dg.mega_mhc(xg, rg, None, pmg, crg, **kw)
    s.synchronize()
    yb_ref = yb_g.clone()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g, stream=s):
        dg.mega_mhc(xg, rg, None, pmg, crg, **kw)
    s.synchronize()
    yb_g.zero_()
    g.replay()
    torch.musa.synchronize()
    assert torch.equal(yb_g, yb_ref)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_bf16_gemv_f32_multi_m_lm_head():
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    torch.manual_seed(23)
    N, K = 16384, 5120
    b = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.1
    for M in (1, 2, 3, 4):
        a = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.5
        d = torch.empty(M, N, dtype=torch.float32, device=dev)
        dg.bf16_gemm_nt(a, b, d)
        ref = torch.matmul(a.float(), b.float().t())
        assert _cos(d, ref) >= 0.99999


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_fused_sample_gpu_greedy_fast_path():
    from deepinfer.model_executor.layers.tilelang_ops.musa.fused_sample_ops import fused_sample_tl

    dev = torch.device("musa:0")
    torch.manual_seed(29)
    vocab = 4096
    fs = fused_sample_tl(vocab, True, False)

    # Case A: clamped SAMPLING_EPS=1e-5 clear gap + explicit T=0 row
    logits = torch.randn(4, vocab, dtype=torch.float32, device=dev)
    logits[0, 123] = 20.0
    logits[1, 456] = 18.0
    logits[2, 789] = 15.0
    # Case B in row 3: tight tie (should fall back cleanly if tested alone)
    logits[3, 10] = 12.0
    logits[3, 11] = 12.0 - 1e-7

    for t_vec, tp_val, tk_val, expect_fast in [
        (torch.tensor([1e-5, 1e-5, 0.0, 1e-5], dtype=torch.float32, device=dev), 1.0, -1, False),  # row 3 forces fallback
        (torch.tensor([1e-5, 1e-5, 0.0], dtype=torch.float32, device=dev), 1.0, -1, True),          # keep_all fast path
        (torch.tensor([1e-5, 1e-5, 0.0], dtype=torch.float32, device=dev), 0.9, -1, True),          # keep_only_top1 via top_p
        (torch.tensor([1e-5, 1e-5, 0.0], dtype=torch.float32, device=dev), 1.0, 1, True),           # keep_only_top1 via top_k=1
    ]:
        B = t_vec.shape[0]
        lg = logits[:B].contiguous()
        top_p = torch.full((B,), tp_val, dtype=torch.float32, device=dev)
        top_k = torch.full((B,), tk_val, dtype=torch.int32, device=dev)
        pos = torch.zeros(B, dtype=torch.int32, device=dev)
        seeds = torch.zeros(B, dtype=torch.int64, device=dev)
        last_lp = torch.empty(B, 1, dtype=torch.float32, device=dev)
        last_id = torch.empty(B, 1, dtype=torch.int32, device=dev)

        def _run_one(fast_on: bool):
            prev = os.environ.get("DEEPINFER_MUSA_FAST_SAMPLE")
            os.environ["DEEPINFER_MUSA_FAST_SAMPLE"] = "1" if fast_on else "0"
            lp = torch.empty_like(lg)
            cand = torch.empty(B, dtype=torch.int32, device=dev)
            lse = torch.empty(B, 2, dtype=torch.float32, device=dev)
            try:
                fs(lg, t_vec, top_p, top_k, pos, seeds, None, lp, cand, last_lp, None, last_id, None, None, None, 0, lse)
            finally:
                if prev is None:
                    os.environ.pop("DEEPINFER_MUSA_FAST_SAMPLE", None)
                else:
                    os.environ["DEEPINFER_MUSA_FAST_SAMPLE"] = prev
            return cand, lp, lse

        c_fast, lp_fast, lse_fast = _run_one(True)
        c_ref, lp_ref, lse_ref = _run_one(False)
        assert torch.equal(c_fast, c_ref), f"expect_fast={expect_fast} tp={tp_val} tk={tk_val} cand mismatch {c_fast} vs {c_ref}"
        assert torch.allclose(lse_fast, lse_ref, atol=1e-5, rtol=1e-5)
        fin_fast = torch.isfinite(lp_fast)
        fin_ref = torch.isfinite(lp_ref)
        assert torch.equal(fin_fast, fin_ref), f"expect_fast={expect_fast} tp={tp_val} tk={tk_val} finiteness mismatch"
        assert torch.allclose(lp_fast[fin_fast], lp_ref[fin_ref], rtol=1e-5, atol=1e-4)
        if expect_fast:
            top1_lp = lp_fast.gather(1, c_fast.long().unsqueeze(1))
            assert torch.equal(top1_lp, torch.zeros_like(top1_lp))


def _shm_child(rank, world, port):
    cards = [c for c in (os.environ.get("MUSA_VISIBLE_DEVICES") or "").replace(" ", ",").split(",") if c]
    if len(cards) >= world:
        os.environ["MUSA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = cards[rank]
    import torch.distributed as dist
    from deepinfer.musa_ops.shims.engram_buffer import HostEngramBuffer

    per, h, layers = 512, 64, 2
    padded = world * per
    g = torch.Generator().manual_seed(77)
    w = torch.randn(layers, padded, h, generator=g).to(torch.float8_e4m3fn)
    sf = torch.randint(1, 250, (layers, padded, 4), generator=g, dtype=torch.uint8)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    try:
        lo, hi = rank * per, (rank + 1) * per
        buf = HostEngramBuffer(group=dist.group.WORLD)
        buf.padded_rows_per_layer = [padded] * layers
        w_shards = [w[lid, lo:hi].contiguous() for lid in range(layers)]
        sf_shards = [sf[lid, lo:hi].contiguous() for lid in range(layers)]
        # Verify shm init works even when model allocation runs inside `with torch.device("musa"):`.
        if torch.musa.is_available():
            with torch.device("musa"):
                buf.write(w_shards, sfs=sf_shards)
        else:
            buf.write(w_shards, sfs=sf_shards)
        assert buf._shm_enabled, f"rank={rank}: expected /dev/shm enabled"
        # Wait for all ranks to finish write() and unlink before checking /dev/shm globally.
        dist.barrier()
        assert len(glob.glob("/dev/shm/deepinfer_eg_*")) == 0

        hashes = [
            [(r * per + rank * 3 + k) for r in range(world)] + [-1]
            for k in range(layers)
        ]
        # Test asymmetric fetch (only rank 0 fetches first!) + all ranks prefetch_graph_static
        if rank == 0:
            hooks = buf.fetch(torch.tensor(hashes, dtype=torch.int32))
            for lid, hook in enumerate(hooks):
                emb, sfc = hook()
                got_w = emb.cpu().view(torch.uint8)
                got_sf = sfc.cpu().view(torch.uint8)
                for pos, hid in enumerate(hashes[lid]):
                    if hid < 0:
                        assert torch.all(got_w[pos] == 0)
                        assert torch.all(got_sf[pos] == 127)
                    else:
                        assert torch.equal(got_w[pos], w[lid, hid].view(torch.uint8))
                        assert torch.equal(got_sf[pos], sf[lid, hid].view(torch.uint8).reshape(-1))
        dist.barrier()
        if torch.musa.is_available():
            dev = torch.device("musa:0")
            buf.prefetch_graph_static(torch.tensor(hashes, dtype=torch.int32), dev)
            static_b = buf.ensure_graph_static(len(hashes[0]), 1, dev)
            for lid, (eg, sfg) in enumerate(static_b):
                got_w = eg.cpu().view(torch.uint8)
                for pos, hid in enumerate(hashes[lid]):
                    if hid >= 0:
                        assert torch.equal(got_w[pos], w[lid, hid].view(torch.uint8))
        buf.destroy()
        assert len(glob.glob("/dev/shm/deepinfer_eg_*")) == 0
    finally:
        dist.destroy_process_group()


def test_engram_shm_4ranks_and_no_leak():
    import torch.multiprocessing as mp
    port = 29780 + (os.getpid() % 40)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_shm_child, args=(r, 4, port)) for r in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
    assert [p.exitcode for p in procs] == [0] * 4
    assert len(glob.glob("/dev/shm/deepinfer_eg_*")) == 0
