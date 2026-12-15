# SPDX-License-Identifier: Apache-2.0
"""Round 10 unit tests for MTT S5000 (MP31) Decode kernels & shims."""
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


class _EnvGuard:
    def __init__(self, key: str, value: str) -> None:
        self.key = key
        self.value = value
        self.prev: str | None = None

    def __enter__(self) -> None:
        self.prev = os.environ.get(self.key)
        os.environ[self.key] = self.value

    def __exit__(self, *args) -> None:
        if self.prev is None:
            os.environ.pop(self.key, None)
        else:
            os.environ[self.key] = self.prev


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_round10_dequant_mxfp4_active_linear_parity():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    torch.manual_seed(1001)

    for E, N, K in [(48, 256, 512), (48, 128, 256), (136, 64, 128)]:
        bq = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
        bsf_u8 = torch.randint(120, 132, (E, N, K // 32), dtype=torch.uint8, device=dev)
        bsf_i32 = bsf_u8.contiguous().view(torch.int32)

        for use_i32 in (True, False):
            bsf = bsf_i32 if use_i32 else bsf_u8
            # Cases: 0 active experts, 1 middle active expert, multiple non-contiguous active experts
            cnts_list = [
                [],
                [(7, 8)],
                [(1, 4), (17, 12), (E - 1, 6)],
            ]
            for active_spec in cnts_list:
                cnts = torch.zeros((E,), dtype=torch.int32, device=dev)
                for e_idx, n_tok in active_spec:
                    cnts[e_idx] = n_tok
                psum = cnts.cumsum(0).to(torch.int32)
                m_max = max(int(psum[-1].item()), 16)

                out = torch.full((E, N, K), 123.0, dtype=torch.bfloat16, device=dev)
                ok = mp31.dequant_mxfp4_active_bf16_musa(bq, bsf, psum, out, m_max)
                assert ok

                active_set = {e_idx for e_idx, _ in active_spec}
                for e_idx in active_set:
                    ref_e = dg._dequant((bq[e_idx], bsf[e_idx]), 1, 32, torch.bfloat16)
                    assert torch.equal(out[e_idx].cpu(), ref_e.cpu())
                for e_idx in range(E):
                    if e_idx not in active_set:
                        assert float(out[e_idx, 0, 0].item()) == 123.0


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_round10_fp8_block_gemv_hw_v3_and_v2_parity():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    torch.manual_seed(1002)

    cases = [
        # (M, N, K, gn, gk, use_i32)
        (1, 576, 5120, 32, 32, True),
        (1, 1536, 5120, 32, 32, False),
        (1, 5120, 2304, 32, 32, True),
        (2, 5120, 8192, 32, 32, True),
        (2, 5120, 2304, 128, 128, False),
        (3, 576, 5120, 32, 32, True),
        (4, 576, 5120, 32, 32, True),
        (4, 8192, 1536, 32, 32, True),
        (4, 5120, 8192, 32, 32, True),
        (4, 5120, 2304, 32, 32, False),
        # Non-pow2 gn path
        (4, 300, 256, 3, 32, True),
        (1, 300, 256, 3, 32, True),
        (8, 256, 512, 32, 32, True),
    ]
    for M, N, K, gn, gk, use_i32 in cases:
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
        w_q = (torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.5).to(torch.float8_e4m3fn)
        sf_r = (N + gn - 1) // gn
        sf_c = (K + gk - 1) // gk
        if use_i32:
            ws = torch.randint(122, 131, (sf_r, ((sf_c + 3) // 4) * 4), dtype=torch.uint8, device=dev).view(torch.int32)
        else:
            ws = torch.randint(122, 131, (sf_r, sf_c), dtype=torch.uint8, device=dev)
        y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        ok = mp31.fp8_block_gemv_musa(x, w_q, ws, y, gn, gk)
        assert ok

        w_ref = dg._dequant((w_q, ws), gn, gk, torch.bfloat16)
        y_ref = x @ w_ref.t()
        assert _cos(y, y_ref) >= 0.9999


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_round10_fp8_einsum_decode_parity():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    torch.manual_seed(1003)

    for T in (1, 2, 4, 8):
        H = 64 if T <= 4 else 16
        a_bf = torch.randn((T, H, 512), dtype=torch.bfloat16, device=dev) * 0.5
        b_bf = torch.randn((H, 128, 512), dtype=torch.bfloat16, device=dev) * 0.5
        a_q, a_sf_i32 = mp31.per_token_cast_fp8_ue8m0_musa(a_bf.reshape(-1, 512), use_packed_ue8m0=True, amax_min=1e-12)
        a_q, a_sf_i32 = a_q.view(T, H, 512), a_sf_i32.view(T, H, 4)
        b_q, b_sf_i32 = mp31.per_token_cast_fp8_ue8m0_musa(b_bf.reshape(-1, 512), use_packed_ue8m0=True, amax_min=1e-12)
        b_q, b_sf_i32 = b_q.view(H, 128, 512), b_sf_i32.view(H, 128, 4)

        for use_2d_tma in (True, False):
            for use_u8_in in (False, True):
                a_sf = a_sf_i32.view(torch.uint8) if use_u8_in else a_sf_i32
                b_sf = b_sf_i32.view(torch.uint8) if use_u8_in else b_sf_i32
                if use_2d_tma:
                    sf_dec = torch.empty_strided((T, H), (1, dg.get_tma_aligned_size(T, 4)), dtype=torch.int32, device=dev)
                    sf_ref = torch.empty_strided((T, H), (1, dg.get_tma_aligned_size(T, 4)), dtype=torch.int32, device=dev)
                else:
                    sf_dec = torch.empty((T, H, 1), dtype=torch.int32, device=dev)
                    sf_ref = torch.empty((T, H, 1), dtype=torch.int32, device=dev)
                out_dec = torch.empty((T, H, 128), dtype=torch.float8_e4m3fn, device=dev)
                out_ref = torch.empty_like(out_dec)

                dg.fp8_einsum("bhr,hdr->bhd", (a_q, a_sf), (b_q, b_sf), (out_dec, sf_dec), recipe=(1, 1, 32))
                with _EnvGuard("DEEPINFER_MUSA_FAST_EINSUM_DEC", "0"):
                    dg.fp8_einsum("bhr,hdr->bhd", (a_q, a_sf), (b_q, b_sf), (out_ref, sf_ref), recipe=(1, 1, 32))

                deq_dec = dg._dequant((out_dec.flatten(1, 2), sf_dec.reshape(T, H)), 1, 32, torch.float32)
                deq_ref = dg._dequant((out_ref.flatten(1, 2), sf_ref.reshape(T, H)), 1, 32, torch.float32)
                assert _cos(deq_dec, deq_ref) >= 0.9998

    # Non-(R=512, D=128) must safely reject on direct helper and succeed via fp8_einsum shim fallback
    aq_small = torch.zeros((1, 4, 256), dtype=torch.float8_e4m3fn, device=dev)
    asf_small = torch.full((1, 4, 2), 0x7F7F7F7F, dtype=torch.int32, device=dev)
    bq_small = torch.zeros((4, 64, 256), dtype=torch.float8_e4m3fn, device=dev)
    bsf_small = torch.full((4, 64, 2), 0x7F7F7F7F, dtype=torch.int32, device=dev)
    oq_small = torch.empty((1, 4, 64), dtype=torch.float8_e4m3fn, device=dev)
    osf_small = torch.empty((1, 4, 1), dtype=torch.int32, device=dev)
    assert not mp31.fp8_einsum_decode_musa(aq_small, asf_small, bq_small, bsf_small, oq_small, osf_small)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_round10_mega_mhc_parallel_stage2_parity():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    torch.manual_seed(1004)

    for T, D in [(1, 5120), (4, 5120), (2, 192)]:
        for has_pp in (True, False):
            x = torch.randn((T, D), dtype=torch.bfloat16, device=dev) * 0.5
            res = torch.randn((T, 4, D), dtype=torch.bfloat16, device=dev) * 0.5
            pp = (torch.randn((T, 4), dtype=torch.float32, device=dev) * 0.3) if has_pp else None
            pm = torch.randn((T, 4), dtype=torch.float32, device=dev) * 0.3
            cr = torch.randn((T, 4, 4), dtype=torch.float32, device=dev) * 0.3
            fn = torch.randn((24, 4 * D), dtype=torch.float32, device=dev) * 0.05
            ms = torch.ones((3,), dtype=torch.float32, device=dev) * 0.25
            mb = torch.randn((24,), dtype=torch.float32, device=dev) * 0.1
            lnw = torch.randn((D,), dtype=torch.bfloat16, device=dev) + 1.0

            nr_fast = torch.empty_like(res)
            npv_fast = torch.empty((T, 4), dtype=torch.float32, device=dev)
            npo_fast = torch.empty((T, 4), dtype=torch.float32, device=dev)
            ncr_fast = torch.empty((T, 4, 4), dtype=torch.float32, device=dev)
            ybf_fast = torch.empty((T, D), dtype=torch.bfloat16, device=dev)
            yq_fast = torch.empty((T, D), dtype=torch.float8_e4m3fn, device=dev)
            packs = ((D >> 5) + 3) >> 2
            ysf_fast = torch.empty_strided((T, packs), (1, dg.get_tma_aligned_size(T, 4)), dtype=torch.int32, device=dev)

            nr_ref = torch.empty_like(res)
            npv_ref = torch.empty_like(npv_fast)
            npo_ref = torch.empty_like(npo_fast)
            ncr_ref = torch.empty_like(ncr_fast)
            ybf_ref = torch.empty_like(ybf_fast)
            yq_ref = torch.empty_like(yq_fast)
            ysf_ref = torch.empty_strided((T, packs), (1, dg.get_tma_aligned_size(T, 4)), dtype=torch.int32, device=dev)

            dg.mega_mhc(
                x, res, pp, pm, cr,
                fn=fn, mix_scales=ms, mix_bases=mb,
                hc_mult=4, hc_norm_eps=1e-6, hc_pre_eps=1e-4, hc_post_scale=2.0,
                sinkhorn_eps=1e-6, num_sinkhorn_iters=20,
                rmsnorm_weight=lnw, rmsnorm_eps=1e-6, rmsnorm_scale=1.0,
                new_residual=nr_fast, new_prev_mix=npv_fast, new_post_mix=npo_fast,
                new_comb_res_mix=ncr_fast, y_bf16=ybf_fast, y_fp8=yq_fast, y_gemm_sf=ysf_fast,
            )
            with _EnvGuard("DEEPINFER_MUSA_MEGA_MHC", "0"):
                dg.mega_mhc(
                    x, res, pp, pm, cr,
                    fn=fn, mix_scales=ms, mix_bases=mb,
                    hc_mult=4, hc_norm_eps=1e-6, hc_pre_eps=1e-4, hc_post_scale=2.0,
                    sinkhorn_eps=1e-6, num_sinkhorn_iters=20,
                    rmsnorm_weight=lnw, rmsnorm_eps=1e-6, rmsnorm_scale=1.0,
                    new_residual=nr_ref, new_prev_mix=npv_ref, new_post_mix=npo_ref,
                    new_comb_res_mix=ncr_ref, y_bf16=ybf_ref, y_fp8=yq_ref, y_gemm_sf=ysf_ref,
                )

            assert _cos(nr_fast, nr_ref) >= 0.99999
            assert _cos(npv_fast, npv_ref) >= 0.99999
            assert _cos(npo_fast, npo_ref) >= 0.99999
            assert _cos(ncr_fast, ncr_ref) >= 0.99999
            assert _cos(ybf_fast, ybf_ref) >= 0.99999

            deq_fast = dg._dequant((yq_fast, ysf_fast), 1, 32, torch.float32)
            deq_ref = dg._dequant((yq_ref, ysf_ref), 1, 32, torch.float32)
            assert _cos(deq_fast, deq_ref) >= 0.9998


def _grouped_fp32_ref(a_f32: torch.Tensor, bq: torch.Tensor, bsf: torch.Tensor, psum: torch.Tensor) -> torch.Tensor:
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    E, N, _ = bq.shape
    M = int(a_f32.shape[0])
    ref = torch.zeros((M, N), dtype=torch.float32, device=a_f32.device)
    ps_list = psum.tolist()
    prev = 0
    for e in range(E):
        end = min(int(ps_list[e]), M)
        if end > prev:
            w_f32 = dg._dequant((bq[e], bsf[e]), 1, 32, torch.float32)
            ref[prev:end] = a_f32[prev:end] @ w_f32.t()
        prev = max(prev, end)
    return ref


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_swar112_dequant_bit_exact():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    b256 = torch.arange(0, 256, dtype=torch.uint8, device=dev).view(16, 16)
    # 13 blocks per row for sf_code in [112..124] -> K = 416; pack to 16 blocks (K=512) for int32 too
    bq_u8 = torch.cat([b256.repeat(1, 13), torch.zeros((16, 3 * 16), dtype=torch.uint8, device=dev)], dim=1).unsqueeze(0).contiguous()
    sf_13 = torch.arange(112, 125, dtype=torch.uint8, device=dev).repeat(16, 1)
    sf_16_u8 = torch.cat([sf_13, torch.full((16, 3), 112, dtype=torch.uint8, device=dev)], dim=1).unsqueeze(0).contiguous()
    sf_4_i32 = sf_16_u8.view(torch.int32)

    ps_zero = torch.zeros((1,), dtype=torch.int32, device=dev)
    ps_one = torch.tensor([1], dtype=torch.int32, device=dev)
    out = torch.full((1, 16, 512), 77, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)

    # Early exit on total_m == 0 must leave sentinel untouched
    assert mp31.dequant_mxfp4_active_fp8_swar112_musa(bq_u8, sf_4_i32, ps_zero, out, 1)
    assert torch.all(out.view(torch.uint8) == 77)

    ref_f32 = dg._dequant((bq_u8[0], sf_16_u8[0]), 1, 32, torch.float32) * (2.0 ** 9)
    ref_fp8 = ref_f32.to(torch.float8_e4m3fn)
    for sf_t in (sf_16_u8, sf_4_i32):
        out_t = torch.empty((1, 16, 512), dtype=torch.float8_e4m3fn, device=dev)
        assert mp31.dequant_mxfp4_active_fp8_swar112_musa(bq_u8, sf_t, ps_one, out_t, 1)
        torch.musa.synchronize()
        assert int((out_t[0].view(torch.uint8) != ref_fp8.view(torch.uint8)).sum().item()) == 0


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_swar112_fp8_grouped_gemm_parity_and_graph():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31
    from deepinfer.musa_ops.kernels import mxfp4_grouped_triton_musa as mg_triton
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    torch.manual_seed(1005)
    E, N, K = 48, 256, 512
    bq = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
    bsf_i32 = torch.randint(112, 125, (E, N, K // 32), dtype=torch.uint8, device=dev).view(torch.int32)
    bsf_tma = torch.empty_strided(bsf_i32.shape, (N * (K // 128), 1, N), dtype=torch.int32, device=dev)
    bsf_tma.copy_(bsf_i32)
    bsf_u8 = bsf_i32.view(torch.uint8)

    # Eager parity: TMA col-major int32 a_sf, row-major int32 a_sf, and uint8 a_sf
    M_max = 128
    a_bf = torch.randn((M_max, K), dtype=torch.bfloat16, device=dev) * 0.5
    aq_tma, asf_tma = dg.per_token_cast_fp8(a_bf, 32, use_tma=True) if hasattr(dg, "per_token_cast_fp8") else (None, None)
    if aq_tma is None:
        aq_tma, asf_tma = mp31.per_token_cast_fp8_ue8m0_musa(a_bf, use_packed_ue8m0=True)
    aq_row, asf_row_i32 = mp31.per_token_cast_fp8_ue8m0_musa(a_bf, use_packed_ue8m0=True)
    asf_tma = torch.empty_strided(asf_row_i32.shape, (1, dg.get_tma_aligned_size(M_max, 4)), dtype=torch.int32, device=dev)
    asf_tma.copy_(asf_row_i32)
    asf_u8 = asf_row_i32.view(torch.uint8)

    cnt = torch.zeros((E,), dtype=torch.int32, device=dev)
    cnt[3] = 20  # > BM=16
    cnt[11] = 8
    cnt[27] = 5
    psum = cnt.cumsum(0).to(torch.int32)
    tot = int(psum[-1].item())

    for a_sf_var in (asf_tma, asf_row_i32, asf_u8):
        for b_sf_var in (bsf_i32, bsf_tma, bsf_u8):
            d = torch.zeros((M_max, N), dtype=torch.bfloat16, device=dev)
            assert mg_triton.m_grouped_fp8_mxfp4_swar_tc_graph_musa(aq_row, a_sf_var, bq, b_sf_var, psum, d)
            a_ref = dg._dequant((aq_row, a_sf_var), 1, 32, torch.float32)
            ref = _grouped_fp32_ref(a_ref, bq, b_sf_var, psum)
            assert _cos(d[:tot], ref[:tot]) >= 0.9995

    # MUSA Graph capture + dynamic replay (act=0, 1x8, 6x8, 12x3) using TMA col-major b_sf too
    aq_buf = torch.zeros_like(aq_row)
    asf_buf = torch.empty_like(asf_tma)
    psum_buf = torch.zeros((E,), dtype=torch.int32, device=dev)
    d_buf = torch.empty((M_max, N), dtype=torch.bfloat16, device=dev)

    # Warmup outside capture so b_sf cache & Triton JIT populate cleanly
    aq_buf.copy_(aq_row)
    asf_buf.copy_(asf_tma)
    psum_buf.copy_(psum)
    assert mg_triton.m_grouped_fp8_mxfp4_swar_tc_graph_musa(aq_buf, asf_buf, bq, bsf_tma, psum_buf, d_buf)
    torch.musa.synchronize()

    s = torch.musa.Stream()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g, stream=s):
        d_buf.zero_()
        assert mg_triton.m_grouped_fp8_mxfp4_swar_tc_graph_musa(aq_buf, asf_buf, bq, bsf_tma, psum_buf, d_buf)

    for active_spec in ([], [(7, 8)], [(i * 5, 8) for i in range(6)], [(i * 3, 3) for i in range(12)]):
        cnt_r = torch.zeros((E,), dtype=torch.int32, device=dev)
        for idx, m_cnt in active_spec:
            cnt_r[idx] = m_cnt
        ps_r = cnt_r.cumsum(0).to(torch.int32)
        tot_r = int(ps_r[-1].item())
        a_bf_r = torch.randn((M_max, K), dtype=torch.bfloat16, device=dev) * 0.5
        aq_r, asf_r = mp31.per_token_cast_fp8_ue8m0_musa(a_bf_r, use_packed_ue8m0=True)
        aq_buf.copy_(aq_r)
        asf_buf.copy_(asf_r)
        psum_buf.copy_(ps_r)
        g.replay()
        torch.musa.synchronize()
        if tot_r == 0:
            assert float(d_buf.abs().max().item()) == 0.0
        else:
            a_ref_r = dg._dequant((aq_r, asf_r), 1, 32, torch.float32)
            ref_r = _grouped_fp32_ref(a_ref_r, bq, bsf_i32, ps_r)
            assert _cos(d_buf[:tot_r], ref_r[:tot_r]) >= 0.9995


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_swar112_out_of_range_fallback():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31
    from deepinfer.musa_ops.kernels import mxfp4_grouped_triton_musa as mg_triton
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    torch.manual_seed(1006)
    E, N, K, M = 16, 128, 256, 160
    bq = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
    a_bf = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
    aq, asf = mp31.per_token_cast_fp8_ue8m0_musa(a_bf, use_packed_ue8m0=True)
    cnt = torch.zeros((E,), dtype=torch.int32, device=dev)
    cnt[2] = 6
    cnt[9] = 10
    psum = cnt.cumsum(0).to(torch.int32)
    tot = int(psum[-1].item())
    a_ref = dg._dequant((aq, asf), 1, 32, torch.float32)

    for bad_val in (100, 130):
        bsf_bad = torch.randint(112, 125, (E, N, K // 32), dtype=torch.uint8, device=dev)
        bsf_bad[2, 0, 0] = bad_val
        bsf_bad_i32 = bsf_bad.contiguous().view(torch.int32)
        d = torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
        assert not mg_triton.m_grouped_fp8_mxfp4_swar_tc_graph_musa(aq, asf, bq, bsf_bad_i32, psum, d)

        # In-place bump must invalidate cache cleanly even if mutated to valid range
        bsf_bad[2, 0, 0] = 118
        assert mg_triton.m_grouped_fp8_mxfp4_swar_tc_graph_musa(aq, asf, bq, bsf_bad_i32, psum, d)
        assert _cos(d[:tot], _grouped_fp32_ref(a_ref, bq, bsf_bad_i32, psum)[:tot]) >= 0.9995

        # Mutate back to out-of-range -> shim falls back to 2S_BF16 cleanly
        bsf_bad[2, 0, 0] = bad_val
        d_shim = torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
        dg.m_grouped_fp8_fp4_gemm_nt_contiguous((aq, asf), (bq, bsf_bad_i32), d_shim, psum, use_psum_layout=True)
        assert _cos(d_shim[:tot], _grouped_fp32_ref(a_ref, bq, bsf_bad_i32, psum)[:tot]) >= 0.9995

    # Verify torch.inference_mode() + TMA column-major b_sf (no _version, stride(-1)!=1) work cleanly
    with torch.inference_mode():
        bsf_inf = torch.randint(112, 125, (E, N, K // 32), dtype=torch.uint8, device=dev).view(torch.int32)
        bsf_inf_tma = torch.empty_strided((E, N, K // 128), (N * (K // 128), 1, N), dtype=torch.int32, device=dev)
        bsf_inf_tma.copy_(bsf_inf)
        for bsf_case in (bsf_inf, bsf_inf_tma):
            d_inf = torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
            assert mg_triton.m_grouped_fp8_mxfp4_swar_tc_graph_musa(aq, asf, bq, bsf_case, psum, d_inf)
            assert mg_triton.m_grouped_fp8_mxfp4_swar_tc_graph_musa(aq, asf, bq, bsf_case, psum, d_inf)
            assert _cos(d_inf[:tot], _grouped_fp32_ref(a_ref, bq, bsf_case, psum)[:tot]) >= 0.9995

            s_inf = torch.musa.Stream()
            g_inf = torch.musa.MUSAGraph()
            with torch.musa.graph(g_inf, stream=s_inf):
                d_inf.zero_()
                assert mg_triton.m_grouped_fp8_mxfp4_swar_tc_graph_musa(aq, asf, bq, bsf_case, psum, d_inf)
            g_inf.replay()
            torch.musa.synchronize()
            assert _cos(d_inf[:tot], _grouped_fp32_ref(a_ref, bq, bsf_case, psum)[:tot]) >= 0.9995


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_dirlean_grouped_fp8_mxfp4_parity():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    torch.manual_seed(1007)
    E, N, K, M = 48, 256, 512, 64
    bq = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
    bsf = torch.randint(112, 125, (E, N, K // 32), dtype=torch.uint8, device=dev).view(torch.int32)
    bsf_tma = torch.empty_strided(bsf.shape, (N * (K // 128), 1, N), dtype=torch.int32, device=dev)
    bsf_tma.copy_(bsf)
    a_bf = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
    aq, asf_row = mp31.per_token_cast_fp8_ue8m0_musa(a_bf, use_packed_ue8m0=True)
    asf_tma = torch.empty_strided(asf_row.shape, (1, dg.get_tma_aligned_size(M, 4)), dtype=torch.int32, device=dev)
    asf_tma.copy_(asf_row)
    a_ref = dg._dequant((aq, asf_tma), 1, 32, torch.float32)

    for active_spec in ([], [(4, 1)], [(1, 1), (12, 1), (37, 1)], [(i * 7, 1) for i in range(6)]):
        cnt = torch.zeros((E,), dtype=torch.int32, device=dev)
        for idx, m_cnt in active_spec:
            cnt[idx] = m_cnt
        psum = cnt.cumsum(0).to(torch.int32)
        tot = int(psum[-1].item())

        d_dir = torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
        assert mp31.m_grouped_fp8_mxfp4_gemv_musa(aq, asf_tma, bq, bsf_tma, psum, d_dir, allow_large=True)
        d_shim = torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
        dg.m_grouped_fp8_fp4_gemm_nt_contiguous((aq, asf_tma), (bq, bsf_tma), d_shim, psum, use_psum_layout=True)
        if tot == 0:
            assert float(d_dir.abs().max().item()) == 0.0
            assert float(d_shim.abs().max().item()) == 0.0
        else:
            ref = _grouped_fp32_ref(a_ref, bq, bsf_tma, psum)
            assert _cos(d_dir[:tot], ref[:tot]) >= 0.9998
            assert _cos(d_shim[:tot], ref[:tot]) >= 0.9998
