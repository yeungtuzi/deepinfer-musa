# SPDX-License-Identifier: Apache-2.0
"""Round 4 MUSA native & Triton kernel numerical, contract, and performance tests."""
from __future__ import annotations

import os
import socket
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

# Import ops BEFORE cache_common so gather_patch re-init preserves V41_FORMAT identity.
from deepinfer.model_executor.layers.tilelang_ops import ops  # noqa: E402,F401
from deepinfer.model_executor.layers.tilelang_ops.cache_common import (  # noqa: E402
    FP4_INDEX_KV_FORMAT,
    FP8_FLOAT32_SF_INDEX_KV_FORMAT,
    MXFP8_INDEX_KV_FORMAT,
    V41_FORMAT,
    V41_FP4_FORMAT,
    alloc_kv_cache,
    split_kv_cache,
)
from deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache import (  # noqa: E402
    load_paged_kv_cache,
    load_paged_kv_cache_ref,
)
from deepinfer.musa_ops.kernels import mp31_gemm_musa  # noqa: E402
from deepinfer.musa_ops.kernels import sparse_mla_musa  # noqa: E402
from deepinfer.musa_ops.shims import deep_ep_shim as dep  # noqa: E402
from deepinfer.musa_ops.shims import deep_gemm_shim as dg  # noqa: E402
from deepinfer.musa_ops.shims import flash_mla_shim as fm  # noqa: E402
from deepinfer.musa_ops.shims import tile_kernels_mhc_shim as mhc_shim  # noqa: E402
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
# 1. Sparse MLA Triton tuned schedule (parity + T=1024 latency < 12ms)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dv", [512, 448])
def test_sparse_mla_triton_round4_parity(dev, monkeypatch, dv):
    T, K, H, D, C = 16, 192, 64, 512, 128
    g = torch.Generator("cpu").manual_seed(401 + dv)
    q = (torch.randn(T, H, D, generator=g) * 0.4).to(device=dev, dtype=torch.bfloat16)
    kv = (torch.randn(K, 1, D, generator=g) * 0.4).to(device=dev, dtype=torch.bfloat16)
    idx = torch.randint(-3, K + 3, (T, 1, C), generator=g, dtype=torch.int32).to(dev)
    idx[0] = -1
    idx[1, :, :64] = -1
    tlen = torch.full((T,), C, dtype=torch.int32, device=dev)
    tlen[2] = 0
    tlen[3] = 19
    sink = torch.linspace(-0.5, 0.5, H, dtype=torch.float32, device=dev)

    monkeypatch.delenv("DEEPINFER_MUSA_DISABLE_FAST_SPARSE_MLA", raising=False)
    o_fast, _, lse_fast = fm.flash_mla_sparse_fwd(
        q, kv, idx, sm_scale=D ** -0.5, d_v=dv, attn_sink=sink, topk_length=tlen,
    )
    monkeypatch.setenv("DEEPINFER_MUSA_DISABLE_FAST_SPARSE_MLA", "1")
    o_ref, _, lse_ref = fm.flash_mla_sparse_fwd(
        q, kv, idx, sm_scale=D ** -0.5, d_v=dv, attn_sink=sink, topk_length=tlen,
    )
    assert _cos(o_fast, o_ref) >= 0.9995
    assert torch.allclose(
        lse_fast.cpu().nan_to_num(neginf=-999.0),
        lse_ref.cpu().nan_to_num(neginf=-999.0),
        atol=5e-3,
        rtol=5e-3,
    )


def test_sparse_mla_triton_t1024_latency(dev, monkeypatch):
    monkeypatch.delenv("DEEPINFER_MUSA_DISABLE_FAST_SPARSE_MLA", raising=False)
    T, K, H, D, dv, tk = 1024, 4096, 64, 512, 512, 2048
    g = torch.Generator("cpu").manual_seed(402)
    q = (torch.randn(T, H, D, generator=g) * 0.25).to(device=dev, dtype=torch.bfloat16)
    kv = (torch.randn(K, 1, D, generator=g) * 0.25).to(device=dev, dtype=torch.bfloat16)
    idx = torch.randint(0, K, (T, 1, tk), generator=g, dtype=torch.int32).to(dev)

    for _ in range(2):
        o, _, _ = fm.flash_mla_sparse_fwd(q, kv, idx, sm_scale=D ** -0.5, d_v=dv)
    torch.musa.synchronize(dev)

    iters = 5
    t0 = time.perf_counter()
    for _ in range(iters):
        o, _, _ = fm.flash_mla_sparse_fwd(q, kv, idx, sm_scale=D ** -0.5, d_v=dv)
    torch.musa.synchronize(dev)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
    assert o.shape == (T, H, dv) and torch.isfinite(o).all()
    print(f"\n[sparse_mla] T={T}, H={H}, D={D}, tk={tk}: {avg_ms:.2f} ms/call")
    assert avg_ms < 12.0, f"sparse_mla regression: {avg_ms:.2f} ms/call >= 12.0 ms"


# ---------------------------------------------------------------------------
# 2. MLA q_norm_rope_bf16 & out_rope_cast_fp8_ue8m0
# ---------------------------------------------------------------------------

def _dequant_fp8_3d(fp8: torch.Tensor, sf: torch.Tensor, n_grp: int, dv: int) -> torch.Tensor:
    T = fp8.shape[0]
    u8 = sf.view(torch.uint8)[..., : (fp8.shape[-1] // 32)]
    scale = torch.where(u8 == 0, torch.zeros_like(u8, dtype=torch.float32), (u8.to(torch.int32) << 23).view(torch.float32))
    return (fp8.float().view(T, n_grp, -1, 32) * scale.unsqueeze(-1)).reshape(T, -1, dv)


@pytest.mark.parametrize("D", [576, 512])
@pytest.mark.parametrize("do_norm", [True, False])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("conjugate", [False, True])
def test_q_norm_rope_bf16_musa_direct(dev, D, do_norm, is_neox, conjugate):
    T, H, rdim = 8, 64, 64
    g = torch.Generator("cpu").manual_seed(410 + D + int(do_norm) * 2 + int(is_neox) + int(conjugate) * 4)
    q = torch.randn((T, H, D), generator=g, dtype=torch.bfloat16).to(dev)
    pos = torch.tensor([0, 3, 7, 15, 2, 9, 11, 27], dtype=torch.int64, device=dev)
    ang = torch.outer(
        torch.arange(32, dtype=torch.float32, device=dev),
        1.0 / (10000.0 ** (torch.arange(0, rdim, 2, dtype=torch.float32, device=dev) / rdim)),
    )
    cs = torch.cat([ang.cos(), ang.sin()], dim=-1)
    out = torch.empty_like(q)
    assert mp31_gemm_musa.q_norm_rope_bf16_musa(q, pos, cs, out, rdim, do_norm, 1e-6, is_neox, conjugate)

    ref = fm._apply_rmsnorm(q, 1e-6) if do_norm else q
    ref = fm._apply_rope(ref, pos, cs, rdim, is_neox, conjugate)
    assert _cos(out, ref) >= 0.9999
    assert float((out.cpu().float() - ref.cpu().float()).abs().max()) < 0.05


@pytest.mark.parametrize("n_wv_group", [2, 4])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("enable_q_norm", [True, False])
def test_mla_fused_norm_rope_cast_prefill_and_decode(dev, monkeypatch, n_wv_group, is_neox, enable_q_norm):
    T, H, D_pre, D_dec, dv, rdim = 4, 64, 512, 576, 512, 64
    g = torch.Generator("cpu").manual_seed(420 + n_wv_group * 10 + int(is_neox) + int(enable_q_norm) * 2)
    pos = torch.tensor([1, 4, 9, 21], dtype=torch.int64, device=dev)
    ang = torch.outer(
        torch.arange(32, dtype=torch.float32, device=dev),
        1.0 / (10000.0 ** (torch.arange(0, rdim, 2, dtype=torch.float32, device=dev) / rdim)),
    )
    cs = torch.cat([ang.cos(), ang.sin()], dim=-1)
    sink = torch.linspace(-0.3, 0.3, H, dtype=torch.float32, device=dev)

    # Prefill D=512, dv=512
    q_pre = (torch.randn((T, H, D_pre), generator=g) * 0.5).to(dev, torch.bfloat16)
    kv_pre = (torch.randn((16, 1, D_pre), generator=g) * 0.5).to(dev, torch.bfloat16)
    idx_pre = torch.randint(0, 16, (T, 1, 8), generator=g, dtype=torch.int32).to(dev)

    monkeypatch.delenv("DEEPINFER_MUSA_FAST_MLA_NRARC", raising=False)
    fp8_1, sf_1, _, lse_1 = fm.fused_norm_rope_attn_rope_cast.prefill(
        q=q_pre, kv=kv_pre, indices=idx_pre, sm_scale=D_pre ** -0.5, attn_sink=sink,
        enable_q_norm=enable_q_norm, rms_norm_eps=1e-6, token_positions=pos,
        is_rope_neox_style=is_neox, rope_dim=rdim, cos_sin_cache=cs,
        n_wv_group=n_wv_group, num_per_channels=32, use_packed_ue8m0=True,
    )
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_MLA_NRARC", "0")
    fp8_0, sf_0, _, lse_0 = fm.fused_norm_rope_attn_rope_cast.prefill(
        q=q_pre, kv=kv_pre, indices=idx_pre, sm_scale=D_pre ** -0.5, attn_sink=sink,
        enable_q_norm=enable_q_norm, rms_norm_eps=1e-6, token_positions=pos,
        is_rope_neox_style=is_neox, rope_dim=rdim, cos_sin_cache=cs,
        n_wv_group=n_wv_group, num_per_channels=32, use_packed_ue8m0=True,
    )
    assert fp8_1.dtype == torch.float8_e4m3fn and sf_1.dtype == torch.int32
    assert torch.allclose(lse_1.cpu(), lse_0.cpu(), atol=1e-4, rtol=1e-4)
    assert _cos(_dequant_fp8_3d(fp8_1, sf_1, n_wv_group, dv), _dequant_fp8_3d(fp8_0, sf_0, n_wv_group, dv)) >= 0.9995

    # Decode D=576, dv=512 (V41 FP8+UE8M0 KV cache: 576 + 18 = 594 bytes/token)
    q_dec = (torch.randn((T, H, D_dec), generator=g) * 0.5).to(dev, torch.bfloat16)
    kv_raw = (torch.randn((32, D_dec), generator=g) * 0.5).to(dev, torch.bfloat16)
    kq, ksf = mp31_gemm_musa.per_token_cast_fp8_ue8m0_musa(kv_raw, use_tma_aligned_col_major_sf=False, use_packed_ue8m0=True)
    kc = torch.cat([kq.view(torch.uint8), ksf.view(torch.uint8)[:, : D_dec // 32]], dim=-1).view(2, 16, 1, D_dec + D_dec // 32)
    idx_dec = torch.randint(0, 32, (T, 8), generator=g, dtype=torch.int32).to(dev)

    monkeypatch.delenv("DEEPINFER_MUSA_FAST_MLA_NRARC", raising=False)
    dfp8_1, dsf_1, dlse_1 = fm.fused_norm_rope_attn_rope_cast.decode(
        q=q_dec, k_cache=kc, indices_in_kvcache=idx_dec, sm_scale=D_dec ** -0.5, d_v=dv,
        attn_sink=sink, enable_q_norm=enable_q_norm, rms_norm_eps=1e-6, token_positions=pos,
        is_rope_neox_style=is_neox, rope_dim=rdim, cos_sin_cache=cs,
        n_wv_group=n_wv_group, num_per_channels=32, use_packed_ue8m0=True,
    )
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_MLA_NRARC", "0")
    dfp8_0, dsf_0, dlse_0 = fm.fused_norm_rope_attn_rope_cast.decode(
        q=q_dec, k_cache=kc, indices_in_kvcache=idx_dec, sm_scale=D_dec ** -0.5, d_v=dv,
        attn_sink=sink, enable_q_norm=enable_q_norm, rms_norm_eps=1e-6, token_positions=pos,
        is_rope_neox_style=is_neox, rope_dim=rdim, cos_sin_cache=cs,
        n_wv_group=n_wv_group, num_per_channels=32, use_packed_ue8m0=True,
    )
    assert torch.allclose(dlse_1.cpu(), dlse_0.cpu(), atol=1e-4, rtol=1e-4)
    assert _cos(_dequant_fp8_3d(dfp8_1, dsf_1, n_wv_group, dv), _dequant_fp8_3d(dfp8_0, dsf_0, n_wv_group, dv)) >= 0.9995


# ---------------------------------------------------------------------------
# 3. 6 .mu mHC kernels + tf32_hc_prenorm_gemm
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("T,K,N,n_splits", [
    (1, 20480, 24, 16),
    (4, 20480, 24, 16),
    (1024, 20480, 24, 16),
    (1024, 20480, 24, 1),
])
def test_round4_hc_prenorm_gemm_parity(dev, T, K, N, n_splits):
    g = torch.Generator("cpu").manual_seed(430 + T + n_splits)
    a = (torch.randn((T, K), generator=g) * 0.2).to(dev, torch.bfloat16)
    b = (torch.randn((N, K), generator=g) * 0.2).to(dev, torch.float32)
    out_mul = torch.empty((T, N), dtype=torch.float32, device=dev) if n_splits == 1 else torch.empty((n_splits, T, N), dtype=torch.float32, device=dev)
    sqr_sum = torch.empty((T,), dtype=torch.float32, device=dev) if n_splits == 1 else torch.empty((n_splits, T), dtype=torch.float32, device=dev)

    dg.tf32_hc_prenorm_gemm(a, b, out_mul, sqr_sum, n_splits=n_splits)

    af = a.float()
    ref_mul = af @ b.float().t()
    ref_sq = (af * af).sum(dim=-1)
    got_mul = out_mul if n_splits == 1 else out_mul.sum(dim=0)
    got_sq = sqr_sum if n_splits == 1 else sqr_sum.sum(dim=0)
    tol_cos = 0.99999 if T <= 64 else 0.9999
    assert _cos(got_mul, ref_mul) >= tol_cos
    assert _cos(got_sq, ref_sq) >= 0.99999

    if T == 1024 and n_splits == 1:
        # Verify freed weight address reuse never serves stale projections
        del b
        b2 = (torch.randn((N, K), generator=torch.Generator("cpu").manual_seed(999)) * 0.2).to(dev, torch.float32)
        dg.tf32_hc_prenorm_gemm(a, b2, out_mul, sqr_sum, n_splits=1)
        assert _cos(out_mul, af @ b2.float().t()) >= 0.9999


@pytest.mark.parametrize("T", [1, 4, 256])
@pytest.mark.parametrize("G", [1, 2])
def test_round4_mhc_reduce_rmsnorm(dev, monkeypatch, T, G):
    N, splits = 24, 16
    g = torch.Generator("cpu").manual_seed(440 + T + G)
    mul_spl = torch.randn((splits, T, G, N), generator=g, dtype=torch.float32).to(dev)
    sq_spl = torch.rand((splits, T, G), generator=g, dtype=torch.float32).to(dev) * 50.0 + 1.0
    if G == 1:
        mul_spl, sq_spl = mul_spl.squeeze(2), sq_spl.squeeze(2)

    outs = {}
    for flag in ("1", "0"):
        monkeypatch.setenv("DEEPINFER_MUSA_FAST_MHC", flag)
        om = torch.empty((T, G, N), dtype=torch.float32, device=dev)
        osq = torch.empty((T, G), dtype=torch.float32, device=dev)
        onorm = torch.empty((T, N), dtype=torch.float32, device=dev)
        if G == 1:
            om, osq = om.squeeze(1), osq.squeeze(1)
        mhc_shim.mhc_reduce_partials_and_rmsnorm_fwd(mul_spl, sq_spl, om, osq, onorm, 20480, 1e-6, splits)
        outs[flag] = (om, osq, onorm)

    for a, b in zip(outs["1"], outs["0"]):
        assert _cos(a, b) >= 0.99999
        assert float((a.cpu() - b.cpu()).abs().max()) < 5e-4


@pytest.mark.parametrize("T", [1, 4, 512])
def test_round4_mhc_split_apply_post_and_sinkhorn(dev, monkeypatch, T):
    M, H, M3 = 4, 5120, 24
    g = torch.Generator("cpu").manual_seed(450 + T)
    inp = torch.randn((T, M3), generator=g, dtype=torch.float32).to(dev)
    sc = torch.randn((3,), generator=g, dtype=torch.float32).to(dev)
    bs = torch.randn((M3,), generator=g, dtype=torch.float32).to(dev)

    # mhc_pre_split_mixes_fwd
    split_res = {}
    for flag in ("1", "0"):
        monkeypatch.setenv("DEEPINFER_MUSA_FAST_MHC", flag)
        pre_o = torch.empty((T, M), dtype=torch.float32, device=dev)
        post_o = torch.empty((T, M), dtype=torch.float32, device=dev)
        comb_o = torch.empty((T, M * M), dtype=torch.float32, device=dev)
        mhc_shim.mhc_pre_split_mixes_fwd(inp, sc, bs, pre_o, post_o, comb_o, 2.0, 1e-4)
        split_res[flag] = (pre_o, post_o, comb_o)
    for a, b in zip(split_res["1"], split_res["0"]):
        assert _cos(a, b) >= 0.9999

    # mhc_pre_apply_mix_fwd & mhc_post_fwd
    res = (torch.randn((T, M, H), generator=g) * 0.5).to(dev, torch.bfloat16)
    x_sub = (torch.randn((T, H), generator=g) * 0.5).to(dev, torch.bfloat16)
    pre_mix, post_mix, comb_mix = split_res["1"]

    app = {}
    post = {}
    for flag in ("1", "0"):
        monkeypatch.setenv("DEEPINFER_MUSA_FAST_MHC", flag)
        ao = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        mhc_shim.mhc_pre_apply_mix_fwd(res, pre_mix, ao)
        po = mhc_shim.mhc_post_fwd(x_sub, res, post_mix, comb_mix.view(T, M, M))
        po_buf = torch.empty_like(res)
        assert mhc_shim.mhc_post_fwd(x_sub, res, post_mix, comb_mix.view(T, M, M), out=po_buf) is po_buf
        assert torch.equal(po.cpu(), po_buf.cpu())
        app[flag] = ao
        post[flag] = po
    assert _cos(app["1"], app["0"]) >= 0.9999
    assert _cos(post["1"], post["0"]) >= 0.9999

    # Also verify [1, T, ...] shape used by hc.py:hc_post
    res4 = res.unsqueeze(0)
    x4 = x_sub.unsqueeze(0)
    pm4 = post_mix.view(1, T, M, 1)
    cr4 = comb_mix.view(1, T, M, M)
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_MHC", "1")
    p4_fast = mhc_shim.mhc_post_fwd(x4, res4, pm4, cr4)
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_MHC", "0")
    p4_ref = mhc_shim.mhc_post_fwd(x4, res4, pm4, cr4)
    assert p4_fast.shape == res4.shape and _cos(p4_fast, p4_ref) >= 0.9999

    # mhc_sinkhorn_fwd (M in (2, 4, 8), fp32 & bf16)
    for m_dim in (2, 4, 8):
        for dt in (torch.float32, torch.bfloat16):
            sx = torch.randn((T, m_dim, m_dim), generator=g, dtype=torch.float32).to(dev)
            so = {}
            for flag in ("1", "0"):
                monkeypatch.setenv("DEEPINFER_MUSA_FAST_MHC", flag)
                out = torch.empty((T, m_dim, m_dim), dtype=dt, device=dev)
                mhc_shim.mhc_sinkhorn_fwd(sx, out, 10, 1e-6)
                so[flag] = out
            assert _cos(so["1"], so["0"]) >= (0.9999 if dt == torch.float32 else 0.9995)


# ---------------------------------------------------------------------------
# 4. bf16_mega_gate (bf16_gemv_f32 + gate_topk_post)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("T,E,K,topk,scoring,extra", [
    (1, 384, 5120, 8, "sqrtsoftplus", False),
    (4, 384, 5120, 8, "sqrtsoftplus", True),
    (512, 384, 5120, 8, "sigmoid", True),
    (4, 32, 512, 4, "sqrtsoftplus", True),
])
def test_round4_bf16_mega_gate_parity(dev, monkeypatch, T, E, K, topk, scoring, extra):
    g = torch.Generator("cpu").manual_seed(460 + T + E + topk)
    x = (torch.randn((T, K), generator=g) * 0.3).to(dev, torch.bfloat16)
    w = (torch.randn((E, K), generator=g) * 0.3).to(dev, torch.bfloat16)

    kw: dict = {
        "num_topk": topk,
        "routed_scaling_factor": 2.5,
        "ep_rank": 3,
        "scoring_func": scoring,
    }
    if extra:
        kw["bias"] = (torch.randn((E,), generator=g) * 0.1).to(dev, torch.bfloat16)
        kw["image_bias"] = (torch.randn((E,), generator=g) * 0.1).to(dev, torch.bfloat16)
        kw["image_token_mask"] = (torch.arange(T, device=dev) % 2 == 0)
        mask = torch.ones((T,), dtype=torch.bool, device=dev)
        if T > 1:
            mask[1] = False
        kw["mask"] = mask
        fr = torch.zeros((T,), dtype=torch.bool, device=dev)
        if T > 2:
            fr[2] = True
        kw["force_random"] = fr
        kw["to_physical_map"] = (torch.arange(E * 2, dtype=torch.int32, device=dev).view(E, 2) + 10)
        kw["logical_count"] = torch.full((E,), 2, dtype=torch.int32, device=dev)

    monkeypatch.delenv("DEEPINFER_MUSA_FAST_GATE", raising=False)
    out_fast = (
        torch.empty((T, topk), dtype=torch.int32, device=dev),
        torch.empty((T, topk), dtype=torch.float32, device=dev),
    )
    ret_fast = dg.bf16_mega_gate(x, w, out=out_fast, **kw)
    assert ret_fast is out_fast

    monkeypatch.setenv("DEEPINFER_MUSA_FAST_GATE", "0")
    idx_ref, w_ref = dg.bf16_mega_gate(x, w, **kw)

    assert torch.equal(out_fast[0].cpu(), idx_ref.cpu())
    assert _cos(out_fast[1], w_ref) >= 0.9999
    assert float((out_fast[1].cpu() - w_ref.cpu()).abs().max()) < 1e-2


# ---------------------------------------------------------------------------
# 5. swiglu_forward_and_per_token_cast
# ---------------------------------------------------------------------------

def _deq_fp8_32(q: torch.Tensor, sf: torch.Tensor, n: int, packed: bool) -> torch.Tensor:
    w = q.shape[1]
    ng = w // 32
    sf_rows = sf[:n] if sf.ndim == 2 else sf
    if packed:
        u8 = sf_rows.contiguous().view(torch.uint8)[..., :ng].to(torch.int32)
        scale = torch.where(u8 == 0, torch.zeros_like(u8, dtype=torch.float32), (u8 << 23).view(torch.float32))
    else:
        scale = sf_rows[..., :ng].contiguous().float()
    return (q[:n].float().view(n, ng, 32) * scale.unsqueeze(-1)).reshape(n, w)


@pytest.mark.parametrize("T", [1, 64, 512])
def test_round4_swiglu_bf16_and_tail_skip(dev, monkeypatch, T):
    D_in = 4096
    g = torch.Generator("cpu").manual_seed(470 + T)
    x = (torch.randn((T, D_in), generator=g) * 0.5).to(dev, torch.bfloat16)
    tw = (torch.rand((T,), generator=g) + 0.1).to(dev, torch.float32)
    psum = torch.tensor([16, 48, 48, 48], dtype=torch.int32, device=dev) if T == 64 else None
    active = 48 if T == 64 else T

    monkeypatch.delenv("DEEPINFER_MUSA_FAST_SWIGLU", raising=False)
    o_fast = tk_shim.swiglu_forward_and_per_token_cast(
        x, "bf16", None, psum_num_tokens_per_expert=psum, topk_weights=tw, routed_scaling_factor=1.5, clamp_value=7.0,
    )
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_SWIGLU", "0")
    o_ref = tk_shim.swiglu_forward_and_per_token_cast(
        x, "bf16", None, psum_num_tokens_per_expert=psum, topk_weights=tw, routed_scaling_factor=1.5, clamp_value=7.0,
    )
    assert o_fast.dtype == torch.bfloat16 and o_fast.shape == (T, D_in // 2)
    assert _cos(o_fast[:active], o_ref[:active]) >= 0.9999
    if T == 64:
        assert torch.all(o_fast[48:] == 0)


@pytest.mark.parametrize("T", [1, 64, 512])
@pytest.mark.parametrize("use_tma", [False, True])
@pytest.mark.parametrize("use_packed", [False, True])
def test_round4_swiglu_e4m3_cast_parity(dev, monkeypatch, T, use_tma, use_packed):
    D_in = 4096
    g = torch.Generator("cpu").manual_seed(480 + T + int(use_tma) * 2 + int(use_packed))
    x = (torch.randn((T, D_in), generator=g) * 0.5).to(dev, torch.bfloat16)
    tw = (torch.rand((T,), generator=g) + 0.1).to(dev, torch.float32)
    psum = torch.tensor([16, 48, 48, 48], dtype=torch.int32, device=dev) if T == 64 else None
    active = 48 if T == 64 else T

    monkeypatch.delenv("DEEPINFER_MUSA_FAST_SWIGLU", raising=False)
    q1, sf1 = tk_shim.swiglu_forward_and_per_token_cast(
        x, "e4m3", 32,
        psum_num_tokens_per_expert=psum,
        topk_weights=tw,
        routed_scaling_factor=1.25,
        use_tma_aligned_col_major_sf=use_tma,
        round_sf=True,
        use_packed_ue8m0=use_packed,
        clamp_value=7.0,
    )
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_SWIGLU", "0")
    q0, sf0 = tk_shim.swiglu_forward_and_per_token_cast(
        x, "e4m3", 32,
        psum_num_tokens_per_expert=psum,
        topk_weights=tw,
        routed_scaling_factor=1.25,
        use_tma_aligned_col_major_sf=use_tma,
        round_sf=True,
        use_packed_ue8m0=use_packed,
        clamp_value=7.0,
    )
    assert q1.dtype == torch.float8_e4m3fn and q1.shape == q0.shape and sf1.shape == sf0.shape
    deq1 = _deq_fp8_32(q1, sf1, active, use_packed)
    deq0 = _deq_fp8_32(q0, sf0, active, use_packed)
    assert _cos(deq1, deq0) >= 0.999
    if T == 64:
        assert torch.all(q1[48:].view(torch.uint8) == 0)


# ---------------------------------------------------------------------------
# 6. load_paged_kv_cache across all 5 KV formats
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "layout",
    [
        V41_FORMAT,
        V41_FP4_FORMAT,
        FP4_INDEX_KV_FORMAT,
        FP8_FLOAT32_SF_INDEX_KV_FORMAT,
        MXFP8_INDEX_KV_FORMAT,
    ],
    ids=["v41-fp8", "v41-fp4", "fp4-idx", "fp8-f32sf-idx", "mxfp8-idx"],
)
def test_round4_load_paged_kv_cache_all_formats(dev, monkeypatch, layout):
    nb, blk, total_k = 6, 64, 150
    cache = alloc_kv_cache(layout, nb, blk, device=dev)
    _, sp = split_kv_cache(cache, layout)
    # Populate finite non-NaN quantized bytes and valid positive scales
    sp.quantized_data.view(torch.uint8).random_(1, 100)
    if sp.sf_data is not None:
        if sp.sf_data.dtype == torch.float8_e4m3fn:
            sp.sf_data.view(torch.uint8).random_(48, 72)
        elif sp.sf_data.dtype.is_floating_point:
            sp.sf_data.uniform_(0.25, 2.0)
        else:
            sp.sf_data.view(torch.uint8).random_(124, 131)

    segs = torch.tensor(
        [
            [2, 0, 64, 0],
            [-1, 0, 22, 64],
            [4, 10, 64, 86],
            [1, 0, 10, 140],
        ],
        dtype=torch.int32,
        device=dev,
    )

    monkeypatch.delenv("DEEPINFER_MUSA_FAST_LOAD_KV", raising=False)
    res_fast = load_paged_kv_cache(cache, segs, total_k, layout=layout)
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_LOAD_KV", "0")
    res_slow = load_paged_kv_cache(cache, segs, total_k, layout=layout)
    res_ref = load_paged_kv_cache_ref(cache, segs, total_k, layout=layout)

    if res_fast.bf16_data is not None:
        assert torch.all(res_fast.bf16_data[64:86] == 0)
        assert _cos(res_fast.bf16_data, res_slow.bf16_data) >= 0.9999
        assert _cos(res_fast.bf16_data, res_ref.bf16_data) >= 0.9999
        assert torch.allclose(res_fast.bf16_data.cpu().float(), res_ref.bf16_data.cpu().float(), atol=1e-2, rtol=1e-2)
    else:
        assert torch.all(res_fast.quantized_data.view(torch.uint8)[64:86] == 0)
        assert torch.equal(res_fast.quantized_data.view(torch.uint8), res_slow.quantized_data.view(torch.uint8))
        assert torch.equal(res_fast.sf_data.view(torch.uint8), res_slow.sf_data.view(torch.uint8))
        assert torch.equal(res_fast.quantized_data.view(torch.uint8), res_ref.quantized_data.view(torch.uint8))


# ---------------------------------------------------------------------------
# 7. EP Zero-Sync .view_as() safety + EP combine scatter/finalize kernels
# ---------------------------------------------------------------------------

def _ep2_zero_sync_worker(rank: int, out_path: str, port: int) -> None:
    import torch.distributed as dist

    os.environ["DEEPINFER_MUSA_EP_ZERO_SYNC"] = "1"
    torch.musa.set_device(rank)
    dist.init_process_group("mccl", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}")
    try:
        d = torch.device("musa", rank)
        T, TOPK, E, H = 4, 4, 8, 64  # world=2 -> n_slots = 32 <= 256
        g1 = torch.Generator("cpu").manual_seed(500 + rank)
        x1 = (torch.randn((T, H), generator=g1) * 0.5).to(d, torch.bfloat16)
        w1 = torch.rand((T, TOPK), generator=g1, dtype=torch.float32).to(d)
        idx1 = torch.tensor(
            [[0, 4, 1, 5], [2, 6, 0, 7], [1, 5, 3, 6], [0, 2, 4, 7]],
            dtype=torch.int64,
            device=d,
        )
        bias1 = (torch.randn((T, H), generator=g1) * 0.25).to(d, torch.bfloat16)
        buf = dep.EPBuffer(group=dist.group.WORLD, num_max_tokens_per_rank=T, hidden=H, num_topk=TOPK, num_experts=E)

        h_zs, _oi, ow_zs, handle_zs = buf.dispatch(
            x=x1, topk_idx=idx1, topk_weights=w1, num_experts=E, do_expand=True, do_cpu_sync=False,
        ).current_stream_wait()
        h_sync, _oi_s, ow_sync, handle_sync = buf.dispatch(
            x=x1, topk_idx=idx1, topk_weights=w1, num_experts=E, do_expand=True, do_cpu_sync=True,
        ).current_stream_wait()

        tot = int(handle_sync.psum_num_recv_tokens_per_expert[-1].item())
        assert int(handle_zs.psum_num_recv_tokens_per_expert[-1].item()) == tot
        assert h_zs.shape == (2 * T * TOPK, H)
        assert torch.equal(h_zs[:tot].cpu(), h_sync.cpu())
        assert torch.equal(ow_zs[:tot].cpu(), ow_sync.cpu())
        if tot < 2 * T * TOPK:
            assert torch.all(handle_zs.mine_tok[tot:].cpu() == -1)

        out1, _ = buf.combine(h_zs, handle_zs, bias=bias1).current_stream_wait()

        # Simulate mlp.py:433-435 releasing views without corrupting internal _scratch
        h_zs.data = torch.Tensor()
        ow_zs.data = torch.Tensor()

        x2 = x1 + 3.0
        h2_zs, _oi2, ow2_zs, handle2_zs = buf.dispatch(
            x=x2, topk_idx=idx1, topk_weights=w1, num_experts=E, do_expand=True, do_cpu_sync=False,
        ).current_stream_wait()
        out2, _ = buf.combine(h2_zs, handle2_zs, bias=None).current_stream_wait()

        torch.musa.synchronize(d)
        ref1 = x1.float() * float(TOPK) + bias1.float()
        ref2 = x2.float() * float(TOPK)
        np.savez(
            out_path.replace(".npz", f".{rank}.npz"),
            out1=out1.cpu().float().numpy(),
            ref1=ref1.cpu().numpy(),
            out2=out2.cpu().float().numpy(),
            ref2=ref2.cpu().numpy(),
            match_prefix=np.array([int(torch.equal(h2_zs[:tot].cpu(), (h_sync + 3.0).to(torch.bfloat16).cpu()))]),
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_round4_ep_zero_sync_view_protection(tmp_path):
    if torch.musa.device_count() < 2:
        pytest.skip("requires >= 2 MUSA devices")
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "ep2_zs.npz")
    mp.spawn(_ep2_zero_sync_worker, args=(out, port), nprocs=2, join=True)
    for r in range(2):
        d = np.load(out.replace(".npz", f".{r}.npz"))
        assert int(d["match_prefix"][0]) == 1
        assert _cos(torch.from_numpy(d["out1"]), torch.from_numpy(d["ref1"])) >= 0.9995
        assert _cos(torch.from_numpy(d["out2"]), torch.from_numpy(d["ref2"])) >= 0.9995


def test_round4_ep_combine_scatter_and_finalize_kernels(dev):
    g = torch.Generator("cpu").manual_seed(510)

    # Small path up to N_tok <= 64 (test N_tok=32 with -1 tail rows)
    N_tok_s, H_s, n_rows_s = 32, 256, 80
    x_s = (torch.randn((n_rows_s, H_s), generator=g) * 0.5).to(dev, torch.bfloat16)
    mt_s = torch.randint(0, N_tok_s, (n_rows_s,), generator=g, dtype=torch.int64).to(dev)
    mt_s[48:] = -1
    partial_s = torch.empty((N_tok_s, H_s), dtype=torch.float32, device=dev)
    assert mp31_gemm_musa.ep_combine_scatter_add_f32_musa(x_s, mt_s, partial_s)
    ref_s = torch.zeros((N_tok_s, H_s), dtype=torch.float32, device=dev)
    ref_s.index_add_(0, mt_s[:48], x_s[:48].float())
    assert torch.allclose(partial_s.cpu(), ref_s.cpu(), atol=1e-4, rtol=1e-4)

    # Large Prefill BF16 scatter + BF16 finalize path
    N_tok_l, H_l, n_rows_l = 256, 2048, 600
    x_l = (torch.randn((n_rows_l, H_l), generator=g) * 0.3).to(dev, torch.bfloat16)
    mt_l = torch.randint(0, N_tok_l, (n_rows_l,), generator=g, dtype=torch.int64).to(dev)
    mt_l[500:] = -1
    pf32 = torch.empty((N_tok_l, H_l), dtype=torch.float32, device=dev)
    pbf16 = torch.empty((N_tok_l, H_l), dtype=torch.bfloat16, device=dev)
    assert mp31_gemm_musa.ep_combine_scatter_add_bf16_large_musa(x_l, mt_l, pf32, pbf16)

    ref_l = torch.zeros((N_tok_l, H_l), dtype=torch.float32, device=dev)
    ref_l.index_add_(0, mt_l[:500], x_l[:500].float())
    assert _cos(pbf16, ref_l) >= 0.9995

    # Finalize from BF16 with bias and without bias
    n_slice = 64
    bias = (torch.randn((n_slice, H_l), generator=g) * 0.25).to(dev, torch.bfloat16)
    out_b = torch.empty((n_slice, H_l), dtype=torch.bfloat16, device=dev)
    out_nb = torch.empty((n_slice, H_l), dtype=torch.bfloat16, device=dev)
    assert mp31_gemm_musa.ep_combine_finalize_bf16_musa(pbf16[:n_slice], bias, out_b)
    assert mp31_gemm_musa.ep_combine_finalize_bf16_musa(pbf16[:n_slice], None, out_nb)
    assert _cos(out_b, ref_l[:n_slice] + bias.float()) >= 0.9995
    assert torch.equal(out_nb.cpu(), pbf16[:n_slice].cpu())
