# SPDX-License-Identifier: Apache-2.0
"""T11a: tile_kernels MUSA shim parity tests vs real pkg helpers and PyTorch references."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.musa_ops.shims import tile_kernels_shim as tk  # noqa: E402
from tile_kernels.quant import common as qcommon  # noqa: E402
from tile_kernels.torch.cast import cast as ref_cast, cast_back as ref_cast_back  # noqa: E402
from tile_kernels.torch.rope import rotary_embedding_ref as ref_rope  # noqa: E402
from tile_kernels.torch.swiglu import swiglu_forward as ref_swiglu  # noqa: E402
from tile_kernels.torch.topk import moe_topk_gate_forward as ref_topk  # noqa: E402


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.cpu().float().reshape(-1), b.cpu().float().reshape(-1), dim=0).item()


@pytest.fixture(scope="module")
def dev():
    if not torch.musa.is_available():
        pytest.skip("torch.musa not available")
    torch.musa.set_device(0)
    return torch.device("musa", torch.musa.current_device())


@pytest.mark.parametrize("fmt", ["e4m3", "e2m1"])
@pytest.mark.parametrize("tma", [False, True])
def test_per_token_cast_parity_and_sf_layout(dev, fmt, tma):
    M, K, G = 6, 256, 32
    outs = []
    cfg = qcommon.get_cast_output_config(fmt, (1, G), use_tma_aligned_col_major_sf=tma, round_sf=True, use_packed_ue8m0=True)
    exp_raw_shape = qcommon.get_sf_shape((M, K), cfg)
    for seed in (1, 2):
        x = (torch.randn(M, K, generator=torch.Generator().manual_seed(seed)) * (seed * 3.0)).to(dev, torch.bfloat16)
        q, sf = tk.per_token_cast(x, fmt, G, use_tma_aligned_col_major_sf=tma, round_sf=True, use_packed_ue8m0=True)
        rq, rsf = ref_cast(x, fmt, (1, G), use_tma_aligned_col_major_sf=tma, round_sf=True, use_packed_ue8m0=True)
        assert q.shape == rq.shape and q.dtype == rq.dtype and torch.equal(q.cpu().view(torch.uint8), rq.cpu().view(torch.uint8))
        assert sf.shape == rsf.shape and sf.stride() == rsf.stride() and sf.dtype == rsf.dtype == torch.int32
        assert torch.equal(sf.cpu(), rsf.cpu())
        exp_sf = qcommon.cast_epilogue(torch.empty(exp_raw_shape, dtype=cfg.sf_torch_dtype, device=dev), cfg)
        assert sf.shape == exp_sf.shape
        dq = ref_cast_back((q, sf.contiguous() if tma else sf), "fp32", (1, G))
        assert _cos(dq, x) >= (0.98 if fmt == "e2m1" else 0.9995)
        outs.append(q.clone())
    assert not torch.equal(outs[0].cpu().view(torch.uint8), outs[1].cpu().view(torch.uint8))
    if fmt == "e4m3" and not tma:
        q4, sf4 = tk.per_token_cast((outs[-1], sf), "e2m1", G, x_block_size=(32, 32), round_sf=True, use_packed_ue8m0=True)
        rq4, rsf4 = ref_cast((outs[-1], sf), "e2m1", (1, G), x_block_size=(32, 32), round_sf=True, use_packed_ue8m0=True)
        assert torch.equal(q4.cpu().view(torch.uint8), rq4.cpu().view(torch.uint8)) and torch.equal(sf4.cpu(), rsf4.cpu())


def test_per_token_cast_out_strided_sf(dev):
    M, K, G = 6, 256, 32
    x = torch.randn(M, K, generator=torch.Generator().manual_seed(7)).to(dev, torch.bfloat16)
    ref_q, ref_sf = tk.per_token_cast(x, "e4m3", G, use_tma_aligned_col_major_sf=True, round_sf=True, use_packed_ue8m0=True)
    backing = torch.full((2, 8), -1, dtype=torch.int32, device=dev)
    out_sf = backing[:, :M].T
    out_x = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
    assert out_sf.shape == (M, 2) and out_sf.stride() == (1, 8) and not out_sf.is_contiguous()
    ox, osf = tk.per_token_cast(x, "e4m3", G, use_tma_aligned_col_major_sf=True, round_sf=True, use_packed_ue8m0=True, out=(out_x, out_sf))
    assert ox is out_x and osf is out_sf
    assert torch.equal(ox.cpu().view(torch.uint8), ref_q.cpu().view(torch.uint8))
    assert torch.equal(osf.cpu(), ref_sf.cpu()) and (backing[:, M:].cpu() == -1).all()


def test_swiglu_forward_and_per_token_cast_inter128(dev):
    M, inter, G = 6, 128, 32
    x = torch.randn(M, inter * 2, generator=torch.Generator().manual_seed(11)).to(dev, torch.bfloat16) * 2.0
    w = torch.rand(M, generator=torch.Generator().manual_seed(12), device="cpu").to(dev)
    psum = torch.tensor([M], dtype=torch.int32, device=dev)
    cnt_shim, cnt_ref = torch.zeros(4, dtype=torch.int64, device=dev), torch.zeros(4, dtype=torch.int64, device=dev)
    q, sf = tk.swiglu_forward_and_per_token_cast(
        x, "e4m3", G, psum_num_tokens_per_expert=psum, topk_weights=w, routed_scaling_factor=2.0,
        use_tma_aligned_col_major_sf=True, round_sf=True, use_packed_ue8m0=True, clamp_value=2.0, clamped_count=cnt_shim,
    )
    cfg = qcommon.get_cast_output_config("e4m3", (1, G), use_tma_aligned_col_major_sf=True, round_sf=True, use_packed_ue8m0=True)
    raw_shape = qcommon.get_sf_shape((M, inter), cfg)
    assert raw_shape == (1, 24) and sf.shape == (M, 1) and sf.stride() == (1, 8)
    ref_sw = ref_swiglu(x, psum, w, 2.0, 2.0, cnt_ref)
    rq, rsf = ref_cast(ref_sw, "e4m3", (1, G), use_tma_aligned_col_major_sf=True, round_sf=True, use_packed_ue8m0=True)
    assert torch.equal(cnt_shim.cpu(), cnt_ref.cpu())
    assert torch.equal(q.cpu().view(torch.uint8), rq.cpu().view(torch.uint8)) and torch.equal(sf.cpu(), rsf.cpu())
    bf = tk.swiglu_forward_and_per_token_cast(x, "bf16", None, clamp_value=2.0)
    assert bf.dtype == torch.bfloat16 and _cos(bf, ref_swiglu(x, clamp_value=2.0)) >= 0.9999


def test_moe_topk_gate_shared_tail_and_routing(dev):
    T, E, K = 16, 64, 4
    g = torch.Generator().manual_seed(5)
    logits = torch.randn(T, E, generator=g).to(dev)
    logits[0, :4] = 1.0  # tie
    bias = torch.randn(E, generator=g).to(dev) * 0.05
    img_bias = torch.randn(E, generator=g).to(dev) * 0.05
    img_mask = torch.arange(T, device=dev) % 2 == 0
    mask = torch.ones(T, dtype=torch.bool, device=dev); mask[[0, 4]] = False
    for n_sh in (0, 1, 2):
        sc_shim = torch.empty_like(logits)
        idx, w = tk.moe_topk_gate(logits, K, n_sh > 0, n_sh, 2.5, 0, "sqrtsoftplus", mask=mask, bias=bias, image_bias=img_bias, image_token_mask=img_mask, scores=sc_shim)
        ri, rw = ref_topk(logits, K, n_sh > 0, n_sh, 2.5, 0, "sqrtsoftplus", mask=mask, bias=bias, image_bias=img_bias, image_token_mask=img_mask)
        assert idx.dtype == torch.int64 and w.dtype == torch.float32 and idx.shape == (T, K + n_sh)
        assert torch.equal(idx.cpu(), ri.cpu()) and torch.allclose(w.cpu(), rw.cpu(), atol=1e-6)
        assert torch.allclose(sc_shim[mask].cpu(), torch.nn.functional.softplus(logits[mask]).sqrt().cpu(), atol=1e-6)
        assert (idx[[0, 4]].cpu() == -1).all() and (w[[0, 4]].cpu() == 0).all()
        if n_sh > 0:
            assert (idx[1, K:].cpu() == torch.arange(E, E + n_sh)).all() and (w[1, K:].cpu() == 1.0).all()
    n_log = E + 2
    tmap = torch.arange(n_log * 2, dtype=torch.int32, device=dev).view(n_log, 2)
    lcnt = torch.full((n_log,), 2, dtype=torch.int32, device=dev)
    out = (torch.empty((T, K + 2), dtype=torch.int64, device=dev), torch.empty((T, K + 2), dtype=torch.float32, device=dev))
    mi, mw = tk.moe_topk_gate(logits, K, True, 2, 1.5, 1, "sqrtsoftplus", to_physical_map=tmap, logical_count=lcnt, out=out)
    rmi, rmw = ref_topk(logits, K, True, 2, 1.5, 1, "sqrtsoftplus", to_physical_map=tmap, logical_count=lcnt)
    assert mi is out[0] and mw is out[1] and torch.equal(mi.cpu(), rmi.cpu()) and torch.allclose(mw.cpu(), rmw.cpu(), atol=1e-6)
    i_all, w_all = tk.moe_topk_gate(logits, E, False, 0, 1.0)
    assert sorted(i_all[0].cpu().tolist()) == list(range(E)) and torch.allclose(w_all.sum(-1).cpu(), torch.ones(T))


def test_apply_rotary_inplace_slices(dev):
    Tn, B, S, Hq, D = 7, 2, 5, 4, 64
    inv = 1.0 / (10000.0 ** (torch.arange(0, D, 2, dtype=torch.float32, device=dev) / D))
    fr = torch.outer(torch.arange(64, dtype=torch.float32, device=dev), inv)
    cache = torch.cat((fr.cos(), fr.sin()), dim=-1)
    pos3 = torch.tensor([0, 3, 5, 9, 12, 31, 63], dtype=torch.int64, device=dev)
    q0 = torch.randn(Tn, Hq, D, generator=torch.Generator().manual_seed(8)).to(dev, torch.bfloat16)
    k0 = torch.randn(Tn, 1, D, generator=torch.Generator().manual_seed(9)).to(dev, torch.bfloat16)
    for interleaved in (False, True):
        for conjugate in (False, True):
            buf = torch.cat((q0, k0.expand(Tn, Hq, D)), dim=1).clone()
            q, k = buf[:, :Hq], buf[:, Hq : Hq + 1]
            assert not q.is_contiguous() and q.stride(-1) == 1
            tk.apply_rotary(q, cache, k, positions=pos3, interleaved=interleaved, conjugate=conjugate)
            rq = ref_rope(q0.float(), cache[:, : D // 2], cache[:, D // 2 :], pos3, 0, interleaved, conjugate).bfloat16()
            rk = ref_rope(k0.float(), cache[:, : D // 2], cache[:, D // 2 :], pos3, 0, interleaved, conjugate).bfloat16()
            assert _cos(q, rq) >= 0.9999 and _cos(k, rk) >= 0.9999 and torch.equal(buf[:, :Hq].cpu(), q.cpu())
    q4 = torch.randn(B, S, Hq, D, dtype=torch.bfloat16, device=dev)
    q4_ref = ref_rope(q4.float(), cache[:, : D // 2], cache[:, D // 2 :], None, 3, False, True).bfloat16()
    tk.apply_rotary(q4, cache, None, positions=None, interleaved=False, conjugate=True, seqlen_offset=3)
    assert _cos(q4, q4_ref) >= 0.9999


def test_config_stubs_and_force_override():
    assert tk.is_ascend() is False and tk.get_device_num_sms() > 0
    tk.set_num_sms(64); tk.set_pdl(True); tk.set_token_alignment(256); tk.use_deterministic_algorithms(True)
    assert (tk.get_num_sms(), tk.get_pdl(), tk.get_token_alignment(), tk.get_deterministic_algorithms()) == (64, True, 256, True)
    tk.reset_runtime_config()
    assert tk.get_token_alignment() == 128 and tk.get_pdl() is False
    assert tk.register({}, force=False) is None
    reg = {}
    root = tk.register(reg, force=True)
    assert reg["tile_kernels"] is root and root.quant.__file__ == tk.__file__
    assert root.quant.per_token_cast is tk.per_token_cast and root.moe.moe_topk_gate is tk.moe_topk_gate
    assert root.transform.apply_rotary is tk.apply_rotary and root.config.get_device_num_sms is tk.get_device_num_sms


@pytest.mark.parametrize("ns,ks,t_sf1", [(8, 8, False), (5, 7, True)])
def test_batched_transpose_weight_sf_exact_codes(dev, ns, ks, t_sf1):
    codes = torch.tensor([0, 1, 114, 115, 117, 127, 137], dtype=torch.int64, device=dev)
    idx = (torch.arange(ns * ks, device=dev) % codes.numel()).reshape(ns, ks)
    src_u8 = codes[idx].to(torch.uint8)
    # Build exact IEEE-754 power-of-two fp32 scale values: 0->subnormal? Wait: _ue8m0_to_fp32(u8=0)=2^-127.
    from deepinfer.musa_ops.shims.deep_gemm_shim import ue8m0_lut

    wf = ue8m0_lut(dev)[src_u8.long()]
    [(sf0, sf1)] = tk.batched_transpose_weight_sf([wf], 32, [t_sf1], [None])
    sf0_u8 = sf0.contiguous().view(torch.uint8).cpu()[:, :ks]
    assert torch.equal(sf0_u8, src_u8.cpu())
    sf1_u8 = (sf1.contiguous() if not sf1.is_contiguous() else sf1).view(torch.uint8).cpu()
    if t_sf1:
        assert sf1_u8.shape[0] == ks
        assert torch.equal(sf1_u8[:, :ns], src_u8.cpu().T)
    else:
        assert sf1_u8.shape[0] == ks
        assert torch.equal(sf1_u8[:, :ns], src_u8.cpu().T)
