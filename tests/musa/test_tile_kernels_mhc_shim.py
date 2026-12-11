# SPDX-License-Identifier: Apache-2.0
"""T11b: tile_kernels.{mhc,engram} MUSA shim parity & force-override tests."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.musa_ops.shims import tile_kernels_mhc_shim as mhc_shim  # noqa: E402
from deepinfer.musa_ops.shims import tile_kernels_shim as tk_shim  # noqa: E402
from tile_kernels.torch import engram as ref_engram  # noqa: E402
from tile_kernels.torch import mhc as ref_mhc  # noqa: E402


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.cpu().float().reshape(-1), b.cpu().float().reshape(-1), dim=0).item()


@pytest.fixture(scope="module")
def dev():
    if not torch.musa.is_available():
        pytest.skip("torch.musa not available")
    torch.musa.set_device(0)
    return torch.device("musa", torch.musa.current_device())


def test_mhc_expand_head_apply_split_sinkhorn_post(dev):
    B, T, M, H, M3 = 2, 4, 4, 64, 4 * 2 + 4 * 4
    hist: dict[str, list[torch.Tensor]] = {k: [] for k in ("exp", "head", "pre", "post", "comb", "sink", "app", "pf")}
    for seed in (1, 2):
        g = torch.Generator().manual_seed(seed)
        hid = (torch.randn(B, T, H, generator=g) * seed).to(dev, torch.bfloat16)
        out_exp = torch.empty((B, T, M, H), dtype=torch.bfloat16, device=dev)
        mhc_shim.expand_to_mhc_fwd(hid.flatten(0, -2), out_exp.flatten(0, -3))
        assert torch.equal(out_exp.cpu(), ref_mhc.expand_to_mhc_ref(hid, M).cpu())
        hist["exp"].append(out_exp.clone())
        hm_in, hscale, hbase = torch.randn(B, T, M, generator=g).to(dev) * seed, torch.randn(1, generator=g).to(dev), torch.randn(M, generator=g).to(dev)
        hm_out = torch.empty_like(hm_in)
        mhc_shim.mhc_head_compute_mix_fwd(hm_in.view(-1, M), hscale, hbase, hm_out.view(-1, M), 1e-4)
        ref_hm = ref_mhc.mhc_head_compute_mix_ref(hm_in, hscale, hbase, 1e-4)
        assert _cos(hm_out, ref_hm) >= 0.9995 and torch.allclose(hm_out.cpu(), ref_hm.cpu(), atol=1e-5)
        hist["head"].append(hm_out.clone())
        mixes, sc, bs = torch.randn(B, T, M3, generator=g).to(dev) * seed, torch.randn(3, generator=g).to(dev), torch.randn(M3, generator=g).to(dev)
        pre_o, post_o, comb_o = torch.empty(B * T, M, device=dev), torch.empty(B * T, M, device=dev), torch.empty(B * T, M * M, device=dev)
        mhc_shim.mhc_pre_split_mixes_fwd(mixes.view(-1, M3), sc, bs, pre_o, post_o, comb_o, 2.0, 1e-4)
        rp, rpo, rc = ref_mhc.mhc_pre_split_mixes_ref(mixes, sc, bs, M, 2.0, 1e-4)
        assert _cos(pre_o.view_as(rp), rp) >= 0.9995 and _cos(post_o.view_as(rpo), rpo) >= 0.9995 and _cos(comb_o.view_as(rc), rc) >= 0.9995
        hist["pre"].append(pre_o.clone()); hist["post"].append(post_o.clone()); hist["comb"].append(comb_o.clone())
        sink_o = torch.empty(B * T, M, M, device=dev)
        mhc_shim.mhc_sinkhorn_fwd(comb_o.view(-1, M, M), sink_o, 10, 1e-6)
        rsink = ref_mhc.sinkhorn_normalize_ref(rc, 10, 1e-6)
        assert _cos(sink_o.view_as(rsink), rsink) >= 0.9995
        hist["sink"].append(sink_o.clone())
        app_o = torch.empty((B, T, H), dtype=torch.bfloat16, device=dev)
        mhc_shim.mhc_pre_apply_mix_fwd(out_exp.view(-1, M, H), pre_o, app_o.view(-1, H))
        assert _cos(app_o, ref_mhc.mhc_pre_apply_mix_ref(out_exp, rp)) >= 0.9995
        hist["app"].append(app_o.clone())
        x_sub = (torch.randn(B, T, H, generator=g) * seed).to(dev, torch.bfloat16)
        pf_o, pf_buf = mhc_shim.mhc_post_fwd(x_sub, out_exp, rpo, rsink), torch.empty_like(out_exp)
        assert mhc_shim.mhc_post_fwd(x_sub, out_exp, rpo, rsink, out=pf_buf) is pf_buf and torch.equal(pf_o.cpu(), pf_buf.cpu())
        assert _cos(pf_o, ref_mhc.mhc_post_ref(x_sub, out_exp, rpo, rsink)) >= 0.9995
        hist["pf"].append(pf_o.clone())
    assert all(not torch.equal(v[0].cpu(), v[1].cpu()) for v in hist.values())


def test_mhc_norm_fn_and_big_fuse(dev):
    B, T, M, H, splits, M3 = 1, 4, 4, 64, 4, 4 * 2 + 4 * 4
    hist: dict[str, list[torch.Tensor]] = {k: [] for k in ("merge", "red", "fp", "fc", "fi")}
    for seed in (3, 4):
        g = torch.Generator().manual_seed(seed)
        res = (torch.randn(B, T, M, H, generator=g) * seed).to(dev, torch.bfloat16)
        fn, nw = torch.randn(M3, M * H, generator=g).to(dev), torch.randn(M * H, generator=g).to(dev)
        merged = torch.empty_like(fn)
        mhc_shim.mhc_fn_normw_merge_fwd(fn, nw, merged)
        assert _cos(merged, fn * nw.unsqueeze(0)) >= 0.9999
        hist["merge"].append(merged.clone())
        part_m, part_s = ref_mhc.mhc_pre_norm_fn_partials_ref(res, merged, splits)
        out_m, out_s, out_norm = torch.empty_like(part_m[0]), torch.empty_like(part_s[0]), torch.empty(B * T, M3, device=dev)
        mhc_shim.mhc_reduce_partials_and_rmsnorm_fwd(part_m, part_s, out_m, out_s, out_norm, M * H, 1e-6, splits)
        ref_norm = ref_mhc.mhc_pre_norm_fn_ref(res, fn, nw, 1e-6)
        assert _cos(out_norm.view_as(ref_norm), ref_norm) >= 0.9995
        hist["red"].append(out_norm.clone())
        sc, bs = torch.randn(3, generator=g).to(dev), torch.randn(M3, generator=g).to(dev)
        r_pre, r_post, r_comb = ref_mhc.mhc_pre_split_mixes_ref(ref_norm, sc, bs, M, 2.0, 1e-4)
        r_sink, r_in = ref_mhc.sinkhorn_normalize_ref(r_comb, 10, 1e-6), ref_mhc.mhc_pre_apply_mix_ref(res, r_pre)
        f_post, f_comb, f_in = torch.empty(B * T, M, device=dev), torch.empty(B * T, M * M, device=dev), torch.empty(B * T, H, dtype=torch.bfloat16, device=dev)
        mhc_shim.mhc_pre_big_fuse_fwd(
            part_m.view(splits, B * T, M3), part_s.view(splits, B * T), sc, bs, res.view(-1, M, H),
            f_post, f_comb, f_in, 1e-6, 1e-4, 1e-6, 2.0, 10, n_splits=splits,
        )
        assert _cos(f_post.view_as(r_post), r_post) >= 0.9995 and _cos(f_comb.view_as(r_sink), r_sink) >= 0.9995 and _cos(f_in.view_as(r_in), r_in) >= 0.9995
        hist["fp"].append(f_post.clone()); hist["fc"].append(f_comb.clone()); hist["fi"].append(f_in.clone())
    assert all(not torch.equal(v[0].cpu(), v[1].cpu()) for v in hist.values())


def test_engram_fused_weight_gate_and_hash(dev):
    T, M, D, max_ng, L, K = 6, 4, 64, 3, 2, 4
    w_outs, g_outs, h_outs = [], [], []
    for seed in (5, 6):
        g = torch.Generator().manual_seed(seed)
        wh, we = (torch.randn(M, D, generator=g) * seed).to(dev, torch.bfloat16), torch.randn(M, D, generator=g).to(dev, torch.bfloat16)
        wf = mhc_shim.fused_weight(wh, we)
        assert wf.dtype == torch.float32 and wf.shape == (M, D) and torch.allclose(wf.cpu(), (wh.float() * we.float()).cpu(), atol=1e-6)
        w_outs.append(wf.clone())
        h0, kv = (torch.randn(T, M, D, generator=g) * seed).to(dev, torch.bfloat16), torch.randn(T, M + 1, D, generator=g).to(dev, torch.bfloat16)
        masks = [None, torch.ones(T, dtype=torch.bool, device=dev), torch.zeros(T, dtype=torch.bool, device=dev), torch.tensor([i % 2 == 0 for i in range(T)], device=dev)]
        for mask in masks:
            h_in = h0.clone()
            out, d, gs, rx, rk = mhc_shim.engram_gate_fwd(h_in, kv, wf, 1e-6, 1e-6, save_for_backward=False, image_token_mask=mask, inplace=True)
            assert out is h_in and (d, gs, rx, rk) == (None, None, None, None)
            assert _cos(out, ref_engram.engram_gate_ref(h0, kv, wh, we, 1e-6, 1e-6, save_for_backward=False, image_token_mask=mask)) >= 0.9995
            if mask is not None and mask.any():
                assert torch.equal(out[mask].cpu(), h0[mask].cpu())
        g_outs.append(out.clone())
        res5 = mhc_shim.engram_gate_fwd(h0, kv, wf, 1e-6, 1e-6, save_for_backward=True, image_token_mask=None, inplace=False)
        ref5 = ref_engram.engram_gate_ref(h0, kv, wh, we, 1e-6, 1e-6, save_for_backward=True, image_token_mask=None)
        assert all(_cos(a, b) >= 0.9995 for a, b in zip(res5, ref5, strict=True))
        with pytest.raises(AssertionError):
            mhc_shim.engram_gate_fwd(h0, kv, wf, 1e-6, 1e-6, save_for_backward=True, inplace=True)
        ng = torch.randint(0, 500, (T, max_ng), generator=g, dtype=torch.int32).to(dev)
        mult = (torch.randint(1, 10000, (L, max_ng), generator=g, dtype=torch.int64) * 2 + 1).to(dev)
        vs = torch.randint(17, 97, (L, max_ng - 1, K), generator=g, dtype=torch.int32).to(dev)
        offs, mm = ref_engram.make_offsets(vs), masks[-1]
        h_out = mhc_shim.engram_hash(ng, mult, vs, offs, mm)
        assert torch.equal(h_out.cpu(), ref_engram.engram_hash_ref(ng, mult, vs, offs, mm).cpu()) and (h_out[:, mm, :].cpu() == -1).all()
        assert torch.equal(mhc_shim.engram_hash(ng, mult, vs, offs).cpu(), ref_engram.engram_hash_ref(ng, mult, vs, offs).cpu())
        h_outs.append(h_out.clone())
    assert not torch.equal(w_outs[0].cpu(), w_outs[1].cpu()) and not torch.equal(g_outs[0].cpu(), g_outs[1].cpu()) and not torch.equal(h_outs[0].cpu(), h_outs[1].cpu())


def test_platform_1xE_gather_regression(dev):
    N, E = 16, 64
    g = torch.Generator().manual_seed(9)
    idx_1e, row_idx = torch.randint(0, E, (1, E), generator=g, dtype=torch.int64).to(dev), torch.randint(0, E, (N,), generator=g, dtype=torch.int64).to(dev)
    src_1e, src_ne = torch.randn(1, E, generator=g).to(dev), torch.randn(N, E, generator=g).to(dev)
    assert torch.equal(torch.gather(src_1e.expand(N, E), 1, row_idx.unsqueeze(1)).cpu(), torch.gather(src_1e.cpu().expand(N, E), 1, row_idx.cpu().unsqueeze(1)))
    assert torch.equal(torch.gather(src_ne, 1, idx_1e.expand(N, E)).cpu(), torch.gather(src_ne.cpu(), 1, idx_1e.cpu().expand(N, E)))


def test_register_force_override_and_coexistence():
    assert mhc_shim.register({}, force=False) is None
    reg: dict = {}
    tk_shim.register(reg, force=True)
    root = mhc_shim.register(reg, force=True)
    assert reg["tile_kernels.mhc"] is root.mhc and reg["tile_kernels.engram"] is root.engram
    assert root.quant.__file__ == tk_shim.__file__ and root.config.__file__ == tk_shim.__file__
    import tile_kernels.engram as te
    import tile_kernels.mhc as tm
    from tile_kernels.mhc.expand_kernel import expand_to_mhc_fwd
    from tile_kernels.mhc.pre_big_fuse_kernel import mhc_pre_big_fuse_fwd
    assert tm.__file__ == mhc_shim.__file__ and te.__file__ == mhc_shim.__file__
    assert expand_to_mhc_fwd is mhc_shim.expand_to_mhc_fwd and mhc_pre_big_fuse_fwd is mhc_shim.mhc_pre_big_fuse_fwd
    assert te.fused_weight is mhc_shim.fused_weight and te.engram_gate_fwd is mhc_shim.engram_gate_fwd and te.engram_hash is mhc_shim.engram_hash
