# SPDX-License-Identifier: Apache-2.0
"""T10b: flash_mla MUSA reference shim unit & boundary tests (GPU 1..7)."""
from __future__ import annotations

from collections import defaultdict
import os
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.musa_ops.shims import flash_mla_shim as fm  # noqa: E402


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.cpu().float().reshape(-1), b.cpu().float().reshape(-1), dim=0).item()


def _ref_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, valid: torch.Tensor, scale: float, sink: torch.Tensor | None = None):
    N, H_q, _ = q.shape
    ke = k.transpose(1, 2).repeat_interleave(H_q // k.shape[2], dim=1).float()
    ve = v.transpose(1, 2).repeat_interleave(H_q // k.shape[2], dim=1).float()
    logits = (torch.matmul(q.float().unsqueeze(2), ke.transpose(-1, -2)).squeeze(2) * scale).masked_fill(
        ~(valid if valid.ndim == 3 else valid.unsqueeze(1).expand(N, H_q, -1)), float("-inf")
    )
    if sink is not None:
        all_l = torch.cat([logits, sink.float().view(1, H_q, 1).expand(N, H_q, 1)], dim=-1)
        m = all_l.max(dim=-1, keepdim=True).values
        ex = torch.exp(all_l - m)
        denom = ex.sum(dim=-1, keepdim=True)
        return torch.matmul((ex[..., :-1] / denom).unsqueeze(2), ve).squeeze(2), m.squeeze(-1) + torch.log(denom.squeeze(-1))
    m = logits.max(dim=-1, keepdim=True).values
    empty = torch.isinf(m)
    ex = torch.where(torch.isinf(logits), torch.zeros_like(logits), torch.exp(logits - torch.where(empty, torch.zeros_like(m), m)))
    denom = ex.sum(dim=-1, keepdim=True)
    out = torch.where(empty, torch.zeros_like(q[..., : v.shape[-1]].float()), torch.matmul((ex / denom.clamp_min(1e-30)).unsqueeze(2), ve).squeeze(2))
    lse = torch.where(empty.squeeze(-1), torch.full((N, H_q), float("-inf"), device=q.device), m.squeeze(-1) + torch.log(denom.squeeze(-1).clamp_min(1e-30)))
    return out, lse


def _make_v41_fp8_cache(vals: torch.Tensor, block_size: int, dev: torch.device):
    num_blocks, D = vals.shape[0] // block_size, vals.shape[-1]
    bpt = D + D // 32
    stride = ((block_size * bpt + 31) // 32) * 32
    cache = torch.full((num_blocks, stride), 0x5A, dtype=torch.uint8, device=dev).as_strided((num_blocks, block_size, 1, bpt), (stride, bpt, bpt, 1))
    xf = vals.float().view(num_blocks, block_size, 1, D // 32, 32)
    exp = torch.ceil(torch.log2((xf.abs().amax(-1) / 448.0).clamp_min(2.0**-126))).to(torch.int32).clamp(-127, 127)
    sf = torch.ldexp(torch.ones_like(xf[..., 0]), exp)
    q_fp8 = (xf / sf.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    cache[..., :D].copy_(q_fp8.reshape(num_blocks, block_size, 1, D).view(torch.uint8)); cache[..., D:].copy_((exp + 127).to(torch.uint8))
    return cache, (q_fp8.float() * sf.unsqueeze(-1)).reshape(num_blocks, block_size, 1, D)


@pytest.fixture(scope="module")
def dev():
    if not torch.musa.is_available():
        pytest.skip("torch.musa not available")
    return torch.device("musa", 1 if torch.musa.device_count() > 1 else 0)


def test_paged_kvcache_decode_and_varlen(dev):
    B, H_q, H_kv, D, Dv, bs_blk = 4, 64, 1, 512, 448, 16
    k_cache = torch.randn((16, bs_blk, H_kv, D), dtype=torch.bfloat16, device=dev)
    bt = torch.tensor([[3, 1, 7, -1], [0, 5, 2, 4], [6, -1, -1, -1], [10, 11, 12, 13]], dtype=torch.int32, device=dev)
    seqlens = torch.tensor([0, 35, 1, 50], dtype=torch.int32, device=dev)
    outs = []
    for seed in (1, 2):
        q = torch.randn((B, 1, H_q, D), generator=torch.Generator(device="cpu").manual_seed(seed)).to(device=dev, dtype=torch.bfloat16)
        out, lse = fm.flash_mla_with_kvcache(q, k_cache, block_table=bt, cache_seqlens=seqlens, head_dim_v=Dv)
        assert out.shape == (B, 1, H_q, Dv) and out.dtype == torch.bfloat16 and lse.shape == (B, H_q, 1) and lse.dtype == torch.float32
        t = torch.arange(int(seqlens.max().item()), device=dev); b_id = bt[:, (t // bs_blk).clamp_max(bt.shape[1] - 1)]
        gathered = k_cache[b_id.clamp_min(0).long(), (t % bs_blk).long().unsqueeze(0)]
        ref_o, ref_l = _ref_attn(q.squeeze(1), gathered, gathered[..., :Dv], (b_id >= 0) & (t.unsqueeze(0) < seqlens.unsqueeze(1)), D**-0.5)
        assert _cos(out.squeeze(1), ref_o) >= 0.99999 and torch.allclose(lse.squeeze(-1)[1:], ref_l[1:], atol=1e-3, rtol=1e-3)
        assert torch.all(out[0] == 0) and torch.all(torch.isinf(lse[0])); outs.append(out.clone())
    assert not torch.allclose(outs[0], outs[1])
    oc, _ = fm.flash_mla_with_kvcache(torch.randn((2, 3, H_q, D), dtype=torch.bfloat16, device=dev), k_cache, block_table=bt[:2], cache_seqlens=torch.tensor([20, 32], dtype=torch.int32, device=dev), head_dim_v=Dv, causal=True)
    assert oc.shape == (2, 3, H_q, Dv)


def test_sparse_fp8_kvcache_with_extra_and_sink(dev):
    B, H_q, D, blk = 3, 64, 512, 32
    kc, deq_swa = _make_v41_fp8_cache(torch.randn((4 * blk, 1, D), dtype=torch.bfloat16, device=dev), blk, dev)
    kc_ex, deq_ca = _make_v41_fp8_cache(torch.randn((4 * blk, 1, D), dtype=torch.bfloat16, device=dev), blk, dev)
    idx1 = torch.tensor([[0, 5, 65, -1], [10, 20, -1, -1], [-1, -1, -1, -1]], dtype=torch.int32, device=dev)
    idx2 = torch.tensor([[3, 40, 99, 100], [1, 2, 3, 4], [-1, -1, -1, -1]], dtype=torch.int32, device=dev)
    tlen1, tlen2, sink = torch.tensor([3, 1, 0], dtype=torch.int32, device=dev), torch.tensor([2, 4, 0], dtype=torch.int32, device=dev), torch.linspace(-2.0, 2.0, H_q, dtype=torch.float32, device=dev)
    q = torch.randn((B, 1, H_q, D), dtype=torch.bfloat16, device=dev)
    out, lse = fm.flash_mla_with_kvcache(q, kc, head_dim_v=D, tile_scheduler_metadata=fm.FlashMLASchedMeta(), softmax_scale=D**-0.5, is_fp8_kvcache=True, indices=idx1.unsqueeze(1), attn_sink=sink, extra_k_cache=kc_ex, extra_indices_in_kvcache=idx2.unsqueeze(1), topk_length=tlen1, extra_topk_length=tlen2)
    kv_g = torch.cat([deq_swa.view(-1, 1, D)[idx1.clamp_min(0)], deq_ca.view(-1, 1, D)[idx2.clamp_min(0)]], dim=1)
    ar = torch.arange(4, device=dev).unsqueeze(0)
    ref_o, ref_l = _ref_attn(q.squeeze(1), kv_g, kv_g, torch.cat([(idx1 >= 0) & (ar < tlen1.unsqueeze(1)), (idx2 >= 0) & (ar < tlen2.unsqueeze(1))], dim=1), D**-0.5, sink)
    assert _cos(out.squeeze(1), ref_o) >= 0.99999 and torch.allclose(lse.squeeze(-1), ref_l, atol=1e-3, rtol=1e-3) and torch.all(out[2] == 0) and torch.isfinite(lse[2]).all()


def test_sparse_fwd_prefill_and_boundaries(dev):
    T, K, H_q, D = 5, 32, 64, 512
    kv = torch.randn((K, 1, D), dtype=torch.bfloat16, device=dev)
    idx = torch.randint(-1, K, (T, 1, 12), dtype=torch.int32, device=dev); idx[-1] = -1
    tlen, sink = torch.tensor([12, 5, 1, 8, 0], dtype=torch.int32, device=dev), torch.randn((H_q,), dtype=torch.float32, device=dev)
    for seed in (3, 4):
        q = torch.randn((T, H_q, D), generator=torch.Generator(device="cpu").manual_seed(seed)).to(device=dev, dtype=torch.bfloat16)
        out, mx, lse = fm.flash_mla_sparse_fwd(q, kv, idx, sm_scale=D**-0.5, attn_sink=sink, topk_length=tlen)
        assert out.shape == (T, H_q, D) and mx.shape == (T, H_q) and lse.shape == (T, H_q)
        val = (idx.squeeze(1) >= 0) & (torch.arange(12, device=dev).unsqueeze(0) < tlen.unsqueeze(1))
        ref_o, ref_l = _ref_attn(q, kv[idx.squeeze(1).clamp_min(0)], kv[idx.squeeze(1).clamp_min(0)], val, D**-0.5, sink)
        assert _cos(out, ref_o) >= 0.99999 and torch.allclose(lse, ref_l, atol=1e-3, rtol=1e-3)
    qg, kg = torch.randn((1, 1, 16, 128), dtype=torch.bfloat16, device=dev), torch.randn((2, 8, 4, 128), dtype=torch.bfloat16, device=dev)
    og, _ = fm.flash_mla_with_kvcache(qg, kg, block_table=torch.zeros((1, 2), dtype=torch.int32, device=dev), cache_seqlens=torch.ones((1,), dtype=torch.int32, device=dev))
    ref_g, _ = _ref_attn(qg.squeeze(1), kg[:1, :1].expand(1, 1, 4, 128), kg[:1, :1].expand(1, 1, 4, 128), torch.ones((1, 1), dtype=torch.bool, device=dev), 128**-0.5)
    assert _cos(og.squeeze(1), ref_g) >= 0.99999


def test_fused_norm_rope_attn_rope_cast(dev):
    T, H_q, D, rdim, n_grp = 4, 64, 512, 64, 2
    pos = torch.tensor([0, 3, 7, 15], dtype=torch.int64, device=dev)
    ang = torch.outer(torch.arange(32, dtype=torch.float32, device=dev), 1.0 / (10000.0 ** (torch.arange(0, rdim, 2, dtype=torch.float32, device=dev) / rdim)))
    cs = torch.cat([ang.cos(), ang.sin()], dim=-1)
    q, kv = torch.randn((T, H_q, D), dtype=torch.bfloat16, device=dev), torch.randn((16, 1, D), dtype=torch.bfloat16, device=dev)
    idx, sink = torch.randint(0, 16, (T, 1, 6), dtype=torch.int32, device=dev), torch.zeros((H_q,), dtype=torch.float32, device=dev)

    def ref_rope(x, neox, conj):
        half = rdim // 2; c, s = cs[pos, :half].unsqueeze(1), cs[pos, half:].unsqueeze(1) * (-1.0 if conj else 1.0); xr = x[..., -rdim:].float()
        x0, x1 = (xr[..., :half], xr[..., half:]) if neox else (xr[..., 0::2], xr[..., 1::2])
        rot = torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1) if neox else torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).flatten(-2)
        return torch.cat([x[..., :-rdim], rot.to(x.dtype)], dim=-1)

    for neox in (True, False):
        qn = (q.float() * torch.rsqrt((q.float() ** 2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
        assert _cos(fm._apply_rmsnorm(q, 1e-6), qn) >= 0.99999 and _cos(fm._apply_rope(qn, pos, cs, rdim, neox, False), ref_rope(qn, neox, False)) >= 0.99999
        fp8, sf, _, lse = fm.fused_norm_rope_attn_rope_cast.prefill(q=q, kv=kv, indices=idx, sm_scale=D**-0.5, attn_sink=sink, enable_q_norm=True, rms_norm_eps=1e-6, token_positions=pos, is_rope_neox_style=neox, rope_dim=rdim, cos_sin_cache=cs, n_wv_group=n_grp, num_per_channels=32)
        assert fp8.shape == (T, n_grp, (H_q // n_grp) * D) and fp8.dtype == torch.float8_e4m3fn and sf.dtype == torch.int32
        u8 = sf.view(torch.uint8)[..., : (H_q // n_grp) * D // 32]
        rec = (fp8.float().view(T, n_grp, -1, 32) * torch.ldexp(torch.ones_like(u8, dtype=torch.float32), u8.to(torch.int32) - 127).unsqueeze(-1)).reshape(T, H_q, D)
        ref_o, ref_l = _ref_attn(ref_rope(qn, neox, False), kv[idx.squeeze(1)], kv[idx.squeeze(1)], torch.ones((T, 6), dtype=torch.bool, device=dev), D**-0.5, sink)
        assert _cos(rec, ref_rope(ref_o.bfloat16(), neox, True)) >= 0.999 and torch.allclose(lse, ref_l, atol=1e-3, rtol=1e-3)

    kc, _ = _make_v41_fp8_cache(torch.randn((32, 1, D), dtype=torch.bfloat16, device=dev), 16, dev)
    dfp8, dsf, dlse = fm.fused_norm_rope_attn_rope_cast.decode(q=q, k_cache=kc, indices_in_kvcache=torch.randint(0, 32, (T, 6), dtype=torch.int32, device=dev), sm_scale=D**-0.5, d_v=D, attn_sink=sink, enable_q_norm=True, rms_norm_eps=1e-6, token_positions=pos, is_rope_neox_style=True, rope_dim=rdim, cos_sin_cache=cs, n_wv_group=n_grp)
    assert dfp8.shape == (T, n_grp, (H_q // n_grp) * D) and dsf.dtype == torch.int32 and dlse.shape == (T, H_q)
    pw, psf = fm.fused_norm_rope_attn_rope_cast.permute_q_b_proj((torch.ones((H_q * D, 16), device=dev), torch.ones((H_q * D, 1), device=dev)), H_q, D)
    ww, wsf = fm.fused_norm_rope_attn_rope_cast.permute_wv_proj((torch.ones((2, 8, (H_q // 2) * D), device=dev), torch.ones((2, 8, 16), device=dev)), H_q // 2, D)
    assert pw.shape == (H_q * D, 16) and psf.shape == (H_q * D, 1) and ww.shape == (2, 8, (H_q // 2) * D) and wsf is not None


def test_sched_meta_register_and_not_implemented(dev):
    assert isinstance(defaultdict(fm.FlashMLASchedMeta)["k"], fm.flash_mla_interface.FlashMLASchedMeta)
    reg = {}; assert fm.register(reg) is fm and reg["flash_mla"] is fm
    with pytest.raises(NotImplementedError):
        fm.flash_mla_with_kvcache(torch.randn((1, 1, 64, 512), dtype=torch.bfloat16, device=dev), torch.zeros((1, 16, 1, 304), dtype=torch.uint8, device=dev), indices=torch.zeros((1, 1, 4), dtype=torch.int32, device=dev), is_fp8_kvcache=True)
    with pytest.raises(NotImplementedError):
        fm.flash_mla_with_kvcache(torch.randn((1, 1, 64, 512), dtype=torch.bfloat16, device=dev), torch.zeros((1, 16, 1, 512), dtype=torch.bfloat16, device=dev))


def test_sparse_fwd_triton_matches_fallback_with_edges(dev, monkeypatch):
    T, K, H, D, dv, C = 16, 256, 64, 512, 448, 128
    outs = []
    for seed in (11, 22):
        g = torch.Generator("cpu").manual_seed(seed)
        q = (torch.randn(T, H, D, generator=g) * 0.5).to(device=dev, dtype=torch.bfloat16)
        kv = (torch.randn(K, 1, D, generator=g) * 0.5).to(device=dev, dtype=torch.bfloat16)
        idx = torch.randint(-5, K + 6, (T, 1, C), generator=g, dtype=torch.int32).to(dev)
        idx[0] = -1  # all invalid
        idx[1, :, :64] = -1  # first block invalid, second valid
        tlen = torch.full((T,), C, dtype=torch.int32, device=dev)
        tlen[2] = 0
        tlen[3] = 17
        sink = torch.randn(H, generator=g, dtype=torch.float32).to(dev)

        for use_sink in (None, sink):
            monkeypatch.delenv("DEEPINFER_MUSA_DISABLE_FAST_SPARSE_MLA", raising=False)
            o_fast, mx_fast, lse_fast = fm.flash_mla_sparse_fwd(q, kv, idx, sm_scale=D**-0.5, d_v=dv, attn_sink=use_sink, topk_length=tlen)
            monkeypatch.setenv("DEEPINFER_MUSA_DISABLE_FAST_SPARSE_MLA", "1")
            o_ref, mx_ref, lse_ref = fm.flash_mla_sparse_fwd(q, kv, idx, sm_scale=D**-0.5, d_v=dv, attn_sink=use_sink, topk_length=tlen)
            assert _cos(o_fast, o_ref) >= 0.9999
            assert torch.allclose(lse_fast.cpu().nan_to_num(neginf=-999.0), lse_ref.cpu().nan_to_num(neginf=-999.0), atol=5e-3, rtol=5e-3)
            if use_sink is None:
                assert torch.all(o_fast[0] == 0) and torch.all(o_fast[2] == 0)
            outs.append(o_fast.clone())
    assert not torch.allclose(outs[0], outs[2])


def test_sparse_fwd_triton_v41_fp8_kvcache(dev, monkeypatch):
    T, K, H, D, dv, C = 8, 128, 64, 512, 448, 64
    g = torch.Generator("cpu").manual_seed(33)
    q = (torch.randn(T, H, D, generator=g) * 0.5).to(device=dev, dtype=torch.bfloat16)
    kc, _ = _make_v41_fp8_cache(torch.randn(K, 1, D, generator=g, dtype=torch.bfloat16).to(dev), 32, dev)
    kc_flat = kc.contiguous().view(K, 1, -1)
    idx = torch.randint(-2, K, (T, 1, C), generator=g, dtype=torch.int32).to(dev)
    sink = torch.linspace(-1.0, 1.0, H, dtype=torch.float32, device=dev)
    monkeypatch.delenv("DEEPINFER_MUSA_DISABLE_FAST_SPARSE_MLA", raising=False)
    o_fast, _, lse_fast = fm.flash_mla_sparse_fwd(q, kc_flat, idx, sm_scale=D**-0.5, d_v=dv, attn_sink=sink)
    monkeypatch.setenv("DEEPINFER_MUSA_DISABLE_FAST_SPARSE_MLA", "1")
    o_ref, _, lse_ref = fm.flash_mla_sparse_fwd(q, kc_flat, idx, sm_scale=D**-0.5, d_v=dv, attn_sink=sink)
    assert _cos(o_fast, o_ref) >= 0.9999
    assert torch.allclose(lse_fast.cpu(), lse_ref.cpu(), atol=5e-3, rtol=5e-3)


def test_decode_with_poisoned_block0_invalid_slots(dev):
    """Uninitialized cache[0, 0] bytes (0xFF -> FP8 NaN) must never poison decode outputs via -1 or topk_length masking."""
    B, s_q, H_q, D, dv, bs = 2, 1, 64, 512, 448, 16
    g = torch.Generator("cpu").manual_seed(77)
    q = (torch.randn(B, s_q, H_q, D, generator=g) * 0.4).to(device=dev, dtype=torch.bfloat16)
    kv_vals = (torch.randn(bs, 1, D, generator=g) * 0.4).to(device=dev, dtype=torch.bfloat16)
    blk1, _ = _make_v41_fp8_cache(kv_vals, bs, dev)

    kc_poison = torch.full((2, bs, 1, D + D // 32), 0xFF, dtype=torch.uint8, device=dev)
    kc_poison[1] = blk1.view(bs, 1, -1)
    ekc_poison = kc_poison.clone()

    kc_clean = kc_poison.clone()
    kc_clean[0].zero_()
    ekc_clean = kc_clean.clone()

    idx = torch.tensor(
        [
            [[bs + 0, bs + 1, -1, -1, bs + 2, -1]],
            [[bs + 3, -1, bs + 4, bs + 5, -1, -1]],
        ],
        dtype=torch.int32,
        device=dev,
    )
    eidx = torch.tensor(
        [
            [[bs + 6, -1, bs + 7, -1]],
            [[-1, -1, -1, -1]],
        ],
        dtype=torch.int32,
        device=dev,
    )
    tlen = torch.tensor([5, 3], dtype=torch.int32, device=dev)
    etlen = torch.tensor([1, 0], dtype=torch.int32, device=dev)
    sink = torch.linspace(-0.5, 0.5, H_q, dtype=torch.float32, device=dev)

    o_p, lse_p = fm.flash_mla_with_kvcache(
        q, kc_poison, head_dim_v=dv, softmax_scale=D**-0.5, is_fp8_kvcache=True,
        indices=idx, attn_sink=sink, extra_k_cache=ekc_poison, extra_indices_in_kvcache=eidx,
        topk_length=tlen, extra_topk_length=etlen,
    )
    o_c, lse_c = fm.flash_mla_with_kvcache(
        q, kc_clean, head_dim_v=dv, softmax_scale=D**-0.5, is_fp8_kvcache=True,
        indices=idx, attn_sink=sink, extra_k_cache=ekc_clean, extra_indices_in_kvcache=eidx,
        topk_length=tlen, extra_topk_length=etlen,
    )
    assert torch.isnan(o_p).sum().item() == 0 and torch.isinf(o_p).sum().item() == 0
    assert torch.isnan(lse_p).sum().item() == 0 and torch.isinf(lse_p).sum().item() == 0
    assert torch.equal(o_p, o_c)
    assert torch.allclose(lse_p.cpu(), lse_c.cpu(), atol=1e-5, rtol=1e-5)
