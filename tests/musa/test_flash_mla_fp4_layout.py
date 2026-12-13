# SPDX-License-Identifier: Apache-2.0
"""T13W: flash_mla V41_FP4_FORMAT (288 B/token) KV cache layout tests."""
from __future__ import annotations

import math
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.musa_ops.shims import flash_mla_shim as fm  # noqa: E402
from tests.musa.test_flash_mla_shim import _make_v41_fp8_cache, _ref_attn  # noqa: E402

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.cpu().float().reshape(-1), b.cpu().float().reshape(-1), dim=0).item()


def _e4m3_cpu_lut() -> torch.Tensor:
    vals = []
    for c in range(256):
        s, e, m = (-1.0 if (c & 0x80) else 1.0), (c >> 3) & 0xF, c & 7
        if (c & 0x7F) == 0x7F:
            vals.append(float("nan"))
        elif e == 0:
            vals.append(s * (m / 8.0) * (2.0**-6))
        else:
            vals.append(s * (1.0 + m / 8.0) * (2.0 ** (e - 7)))
    return torch.tensor(vals, dtype=torch.float32)


def _pack_v41_fp4_cache(vals_cpu: torch.Tensor, block_size: int, dev: torch.device, canary_pad: int = 32):
    """Quantize [N_tok, 1, D] on CPU into strided 288 B/tok uint8 cache + explicit fp32 reference."""
    n_tok, _, D = vals_cpu.shape
    num_blocks = n_tok // block_size
    bpt = D // 2 + D // 16
    align = math.lcm(128, bpt)
    block_stride = ((block_size * bpt + canary_pad + align - 1) // align) * align
    backing = torch.full((num_blocks, block_stride), 0xA5, dtype=torch.uint8)
    cache_cpu = backing[:, : block_size * bpt].as_strided((num_blocks, block_size, 1, bpt), (block_stride, bpt, bpt, 1))

    xf = vals_cpu.float().view(num_blocks, block_size, 1, D // 16, 16)
    sf_f8 = (xf.abs().amax(-1).clamp_min(2.0**-9 * 6.0) / 6.0).clamp_max(448.0).to(torch.float8_e4m3fn)
    sf_bytes = sf_f8.view(torch.uint8)
    sf_f32 = _e4m3_cpu_lut()[sf_bytes.long()]

    scaled = xf / sf_f32.unsqueeze(-1)
    idx_pos = (scaled.abs().unsqueeze(-1) - _E2M1_POS).abs().argmin(dim=-1).to(torch.uint8)
    nib = idx_pos | (torch.signbit(scaled).to(torch.uint8) * 8)
    nib_pairs = nib.view(num_blocks, block_size, 1, D // 2, 2)
    cache_cpu[..., : D // 2].copy_(nib_pairs[..., 0] | (nib_pairs[..., 1] << 4))
    cache_cpu[..., D // 2 :].copy_(sf_bytes)

    deq_ref = (torch.tensor(_E2M1, dtype=torch.float32)[nib.long()] * sf_f32.unsqueeze(-1)).reshape(num_blocks, block_size, 1, D)
    backing_gpu = backing.to(dev)
    cache_gpu = backing_gpu[:, : block_size * bpt].as_strided((num_blocks, block_size, 1, bpt), (block_stride, bpt, bpt, 1))
    return cache_gpu, deq_ref.to(dev)


@pytest.fixture(scope="module")
def dev():
    if not torch.musa.is_available():
        pytest.skip("torch.musa not available")
    return torch.device("musa", 1 if torch.musa.device_count() > 1 else 0)


@pytest.mark.parametrize("kv_compress_ratio", [1, 2])
def test_fp4_288b_multiblock_tail_and_compress_ratios(dev, kv_compress_ratio: int):
    B, H_q, D, base_blk, num_blocks = 3, 64, 512, 128, 5
    bs = base_blk // kv_compress_ratio  # 128 or 64 slots/block; 288 B/slot => 288 or 144 B/orig_tok
    kv_raw = torch.randn((num_blocks * bs, 1, D), generator=torch.Generator(device="cpu").manual_seed(10 + kv_compress_ratio), dtype=torch.bfloat16)
    kc, deq_ref = _pack_v41_fp4_cache(kv_raw, bs, dev)
    assert kc.shape == (num_blocks, bs, 1, 288)
    bt = torch.tensor([[2, 0, 4, -1], [1, 3, -1, -1], [4, 2, 1, 0]], dtype=torch.int32, device=dev)
    seqlens = torch.tensor([0, bs + 7, 2 * bs + 13], dtype=torch.int32, device=dev)  # multi-block + non-aligned tail
    idx = torch.tensor([[0, 5, bs + 3, -1, -1], [bs - 1, bs + 7, 2 * bs + 5, 3 * bs + 1, -1], [-1, -1, -1, -1, -1]], dtype=torch.int32, device=dev)
    tlen = torch.tensor([3, 3, 0], dtype=torch.int32, device=dev)
    outs = []
    for seed in (101, 202):
        q = torch.randn((B, 1, H_q, D), generator=torch.Generator(device="cpu").manual_seed(seed)).to(device=dev, dtype=torch.bfloat16)
        out_p, lse_p = fm.flash_mla_with_kvcache(q, kc, block_table=bt, cache_seqlens=seqlens, head_dim_v=D, is_fp8_kvcache=False)
        t = torch.arange(int(seqlens.max().item()), device=dev)
        b_id = bt[:, (t // bs).clamp_max(bt.shape[1] - 1)]
        g_p = deq_ref[b_id.clamp_min(0).long(), (t % bs).long().unsqueeze(0)]
        ref_op, ref_lp = _ref_attn(q.squeeze(1), g_p, g_p, (b_id >= 0) & (t.unsqueeze(0) < seqlens.unsqueeze(1)), D**-0.5)
        assert _cos(out_p.squeeze(1), ref_op) >= 0.9995 and torch.allclose(lse_p.squeeze(-1)[1:], ref_lp[1:], atol=1e-3, rtol=1e-3)
        assert torch.all(out_p[0] == 0) and torch.all(torch.isinf(lse_p[0]))
        out_s, lse_s = fm.flash_mla_with_kvcache(q, kc, head_dim_v=D, is_fp8_kvcache=False, indices=idx.unsqueeze(1), topk_length=tlen)
        g_s = deq_ref.view(-1, 1, D)[idx.clamp_min(0)]
        val_s = (idx >= 0) & (torch.arange(idx.shape[-1], device=dev).unsqueeze(0) < tlen.unsqueeze(1))
        ref_os, ref_ls = _ref_attn(q.squeeze(1), g_s, g_s, val_s, D**-0.5)
        assert _cos(out_s.squeeze(1), ref_os) >= 0.9995 and torch.allclose(lse_s.squeeze(-1)[:2], ref_ls[:2], atol=1e-3, rtol=1e-3)
        outs.append(out_p.clone())
    assert not torch.allclose(outs[0], outs[1])


def test_fused_decode_mixed_fp8_swa_and_fp4_ca_and_fp8_regression(dev):
    T, H_q, D, rdim, n_grp, bs = 3, 64, 512, 64, 2, 16
    pos = torch.tensor([1, 4, 9], dtype=torch.int64, device=dev)
    ang = torch.outer(torch.arange(16, dtype=torch.float32, device=dev), 1.0 / (10000.0 ** (torch.arange(0, rdim, 2, dtype=torch.float32, device=dev) / rdim)))
    cs = torch.cat([ang.cos(), ang.sin()], dim=-1)
    q = torch.randn((T, H_q, D), generator=torch.Generator(device="cpu").manual_seed(33)).to(device=dev, dtype=torch.bfloat16)
    sink = torch.linspace(-1.0, 1.0, H_q, dtype=torch.float32, device=dev)
    kc_fp8, deq_fp8 = _make_v41_fp8_cache(torch.randn((2 * bs, 1, D), generator=torch.Generator(device="cpu").manual_seed(44)).to(device=dev, dtype=torch.bfloat16), bs, dev)
    kc_fp4, deq_fp4 = _pack_v41_fp4_cache(torch.randn((2 * bs, 1, D), generator=torch.Generator(device="cpu").manual_seed(55), dtype=torch.bfloat16), bs, dev)
    idx_s = torch.tensor([[0, 3, 19, -1], [2, 17, -1, -1], [5, 6, 7, 8]], dtype=torch.int32, device=dev)
    idx_c = torch.tensor([[1, 18, 25, 30], [0, 4, -1, -1], [10, -1, -1, -1]], dtype=torch.int32, device=dev)
    fp8_o, sf_o, lse_m = fm.fused_norm_rope_attn_rope_cast.decode(
        q=q, k_cache=kc_fp8, indices_in_kvcache=idx_s, sm_scale=D**-0.5, d_v=D, attn_sink=sink,
        extra_k_cache=kc_fp4, extra_indices_in_kvcache=idx_c, enable_q_norm=False, token_positions=pos, rope_dim=rdim, cos_sin_cache=cs, n_wv_group=n_grp,
    )
    qr = fm._apply_rope(q, pos, cs, rdim, True, False)
    kv_m = torch.cat([deq_fp8.view(-1, 1, D)[idx_s.clamp_min(0)], deq_fp4.view(-1, 1, D)[idx_c.clamp_min(0)]], dim=1)
    ref_om, ref_lm = _ref_attn(qr, kv_m, kv_m, torch.cat([idx_s >= 0, idx_c >= 0], dim=1), D**-0.5, sink)
    u8 = sf_o.view(torch.uint8)[..., : (H_q // n_grp) * D // 32]
    rec = (fp8_o.float().view(T, n_grp, -1, 32) * torch.ldexp(torch.ones_like(u8, dtype=torch.float32), u8.to(torch.int32) - 127).unsqueeze(-1)).reshape(T, H_q, D)
    assert _cos(rec, fm._apply_rope(ref_om.bfloat16(), pos, cs, rdim, True, True)) >= 0.9995 and torch.allclose(lse_m, ref_lm, atol=1e-3, rtol=1e-3)
    df8, _, dl8 = fm.fused_norm_rope_attn_rope_cast.decode(q=q, k_cache=kc_fp8, indices_in_kvcache=idx_s, sm_scale=D**-0.5, d_v=D, attn_sink=sink, enable_q_norm=False, token_positions=pos, rope_dim=rdim, cos_sin_cache=cs, n_wv_group=n_grp)
    assert df8.shape == (T, n_grp, (H_q // n_grp) * D) and dl8.shape == (T, H_q)


def test_prefill_fp4_uint8_and_unknown_layout_error(dev):
    T, K, H_q, D = 3, 16, 64, 512
    kc, deq_ref = _pack_v41_fp4_cache(torch.randn((K, 1, D), generator=torch.Generator(device="cpu").manual_seed(77), dtype=torch.bfloat16), K, dev)
    kv_u8 = kc.view(K, 1, 288)
    idx = torch.tensor([[0, 3, 7, -1], [1, 5, 11, 15], [2, -1, -1, -1]], dtype=torch.int32, device=dev)
    outs = []
    for seed in (301, 302):
        q = torch.randn((T, H_q, D), generator=torch.Generator(device="cpu").manual_seed(seed)).to(device=dev, dtype=torch.bfloat16)
        out, _, lse = fm.flash_mla_sparse_fwd(q, kv_u8, idx.unsqueeze(1), sm_scale=D**-0.5)
        ref_o, ref_l = _ref_attn(q, deq_ref.view(K, 1, D)[idx.clamp_min(0)], deq_ref.view(K, 1, D)[idx.clamp_min(0)], idx >= 0, D**-0.5)
        assert _cos(out, ref_o) >= 0.9995 and torch.allclose(lse, ref_l, atol=1e-3, rtol=1e-3)
        outs.append(out.clone())
    assert not torch.allclose(outs[0], outs[1])
    for bad_bpt in (304, 68):
        with pytest.raises(NotImplementedError, match=f"bytes_per_token={bad_bpt}") as exc:
            fm.flash_mla_with_kvcache(torch.randn((1, 1, H_q, D), dtype=torch.bfloat16, device=dev), torch.zeros((1, 8, 1, bad_bpt), dtype=torch.uint8, device=dev), indices=torch.zeros((1, 1, 2), dtype=torch.int32, device=dev))
        assert "528" in str(exc.value) and "288" in str(exc.value) and "head_dim=512" in str(exc.value)
