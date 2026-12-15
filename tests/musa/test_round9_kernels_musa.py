# SPDX-License-Identifier: Apache-2.0
"""Round 9 unit tests for vectorized MTT S5000 (MP31) Prefill kernels & shims."""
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


def _apply_rope_ref(x: torch.Tensor, cs: torch.Tensor, rope_dim: int, is_neox: bool, conjugate: bool) -> torch.Tensor:
    if rope_dim == 0:
        return x
    half = rope_dim // 2
    nope = x[..., : x.shape[-1] - rope_dim]
    tail = x[..., x.shape[-1] - rope_dim :].float()
    c = cs[:, :half].unsqueeze(1)
    s = cs[:, half : 2 * half].unsqueeze(1)
    if conjugate:
        s = -s
    if is_neox:
        a = tail[..., :half]
        b = tail[..., half:]
        r0 = a * c - b * s
        r1 = a * s + b * c
        rot = torch.cat([r0, r1], dim=-1).to(torch.bfloat16)
    else:
        a = tail[..., 0::2]
        b = tail[..., 1::2]
        r0 = a * c - b * s
        r1 = a * s + b * c
        rot = torch.stack([r0, r1], dim=-1).flatten(-2).to(torch.bfloat16)
    return torch.cat([nope.to(torch.bfloat16), rot], dim=-1)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_round9_q_norm_rope_vec8_parity():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31

    dev = torch.device("musa:0")
    torch.manual_seed(901)

    cs_table = torch.randn((512, 128), dtype=torch.float32, device=dev) * 0.5
    cases = [
        # (T, H, D, rope_dim, is_neox, conjugate, do_norm, in_place, cs_bf16, pos_i64)
        (128, 64, 512, 64, True, False, True, False, False, True),
        (128, 64, 512, 64, False, True, True, True, True, False),
        (37, 17, 512, 0, True, False, True, False, False, True),
        (37, 17, 512, 64, True, True, False, True, False, True),
        # Non-512 general fallback
        (32, 8, 256, 64, True, False, True, False, False, True),
    ]
    for T, H, D, rope_dim, is_neox, conjugate, do_norm, in_place, cs_bf16, pos_i64 in cases:
        q = torch.randn((T, H, D), dtype=torch.bfloat16, device=dev) * 0.5
        pos = torch.randint(0, 512, (T,), dtype=(torch.int64 if pos_i64 else torch.int32), device=dev)
        cs = cs_table.to(torch.bfloat16) if cs_bf16 else cs_table
        out = q if in_place else torch.empty_like(q)

        # Reference on unmodified q snapshot
        q_f = q.float()
        if do_norm:
            rs = torch.rsqrt(q_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            q_n = (q_f * rs).to(torch.bfloat16)
        else:
            q_n = q
        cs_pos = cs[pos.long()].float()
        ref = _apply_rope_ref(q_n, cs_pos, rope_dim, is_neox, conjugate)

        ok = mp31.q_norm_rope_bf16_musa(
            q, pos, cs, out, rope_dim=rope_dim, do_norm=do_norm, eps=1e-6, is_neox=is_neox, conjugate=conjugate
        )
        assert ok
        assert _cos(out, ref) >= 0.99999
        assert (out.float() - ref.float()).abs().max().item() <= 6.25e-2


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_round9_out_rope_cast_vec_parity():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    torch.manual_seed(902)

    cs_table = torch.randn((512, 128), dtype=torch.float32, device=dev) * 0.5
    cases = [
        # (T, H, n_wv_group, dv, rope_dim, is_neox, cs_bf16)
        (128, 64, 64, 512, 64, True, False),
        (128, 64, 64, 512, 64, False, True),
        (37, 64, 32, 512, 64, True, False),
        (37, 16, 16, 512, 0, True, False),
        # Non-512 general fallback
        (32, 16, 16, 256, 64, True, False),
    ]
    for T, H, n_wv_group, dv, rope_dim, is_neox, cs_bf16 in cases:
        x = torch.randn((T, H, dv), dtype=torch.bfloat16, device=dev) * 0.5
        pos = torch.randint(0, 512, (T,), dtype=torch.int64, device=dev)
        cs = cs_table.to(torch.bfloat16) if cs_bf16 else cs_table

        res = mp31.out_rope_cast_fp8_ue8m0_musa(
            x, pos, cs, n_wv_group=n_wv_group, rope_dim=rope_dim, is_neox=is_neox
        )
        assert res is not None
        q_out, sf_out = res

        # PyTorch reference: conjugate RoPE + bf16 rounding -> per-32 UE8M0 quantization
        x_rot = _apply_rope_ref(x, cs[pos].float(), rope_dim, is_neox, conjugate=True)
        h_per_grp = H // n_wv_group
        x_grp = x_rot.view(T, n_wv_group, h_per_grp * dv)
        x_f = x_grp.float().view(T, n_wv_group, -1, 32)
        amax = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        exp_i = torch.ceil(torch.log2(amax / 448.0)).to(torch.int32).clamp(-126, 127)
        sf_u8_ref = (exp_i + 127).to(torch.uint8).squeeze(-1)
        scale = torch.pow(2.0, exp_i.float())
        q_ref = (x_f / scale).clamp(-448.0, 448.0).reshape_as(x_grp).to(torch.float8_e4m3fn)
        sf_ref = sf_u8_ref.cpu().numpy().view("<i4")
        sf_ref_t = torch.from_numpy(sf_ref).to(dev)

        assert torch.equal(sf_out.cpu(), sf_ref_t.cpu())
        deq_new = dg._dequant((q_out, sf_out), 1, 32, torch.float32)
        deq_ref = dg._dequant((q_ref, sf_ref_t), 1, 32, torch.float32)
        assert _cos(deq_new, deq_ref) >= 0.99999


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_round9_mhc_post_fwd_m4_vec8_parity():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31

    dev = torch.device("musa:0")
    torch.manual_seed(903)

    cases = [
        # (T, M, D, mix_dtype, in_place)
        (256, 4, 5120, torch.float32, False),
        (127, 4, 5120, torch.bfloat16, True),
        (37, 4, 64, torch.float32, False),
        # Scalar fallbacks (M != 4 or D % 8 != 0)
        (32, 2, 512, torch.float32, False),
        (32, 4, 37, torch.float32, False),
    ]
    for T, M, D, mix_dt, in_place in cases:
        x = torch.randn((T, D), dtype=torch.bfloat16, device=dev) * 0.5
        res = torch.randn((T, M, D), dtype=torch.bfloat16, device=dev) * 0.5
        pm = torch.randn((T, M), dtype=mix_dt, device=dev) * 0.5
        cr = torch.randn((T, M, M), dtype=mix_dt, device=dev) * 0.25

        ref = (
            x.float().unsqueeze(1) * pm.float().unsqueeze(-1)
            + torch.einsum("tkm,tkd->tmd", cr.float(), res.float())
        ).to(torch.bfloat16)

        out_arg = res if in_place else None
        out = mp31.mhc_post_fwd_musa(x, res, pm, cr, out=out_arg)
        assert out is not None
        assert _cos(out, ref) >= 0.999999
        assert (out.float() - ref.float()).abs().max().item() <= 1e-2


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_round9_per_token_cast_vec_hw_parity():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    torch.manual_seed(904)

    # Specifically test W % 256 == 128 (W=128, 384) for tail half-warp shuffle safety + W=5120 + fallback W=64
    for W in (128, 384, 5120, 64):
        for R in (1, 13, 256):
            for tma in (True, False):
                for pad_zero in (True, False):
                    x = torch.randn((R, W), dtype=torch.bfloat16, device=dev) * 0.5
                    res = mp31.per_token_cast_fp8_ue8m0_musa(
                        x,
                        use_tma_aligned_col_major_sf=tma,
                        use_packed_ue8m0=True,
                        pad_zero=pad_zero,
                        amax_min=1e-12,
                    )
                    assert res is not None
                    q, sf = res

                    # Exact PyTorch reference
                    xf = x.float().view(R, W // 32, 32)
                    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                    deq_sf = amax / 448.0
                    ds_int = (deq_sf.view(torch.int32) + 0x007FFFFF) & 0x7F800000
                    deq_sf_r = ds_int.view(torch.float32)
                    q_sf = torch.where(deq_sf_r == 0.0, 0.0, 1.0 / deq_sf_r)
                    q_ref = (xf * q_sf).clamp(-448.0, 448.0).reshape(R, W).to(torch.float8_e4m3fn)

                    sf_u8 = (ds_int >> 23).to(torch.uint8).squeeze(-1)  # [R, wb]
                    wb = W // 32
                    packs = (wb + 3) // 4
                    if wb < packs * 4:
                        pad_b = 0 if pad_zero else 127
                        sf_u8 = F.pad(sf_u8, (0, packs * 4 - wb), value=pad_b)
                    sf_i32_ref = torch.from_numpy(sf_u8.cpu().numpy().view("<i4")).to(dev)

                    assert torch.equal(q.cpu().view(torch.uint8), q_ref.cpu().view(torch.uint8))
                    assert torch.equal(sf[:R].cpu(), sf_i32_ref.cpu())
                    if tma:
                        m_pad = (R + 3) // 4 * 4
                        assert sf.shape == (R, packs)
                        assert sf.stride() == (1, m_pad)
                        if m_pad > R:
                            full_buf = torch.empty(0, dtype=torch.int32, device=dev).set_(
                                sf.untyped_storage(), sf.storage_offset(), (packs, m_pad), (m_pad, 1)
                            )
                            exp_pad = 0 if pad_zero else 0x7F7F7F7F
                            assert (full_buf[:, R:].cpu() == exp_pad).all().item()
                    deq_q = dg._dequant((q, sf), 1, 32, torch.float32)
                    assert _cos(deq_q, x) >= 0.9995


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_round9_fp8_einsum_v2_parity():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    torch.manual_seed(905)

    for expr, T, H, K_in, D_out, out_tuple, sf_3d in [
        ("bhr,hdr->bhd", 512, 64, 512, 128, True, False),   # real attn.py path (col-major wv_sf)
        ("bhr,hdr->bhd", 37, 16, 256, 128, True, True),     # odd T + 3D out_sf
        ("bhr,hdr->bhd", 64, 16, 256, 128, False, False),   # BF16 output
        ("bhd,hdr->bhr", 256, 64, 128, 512, True, False),   # second expr + tuple out
        ("bhd,hdr->bhr", 37, 16, 128, 256, False, False),   # second expr + BF16 out
    ]:
        a_bf = torch.randn((T, H, K_in), dtype=torch.bfloat16, device=dev) * 0.5
        a_q, a_sf = mp31.per_token_cast_fp8_ue8m0_musa(a_bf.reshape(-1, K_in), use_packed_ue8m0=True, amax_min=1e-12)
        a_q = a_q.view(T, H, K_in)
        a_sf = a_sf.view(T, H, K_in // 128)

        b_shape = (H, D_out, K_in) if expr == "bhr,hdr->bhd" else (H, K_in, D_out)
        b_bf = torch.randn(b_shape, dtype=torch.bfloat16, device=dev) * 0.5
        b_last = b_shape[-1]
        b_q, b_sf = mp31.per_token_cast_fp8_ue8m0_musa(b_bf.reshape(-1, b_last), use_packed_ue8m0=True, amax_min=1e-12)
        b_q = b_q.view(*b_shape)
        b_sf = b_sf.view(H, b_shape[1], b_last // 128)

        if out_tuple:
            d_q_new = torch.empty((T, H, D_out), dtype=torch.float8_e4m3fn, device=dev)
            d_q_ref = torch.empty_like(d_q_new)
            blocks = D_out // 128
            if sf_3d:
                d_sf_new = torch.empty((T, H, blocks), dtype=torch.int32, device=dev)
                d_sf_ref = torch.empty_like(d_sf_new)
            else:
                tma_s = dg.get_tma_aligned_size(T, 4)
                d_sf_new = torch.empty_strided((T, H * blocks), (1, tma_s), dtype=torch.int32, device=dev)
                d_sf_ref = torch.empty_strided((T, H * blocks), (1, tma_s), dtype=torch.int32, device=dev)
            with _EnvGuard("DEEPINFER_MUSA_FAST_EINSUM_V2", "0"):
                dg.fp8_einsum(expr, (a_q, a_sf), (b_q, b_sf), (d_q_ref, d_sf_ref), recipe=(1, 1, 32))
            with _EnvGuard("DEEPINFER_MUSA_FAST_EINSUM_V2", "1"):
                dg.fp8_einsum(expr, (a_q, a_sf), (b_q, b_sf), (d_q_new, d_sf_new), recipe=(1, 1, 32))
            deq_new = dg._dequant((d_q_new.flatten(1, 2), d_sf_new), 1, 32, torch.float32)
            deq_ref = dg._dequant((d_q_ref.flatten(1, 2), d_sf_ref), 1, 32, torch.float32)
            assert _cos(deq_new, deq_ref) >= 0.9999
        else:
            d_new = torch.empty((T, H, D_out), dtype=torch.bfloat16, device=dev)
            d_ref = torch.empty_like(d_new)
            with _EnvGuard("DEEPINFER_MUSA_FAST_EINSUM_V2", "0"):
                dg.fp8_einsum(expr, (a_q, a_sf), (b_q, b_sf), d_ref, recipe=(1, 1, 32))
            with _EnvGuard("DEEPINFER_MUSA_FAST_EINSUM_V2", "1"):
                dg.fp8_einsum(expr, (a_q, a_sf), (b_q, b_sf), d_new, recipe=(1, 1, 32))
            assert _cos(d_new, d_ref) >= 0.9999


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_round9_mega_gate_large_t_parity():
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    torch.manual_seed(906)

    E, K = 384, 5120
    w = torch.randn((E, K), dtype=torch.bfloat16, device=dev) * 0.1
    bias = torch.randn((E,), dtype=torch.float32, device=dev) * 0.05

    # 1. T=16 (t_full <= 64) must remain bit-exact!
    hs_small = torch.randn((16, K), dtype=torch.bfloat16, device=dev) * 0.5
    with _EnvGuard("DEEPINFER_MUSA_FAST_GATE_BF16_MM", "0"):
        idx_s0, w_s0 = dg.bf16_mega_gate(hs_small, w, num_topk=8, routed_scaling_factor=2.5, bias=bias)
    with _EnvGuard("DEEPINFER_MUSA_FAST_GATE_BF16_MM", "1"):
        idx_s1, w_s1 = dg.bf16_mega_gate(hs_small, w, num_topk=8, routed_scaling_factor=2.5, bias=bias)
    assert torch.equal(idx_s1, idx_s0) and torch.equal(w_s1, w_s0)

    # 2. T=1024 (t_full > 64) BF16 TC path vs FP32 ref
    hs_large = torch.randn((1024, K), dtype=torch.bfloat16, device=dev) * 0.5
    with _EnvGuard("DEEPINFER_MUSA_FAST_GATE_BF16_MM", "0"):
        idx_0, w_0 = dg.bf16_mega_gate(hs_large, w, num_topk=8, routed_scaling_factor=2.5, bias=bias)
    with _EnvGuard("DEEPINFER_MUSA_FAST_GATE_BF16_MM", "1"):
        idx_1, w_1 = dg.bf16_mega_gate(hs_large, w, num_topk=8, routed_scaling_factor=2.5, bias=bias)
    assert _cos(w_1, w_0) >= 0.9999
    # Check top-k set overlap >= 99.5%
    i0 = idx_0.cpu().tolist()
    i1 = idx_1.cpu().tolist()
    overlap = sum(len(set(a) & set(b)) for a, b in zip(i0, i1)) / (1024.0 * 8.0)
    assert overlap >= 0.995
