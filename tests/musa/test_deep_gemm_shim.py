# SPDX-License-Identifier: Apache-2.0
"""T10a: deep_gemm MUSA reference shim unit & regression tests (GPU 1..7)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.musa_ops.shims import deep_gemm_shim as dg  # noqa: E402


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.cpu().float().reshape(-1), b.cpu().float().reshape(-1), dim=0).item()


def _cpu_fp8_ref(aq, asf, bq, bsf, gk=32):
    af = (aq.cpu().float().view(aq.shape[0], -1, gk) * dg._unpack_sf(asf).cpu().unsqueeze(-1)).view(aq.shape)
    bf = (bq.cpu().float().view(bq.shape[0] // gk, gk, bq.shape[1] // gk, gk) * dg._unpack_sf(bsf).cpu().unsqueeze(1).unsqueeze(-1)).view(bq.shape)
    return torch.matmul(af, bf.t())


@pytest.fixture(scope="module")
def dev():
    if not torch.musa.is_available():
        pytest.skip("torch.musa not available")
    idx = 1 if torch.musa.device_count() > 1 else 0
    return torch.device("musa", idx)


def test_bf16_gemm_nt(dev):
    outs = []
    for seed in (1, 2):
        g = torch.Generator(device="cpu").manual_seed(seed)
        a = torch.randn(16, 128, generator=g).to(device=dev, dtype=torch.bfloat16)
        b = torch.randn(96, 128, generator=g).to(device=dev, dtype=torch.bfloat16)
        d = torch.empty((16, 128), dtype=torch.bfloat16, device=dev)[:, :96]  # non-contiguous stride
        dg.bf16_gemm_nt(a, b, d, None)
        ref = torch.matmul(a.float(), b.float().t())
        assert d.shape == (16, 96) and d.dtype == torch.bfloat16 and _cos(d, ref) >= 0.99999
        outs.append(d.clone())
    assert not torch.allclose(outs[0], outs[1])
    acc = torch.ones((16, 96), dtype=torch.bfloat16, device=dev)
    d2 = torch.empty_like(acc)
    dg.bf16_gemm_nt(a, b, d2, acc)
    assert _cos(d2, torch.matmul(a.float(), b.float().t()) + 1.0) >= 0.99999


def test_fp8_gemm_nt_and_noncontiguous_sf(dev):
    M, N, K, G = 16, 128, 128, 32
    outs = []
    for seed in (11, 22):
        g = torch.Generator(device="cpu").manual_seed(seed)
        a = (torch.randn(M, K, generator=g) * 2).to(device=dev, dtype=torch.float8_e4m3fn)
        b = (torch.randn(N, K, generator=g) * 2).to(device=dev, dtype=torch.float8_e4m3fn)
        a_sf_raw = torch.exp2(torch.randint(-3, 3, (M, K // G), generator=g)).to(device=dev, dtype=torch.float32)
        b_sf_raw = torch.exp2(torch.randint(-3, 3, (N // G, K // G), generator=g)).to(device=dev, dtype=torch.float32)
        a_sf = dg.transform_sf_into_required_layout(a_sf_raw, M, K, recipe=(1, 1, G), is_sfa=True)
        b_sf = dg.transform_sf_into_required_layout(b_sf_raw, N, K, recipe=(1, G, G), is_sfa=False)
        out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        dg.fp8_fp4_gemm_nt((a, a_sf), (b, b_sf), out, None, recipe=(1, 1, G))
        ref = _cpu_fp8_ref(a, a_sf_raw, b, b_sf_raw, G)
        assert out.shape == (M, N) and out.dtype == torch.bfloat16 and _cos(out, ref) >= 0.9995
        outs.append(out.clone())
    assert not torch.allclose(outs[0], outs[1])

    # Non-contiguous scale slice regression (TMA col-major / strided slice)
    a_sf_nc = torch.exp2(torch.randint(-3, 3, (K // G, M + 8), device=dev)).mT[:M]
    b_sf_nc = torch.exp2(torch.randint(-3, 3, (N // G, (K // G) * 2), device=dev))[:, ::2]
    assert not a_sf_nc.is_contiguous() and not b_sf_nc.is_contiguous()
    out_nc = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    dg.fp8_fp4_gemm_nt((a, a_sf_nc), (b, b_sf_nc), out_nc, None, recipe=(1, 1, G))
    assert _cos(out_nc, _cpu_fp8_ref(a, a_sf_nc, b, b_sf_nc, G)) >= 0.9995


def test_grouped_contiguous(dev):
    E, N, K, G = 3, 64, 64, 32
    psum = torch.tensor([3, 3, 8], dtype=torch.int32, device=dev)  # group 1 has 0 tokens
    a = torch.randn((8, K), dtype=torch.bfloat16, device=dev)
    b = torch.randn((E, N, K), dtype=torch.bfloat16, device=dev)
    d = torch.empty((8, N), dtype=torch.bfloat16, device=dev)
    dg.m_grouped_bf16_gemm_nt_contiguous(a, b, d, psum, use_psum_layout=True)
    ref = torch.cat([a[:3].float() @ b[0].float().t(), a[3:8].float() @ b[2].float().t()], dim=0)
    assert _cos(d, ref) >= 0.9999

    aq, bq = (a.float() * 2).to(torch.float8_e4m3fn), (b.float() * 2).to(torch.float8_e4m3fn)
    a_sf = torch.exp2(torch.randint(-2, 2, (8, K // G), device=dev)).float()
    b_sf = torch.exp2(torch.randint(-2, 2, (E, N // G, K // G), device=dev)).float()
    d_fp8 = torch.empty((8, N), dtype=torch.bfloat16, device=dev)
    dg.m_grouped_fp8_fp4_gemm_nt_contiguous((aq, a_sf), (bq, b_sf), d_fp8, psum, recipe_a=(1, G), recipe_b=(1, G), use_psum_layout=True)
    ref_fp8 = torch.cat([_cpu_fp8_ref(aq[:3], a_sf[:3], bq[0], b_sf[0], G), _cpu_fp8_ref(aq[3:8], a_sf[3:8], bq[2], b_sf[2], G)], dim=0)
    assert _cos(d_fp8, ref_fp8) >= 0.9995


def test_tf32_hc_prenorm_and_fp8_einsum(dev):
    x = torch.randn((5, 64), dtype=torch.bfloat16, device=dev)
    fn = torch.randn((12, 64), dtype=torch.float32, device=dev)
    out_mul = torch.empty((4, 5, 12), dtype=torch.float32, device=dev)
    sqr_sum = torch.empty((4, 5), dtype=torch.float32, device=dev)
    dg.tf32_hc_prenorm_gemm(x, fn, out_mul, sqr_sum, n_splits=4)
    assert _cos(out_mul.sum(0), x.float() @ fn.t()) >= 0.99999 and _cos(sqr_sum.sum(0), (x.float() ** 2).sum(-1)) >= 0.99999

    B, H, D, R, G = 4, 2, 64, 64, 32
    ctx = (torch.randn(B, H, R, device=dev) * 2).to(torch.float8_e4m3fn)
    csf = torch.exp2(torch.randint(-2, 2, (B, H, R // G), device=dev)).float()
    wv = (torch.randn(H, D, R, device=dev) * 2).to(torch.float8_e4m3fn)
    wsf = torch.exp2(torch.randint(-2, 2, (H, D // G, R // G), device=dev)).float()
    out = torch.empty((B, H, D), dtype=torch.bfloat16, device=dev)
    dg.fp8_einsum("bhr,hdr->bhd", (ctx, csf), (wv, wsf), out, recipe=(1, 1, G))
    ctx_f = (ctx.cpu().float().view(B, H, R // G, G) * csf.cpu().unsqueeze(-1)).view(B, H, R)
    wv_f = (wv.cpu().float().view(H, D // G, G, R // G, G) * wsf.cpu().unsqueeze(2).unsqueeze(-1)).view(H, D, R)
    assert _cos(out, torch.einsum("bhr,hdr->bhd", ctx_f, wv_f)) >= 0.9995


def test_probes_symmbuffer_placeholders_and_register(dev):
    sb = dg.SymmBuffer(group=None, num_experts=4, num_max_tokens_per_rank=8, num_topk=2, hidden=128, intermediate_hidden=256, mma_type="fp8xfp8")
    assert sb.x.shape == (8, 128) and sb.x_sf.shape == (8, 1) and sb.topk_idx.shape == (8, 2) and sb.buffer.nbytes > 0
    sb.destroy()
    assert sb.buffer.nbytes == 0
    dg.set_mk_alignment_for_contiguous_layout(dg.get_theoretical_mk_alignment_for_contiguous_layout())
    assert dg.get_mk_alignment_for_contiguous_layout() == 128 and dg.get_tma_aligned_size(13, 4) == 16
    assert dg.get_block_m_for_mega_moe(1, 4, 8, 4, 2, "fp8xfp8") > 0 and dg.get_num_sms() > 0
    dg.set_pdl(True); dg.use_deterministic_algorithms(True); dg.locality_domain.get_balanced_sm_locality_domains()
    idx, w = dg.bf16_mega_gate(torch.randn(3, 64, dtype=torch.bfloat16, device=dev), torch.randn(16, 64, dtype=torch.bfloat16, device=dev), num_topk=4)
    assert idx.shape == (3, 4) and idx.dtype == torch.int32 and w.shape == (3, 4)
    with pytest.raises(NotImplementedError): dg.fp8_fp4_mqa_logits(None, None, None, None, None)
    reg = {}; dg.register(reg); assert reg["deep_gemm"] is dg
