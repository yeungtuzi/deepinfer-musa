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


def _packed_codes(shape, codes, device, seed=0):
    """Shape (..., n) int32 words, 4 ue8m0 bytes per word (little-endian, as on device)."""
    g = torch.Generator().manual_seed(seed)
    b = torch.randint(0, len(codes), (*shape, 4), generator=g, dtype=torch.int64)
    lut = torch.tensor(codes, dtype=torch.int64)
    b = lut[b].to(torch.uint8).reshape(*shape, 4)
    # `uint8.view(int32)` on this MUSA build keeps the element shape (-> (..., n, 1)), so pack via a
    # flattened (N, 4) reshape instead of `view` on the N-D tensor.
    return b.reshape(-1, 4).view(torch.int32).reshape(shape).to(device)


def test_unpack_sf_non_unit_last_stride(dev):
    """T13g regression: a transposed (col-major) packed grid must unpack identically after materialization."""
    w = torch.arange(16, dtype=torch.int32, device=dev).reshape(4, 4).mT  # (4,4) word grid -> (4,16) codes
    assert w.stride(-1) != 1
    out = dg._unpack_sf(w)
    assert out.shape == (4, 16), out.shape
    assert torch.equal(out, dg._unpack_sf(w.contiguous()))


def test_unpack_sf_bit_exact_and_lut(dev):
    """T13g: ue8m0 unpack == exact f32 bits `e << 23`, on both paths and on non-4-multiple shapes."""
    codes = list(range(256))
    # Packed int32 -> 4 bytes per word (device, the gate path).
    words = _packed_codes((37, 5), codes, dev, seed=1)
    out = dg._unpack_sf(words)
    assert out.shape == (37, 20) and out.dtype == torch.float32 and out.device.type == "musa"
    assert _u32_eq(out.reshape(-1), dg.ue8m0_lut(dev)[words.view(torch.uint8).reshape(-1).long()])
    # uint8 / float8_e8m0fnu path: width not divisible by 4 (7, 13) and exponent 0xFF (= inf).
    raw = torch.tensor([127, 0, 255, 254, 129, 1, 130, 64, 90, 100, 3, 5, 6], dtype=torch.uint8, device=dev)
    for t in (raw, raw[:7]):
        o8 = dg._unpack_sf(t)
        assert o8.shape == t.shape
        assert _u32_eq(o8.reshape(-1), dg.ue8m0_lut(dev)[t.long()])
    assert torch.isinf(dg._unpack_sf(raw)[2]) and float(dg._unpack_sf(raw)[0]) == 1.0
    # Non-contiguous slice of a uint8 grid must read the same as its contiguous copy.
    nc = torch.tensor(codes * 2, dtype=torch.uint8, device=dev).reshape(32, 16)[:, ::2]
    assert not nc.is_contiguous() and _u32_eq(dg._unpack_sf(nc), dg._unpack_sf(nc.contiguous()))
    # float32 scales pass through untouched.
    f = torch.rand(3, 5, device=dev)
    assert torch.equal(dg._unpack_sf(f), f)


def _u32_eq(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise compare via int64 difference (a float `!=` / u8-view diff both misreport on MUSA, §14.1)."""
    if a.shape != b.shape:
        return False
    d = (a.view(torch.int32) - b.view(torch.int32)).to(torch.int64) & 0xFFFFFFFF
    return int((d != 0).sum()) == 0


def test_unpack_sf_matches_upstream_ue8m0_formula_and_bench(dev):
    """T13g: == upstream `_ue8m0_to_fp32` formula for real ranges, and <= 50 ms at (24576, 40)."""
    import statistics
    import time

    from deepinfer.hugging_face.weights import _ue8m0_to_fp32  # upstream helper (formula only, no device)

    codes = [127 - 5 + i for i in range(11)]  # 2**[-5..5]: the exponent window fp8/fp4 blocks use
    w = _packed_codes((24576, 40), codes, dev)
    ref = _ue8m0_to_fp32(w.view(torch.uint8).view(*w.shape[:-1], w.shape[-1] * 4).view(torch.float8_e8m0fnu))
    out = dg._unpack_sf(w)
    assert out.shape == ref.shape == (24576, 160)
    assert _u32_eq(out, ref.to(dev))

    dg._unpack_sf(w)  # warm-up (LUT build + kernel autotune)
    torch.musa.synchronize()
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        dg._unpack_sf(w)
        torch.musa.synchronize()
        ts.append(time.perf_counter() - t0)
    med_ms = statistics.median(ts) * 1e3
    print(f"[T13g] _unpack_sf (24576, 40) median {med_ms:.3f} ms over 5 reps")
    assert med_ms <= 50.0, f"_unpack_sf (24576,40) took {med_ms:.1f} ms > 50 ms budget"


def test_unpack_sf_matches_true_package_layout(dev):
    """T13g: per-element formula == real `tile_kernels.quant.common` (byte = e, f32 bits = e << 23)."""
    from tile_kernels.quant import common as qcommon  # real pkg ships in the venv (T11a parity base)

    cfg = qcommon.get_cast_output_config("e2m1", (1, 128), use_tma_aligned_col_major_sf=False,
                                         round_sf=True, use_packed_ue8m0=True)
    shape = qcommon.get_sf_shape((3 * 32, 8 * 128), cfg)  # sf grid, un-packed by `sf_block` (1, 128)
    assert shape == (96, 8), shape
    u8 = torch.arange(int(shape[0] * shape[1] // 4 * 4), dtype=torch.int32, device=dev).mul(4).remainder(256).to(torch.uint8)
    words = u8.reshape(-1, 4).view(torch.int32).reshape(shape[0], shape[1] // 4)  # 4 codes per int32
    got = dg._unpack_sf(words)
    assert got.shape == shape
    flat = u8.reshape(-1)
    expect = (flat.to(torch.int64) << 23).to(torch.int32).view(torch.float32)  # T.reinterpret(sf << 23)
    assert _u32_eq(got.reshape(-1), expect)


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
    # T13k: ``fp8_fp4_mqa_logits`` is implemented; its numerics live in tests/musa/test_mqa_logits_cpu.py (T13k3 CPU route).
    reg = {}; dg.register(reg); assert reg["deep_gemm"] is dg
