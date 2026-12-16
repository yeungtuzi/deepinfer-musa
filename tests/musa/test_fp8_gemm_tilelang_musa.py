"""Unit test for the tilelang-MUSA fp8 GEMM (``fp8_gemm_nt_tilelang``): folded per-32 ue8m0
scales + TME/SQMMA fp8 GEMM. Compares against an fp32 reference (with the same folded operands,
i.e. document input-equivalent), checks shape/dtype and the optional ``c`` accumulation."""
from __future__ import annotations

import pytest
import torch

if not hasattr(torch, "musa") or not torch.musa.is_available():
    pytest.skip("MUSA device required", allow_module_level=True)

from deepinfer.musa_ops.kernels import fp8_gemm_tilelang_musa as tlge


def _mk(M, N, K, seed, device):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    aq = (torch.randn(M, K, generator=gen) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn).to(device)
    bq = (torch.randn(N, K, generator=gen) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn).to(device)
    acode = torch.randint(112, 128, (M, K // 32), generator=gen, dtype=torch.int64).to(device)
    bcode = torch.randint(112, 128, (N, K // 32), generator=gen, dtype=torch.int64).to(device)

    def pack(c):
        r = c.reshape(c.shape[0], -1, 4)
        return (r[..., 0] | (r[..., 1] << 8) | (r[..., 2] << 16) | (r[..., 3] << 24)).to(torch.int32)

    return aq, pack(acode), bq, pack(bcode), acode, bcode


def _ref(aq, bq, acode, bcode, M, N, K):
    asf = torch.exp2((acode - 127).to(torch.float32)).repeat_interleave(32, 1)
    bsf = torch.exp2((bcode - 127).to(torch.float32)).repeat_interleave(32, 1)
    return (aq.to(torch.float32) * asf) @ (bq.to(torch.float32) * bsf).t()


@pytest.mark.parametrize("M,N,K", [(16, 512, 512), (272, 512, 1024), (1024, 1024, 4096)])
def test_fp8_gemm_tilelang_matches_ref(M, N, K):
    device = torch.device("musa", torch.musa.current_device())
    aq, asf, bq, bsf, acode, bcode = _mk(M, N, K, 11 + M, device)
    ref = _ref(aq, bq, acode, bcode, M, N, K)
    d = torch.zeros((M, N), dtype=torch.bfloat16, device=device)
    ok = tlge.fp8_gemm_nt_tilelang((aq, asf), (bq, bsf), d)
    assert ok, "tilelang fp8 gemm chose the fallback"
    cos = torch.nn.functional.cosine_similarity(d.float().flatten(), ref.flatten(), 0).item()
    rel = ((d.float() - ref).norm() / ref.norm()).item()
    assert cos > 0.999, f"M={M}: cos={cos}"
    assert rel < 0.02, f"M={M}: relL2={rel}"


def test_fp8_gemm_tilelang_accumulate_c():
    device = torch.device("musa", torch.musa.current_device())
    M, N, K = 272, 512, 1024
    aq, asf, bq, bsf, acode, bcode = _mk(M, N, K, 77, device)
    ref = _ref(aq, bq, acode, bcode, M, N, K)
    d = torch.zeros((M, N), dtype=torch.bfloat16, device=device)
    c = torch.ones((M, N), dtype=torch.bfloat16, device=device) * 0.5
    assert tlge.fp8_gemm_nt_tilelang((aq, asf), (bq, bsf), d, c)
    cos = torch.nn.functional.cosine_similarity(d.float().flatten(), (ref + 0.5).flatten(), 0).item()
    assert cos > 0.999, f"cos={cos}"


def test_fp8_gemm_tilelang_rejects_bad_shapes():
    device = torch.device("musa", torch.musa.current_device())
    aq, asf, bq, bsf, _, _ = _mk(16, 16, 512, 3, device)
    d = torch.zeros((16, 16), dtype=torch.bfloat16, device=device)
    # wrong scale column count -> gate rejects, caller falls back
    assert not tlge.fp8_gemm_nt_tilelang((aq, asf[:, :2]), (bq, bsf), d)


def test_fp8_gemm_tilelang_weight_block_scale():
    """e2e weight scale layout: per-32-row AND per-32-col (bsf [N//32, K//128])."""
    device = torch.device("musa", torch.musa.current_device())
    M, N, K = 256, 1024, 2304
    gen = torch.Generator(device="cpu").manual_seed(5)
    aq = (torch.randn(M, K, generator=gen) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn).to(device)
    bq = (torch.randn(N, K, generator=gen) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn).to(device)
    acode = torch.randint(112, 128, (M, K // 32), generator=gen, dtype=torch.int64).to(device)
    bcode = torch.randint(112, 128, (N // 32, K // 32), generator=gen, dtype=torch.int64).to(device)

    def pack(c):
        r = c.reshape(c.shape[0], -1, 4)
        return (r[..., 0] | (r[..., 1] << 8) | (r[..., 2] << 16) | (r[..., 3] << 24)).to(torch.int32)

    asf, bsf = pack(acode), pack(bcode)
    a_s = torch.exp2((acode - 127).to(torch.float32)).repeat_interleave(32, 1)
    b_s = torch.exp2((bcode - 127).to(torch.float32)).repeat_interleave(32, 1).repeat_interleave(32, 0)
    ref = (aq.float() * a_s) @ (bq.float() * b_s).t()
    d = torch.zeros((M, N), dtype=torch.bfloat16, device=device)
    assert tlge.fp8_gemm_nt_tilelang((aq, asf), (bq, bsf), d)
    cos = torch.nn.functional.cosine_similarity(d.float().flatten(), ref.flatten(), 0).item()
    assert cos > 0.999, f"cos={cos}"
