# SPDX-License-Identifier: Apache-2.0
"""Parity & contract tests for native MP31 `.mu` FP4/FP8 dequant and GEMV kernels."""
from __future__ import annotations

import os
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31  # noqa: E402
from deepinfer.musa_ops.shims import deep_gemm_shim as dg  # noqa: E402


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.cpu().float().reshape(-1),
        b.cpu().float().reshape(-1),
        dim=0,
    ).item()


@pytest.fixture(scope="module")
def dev():
    if not torch.musa.is_available():
        pytest.skip("torch.musa not available")
    torch.musa.set_device(0)
    assert mp31.is_available(), "_mp31_deepinfer_kernels.so must be compiled before running MP31 tests"
    return torch.device("musa", torch.musa.current_device())


@pytest.mark.parametrize("R,C,gr,sf_dtype", [
    (2048, 5120, 32, torch.int32),
    (3072, 5120, 1, torch.int32),
    (5120, 1536, 32, torch.uint8),
    (17, 128, 1, torch.int32),
])
def test_mp31_dequant_fp4_bit_exact(dev, R, C, gr, sf_dtype):
    g = torch.Generator().manual_seed(101 + R + C + gr)
    q = torch.randint(0, 256, (R, C // 2), generator=g, dtype=torch.uint8).to(dev)
    sf_rows = (R + gr - 1) // gr
    if sf_dtype == torch.int32:
        sf_u8 = torch.randint(120, 134, (sf_rows, C // 32), generator=g, dtype=torch.uint8)
        sf = sf_u8.view(torch.int32).to(dev)
    else:
        sf = torch.randint(120, 134, (sf_rows, C // 32), generator=g, dtype=torch.uint8).to(dev)

    got = mp31.dequant_fp4_2d_musa(q, sf, gr, 32)
    assert got is not None and got.shape == (R, C) and got.dtype == torch.bfloat16

    old = os.environ.get("DEEPINFER_MUSA_DISABLE_MP31_CU")
    os.environ["DEEPINFER_MUSA_DISABLE_MP31_CU"] = "1"
    try:
        ref = dg._dequant((q, sf), gr, 32, torch.bfloat16)
    finally:
        if old is None:
            os.environ.pop("DEEPINFER_MUSA_DISABLE_MP31_CU", None)
        else:
            os.environ["DEEPINFER_MUSA_DISABLE_MP31_CU"] = old

    assert torch.equal(got.cpu(), ref.cpu())


@pytest.mark.parametrize("R,C,gr,gc,sf_dtype,col_major_sf", [
    (5120, 5120, 128, 128, torch.int32, False),
    (4096, 5120, 32, 32, torch.int32, False),
    (1, 5120, 1, 32, torch.int32, True),
    (6, 5120, 1, 32, torch.int32, True),
    (16, 128, 1, 32, torch.uint8, False),
])
def test_mp31_dequant_fp8_parity(dev, R, C, gr, gc, sf_dtype, col_major_sf):
    g = torch.Generator().manual_seed(202 + R + C + gr + gc)
    x = torch.randn((R, C), generator=g, dtype=torch.bfloat16) * 2.0
    q = x.clamp(-400, 400).to(torch.float8_e4m3fn).to(dev)
    sf_rows = (R + gr - 1) // gr
    sf_cols = (C + gc - 1) // gc
    if sf_dtype == torch.int32:
        assert sf_cols % 4 == 0
        raw_u8 = torch.randint(122, 132, (sf_rows, sf_cols), generator=g, dtype=torch.uint8)
        sf_dense = raw_u8.view(torch.int32).to(dev)
        if col_major_sf:
            m_pad = ((R + 3) // 4) * 4
            sf = torch.empty((sf_dense.shape[1], m_pad), dtype=torch.int32, device=dev).mT
            sf[:R].copy_(sf_dense)
            sf = sf[:R]
        else:
            sf = sf_dense
    else:
        sf = torch.randint(122, 132, (sf_rows, sf_cols), generator=g, dtype=torch.uint8).to(dev)

    got = mp31.dequant_fp8_2d_musa(q, sf, gr, gc)
    assert got is not None and got.shape == (R, C) and got.dtype == torch.bfloat16

    old = os.environ.get("DEEPINFER_MUSA_DISABLE_MP31_CU")
    os.environ["DEEPINFER_MUSA_DISABLE_MP31_CU"] = "1"
    try:
        ref = dg._dequant((q, sf), gr, gc, torch.bfloat16)
    finally:
        if old is None:
            os.environ.pop("DEEPINFER_MUSA_DISABLE_MP31_CU", None)
        else:
            os.environ["DEEPINFER_MUSA_DISABLE_MP31_CU"] = old

    assert torch.equal(got.cpu(), ref.cpu())


@pytest.mark.parametrize("E,N,K,counts", [
    (32, 3072, 5120, [0, 1, 0, 2, 0, 3]),
    (32, 5120, 1536, [2, 0, 4, 0, 1]),
    (8, 256, 512, [0, 0, 0, 0, 0, 0, 0, 0]),
    (8, 256, 512, [6, 4, 0, 10, 2, 8, 4, 6]),
])
def test_mp31_m_grouped_mxfp4_gemv_parity(dev, E, N, K, counts):
    g = torch.Generator().manual_seed(303 + E + N + K + sum(counts))
    full_counts = list(counts) + [0] * (E - len(counts))
    psum = torch.tensor(full_counts, dtype=torch.int32, device=dev).cumsum(0).to(torch.int32)
    M = int(psum[-1].item())
    a = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(dev) if M > 0 else torch.empty((0, K), dtype=torch.bfloat16, device=dev)
    bq = torch.randint(0, 256, (E, N, K // 2), generator=g, dtype=torch.uint8).to(dev)
    b_sf = torch.randint(123, 130, (E, N, K // 32), generator=g, dtype=torch.uint8).view(torch.int32).to(dev)
    d = torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
    d_ref = torch.zeros((M, N), dtype=torch.bfloat16, device=dev)

    dg.m_grouped_fp8_fp4_gemm_nt_contiguous(a, (bq, b_sf), d, psum, recipe_b=(1, 32), use_psum_layout=True)

    old = os.environ.get("DEEPINFER_MUSA_DISABLE_MP31_CU")
    os.environ["DEEPINFER_MUSA_DISABLE_MP31_CU"] = "1"
    try:
        dg.m_grouped_fp8_fp4_gemm_nt_contiguous(a, (bq, b_sf), d_ref, psum, recipe_b=(1, 32), use_psum_layout=True)
    finally:
        if old is None:
            os.environ.pop("DEEPINFER_MUSA_DISABLE_MP31_CU", None)
        else:
            os.environ["DEEPINFER_MUSA_DISABLE_MP31_CU"] = old

    if M > 0:
        assert _cos(d, d_ref) >= 0.9999


@pytest.mark.parametrize("M,N,K,gn,gk", [
    (1, 5120, 5120, 128, 128),
    (1, 3072, 5120, 32, 32),
    (4, 5120, 1536, 1, 32),
    (8, 2048, 5120, 32, 128),
])
def test_mp31_fp8_block_gemv_parity(dev, M, N, K, gn, gk):
    g = torch.Generator().manual_seed(404 + M + N + K + gn + gk)
    a_raw = (torch.randn((M, K), generator=g) * 0.5).clamp(-200, 200).to(torch.float8_e4m3fn).to(dev)
    a_sf = torch.randint(124, 129, (M, (K // gk)), generator=g, dtype=torch.uint8).view(torch.int32).to(dev)
    bq = (torch.randn((N, K), generator=g) * 0.5).clamp(-200, 200).to(torch.float8_e4m3fn).to(dev)
    sf_rows = (N + gn - 1) // gn
    sf_cols = K // gk
    if sf_cols % 4 == 0:
        b_sf = torch.randint(124, 129, (sf_rows, sf_cols), generator=g, dtype=torch.uint8).view(torch.int32).to(dev)
    else:
        b_sf = torch.randint(124, 129, (sf_rows, sf_cols), generator=g, dtype=torch.uint8).to(dev)
    d = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    d_ref = torch.empty((M, N), dtype=torch.bfloat16, device=dev)

    dg.fp8_fp4_gemm_nt((a_raw, a_sf), (bq, b_sf), d, recipe=(1, gn, gk))

    old = os.environ.get("DEEPINFER_MUSA_DISABLE_MP31_CU")
    os.environ["DEEPINFER_MUSA_DISABLE_MP31_CU"] = "1"
    try:
        dg.fp8_fp4_gemm_nt((a_raw, a_sf), (bq, b_sf), d_ref, recipe=(1, gn, gk))
    finally:
        if old is None:
            os.environ.pop("DEEPINFER_MUSA_DISABLE_MP31_CU", None)
        else:
            os.environ["DEEPINFER_MUSA_DISABLE_MP31_CU"] = old

    assert _cos(d, d_ref) >= 0.9999
