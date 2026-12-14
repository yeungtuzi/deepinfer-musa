# SPDX-License-Identifier: Apache-2.0
"""Numerical & contract tests for Round 1 MUSA Triton HC/mHC kernels."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.musa_ops.kernels import mhc_triton_musa as mhc_tri  # noqa: E402
from deepinfer.musa_ops.shims import deep_gemm_shim as dg  # noqa: E402
from deepinfer.musa_ops.shims import tile_kernels_mhc_shim as mhc_shim  # noqa: E402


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
    return torch.device("musa", torch.musa.current_device())


@pytest.mark.parametrize("T,K,N,n_splits", [
    (1, 20480, 24, 16),
    (4, 20480, 24, 16),
    (17, 20480, 24, 16),
    (64, 20480, 24, 16),
    (256, 2048, 24, 1),
    (5, 64, 12, 4),
    (0, 64, 12, 4),
])
def test_tf32_hc_prenorm_gemm_musa_parity(dev, T, K, N, n_splits):
    g = torch.Generator().manual_seed(123 + T + N + n_splits)
    a = torch.randn((T, K), generator=g, dtype=torch.bfloat16).to(dev)
    b = torch.randn((N, K), generator=g, dtype=torch.float32).to(dev)
    if n_splits == 1:
        out_mul = torch.empty((T, N), dtype=torch.float32, device=dev)
        sqr_sum = torch.empty((T,), dtype=torch.float32, device=dev)
    else:
        out_mul = torch.empty((n_splits, T, N), dtype=torch.float32, device=dev)
        sqr_sum = torch.empty((n_splits, T), dtype=torch.float32, device=dev)
    dg.tf32_hc_prenorm_gemm(a, b, out_mul, sqr_sum, n_splits=n_splits)
    if T == 0:
        return
    af = a.float()
    ref_mul = af @ b.float().t()
    ref_sq = (af * af).sum(dim=-1)
    got_mul = out_mul if n_splits == 1 else out_mul.sum(dim=0)
    got_sq = sqr_sum if n_splits == 1 else sqr_sum.sum(dim=0)
    assert _cos(got_mul, ref_mul) >= 0.99999
    assert _cos(got_sq, ref_sq) >= 0.99999


@pytest.mark.parametrize("M", [2, 4, 8])
@pytest.mark.parametrize("repeat", [1, 10, 20])
@pytest.mark.parametrize("N", [1, 4, 17, 512])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_mhc_sinkhorn_triton_parity(dev, M, repeat, N, out_dtype):
    g = torch.Generator().manual_seed(900 + M * 17 + repeat + N)
    x = torch.randn((N, M, M), generator=g, dtype=torch.float32).to(dev) * 1.5
    out = torch.empty((N, M, M), dtype=out_dtype, device=dev)
    used = mhc_tri.mhc_sinkhorn_triton(x, out, repeat, 1e-6)
    assert used
    ref = mhc_shim._sinkhorn_body(x, repeat, 1e-6).to(out_dtype)
    tol = 1e-5 if out_dtype == torch.float32 else 2e-2
    assert _cos(out, ref) >= 0.99995
    assert float((out.cpu().float() - ref.cpu().float()).abs().max()) <= tol


@pytest.mark.parametrize("T,N,n_splits", [(1, 24, 16), (4, 24, 16), (17, 24, 4), (0, 24, 16)])
def test_mhc_reduce_partials_and_pre_split_triton(dev, T, N, n_splits):
    M = 4
    M3 = 2 * M + M * M
    assert N == M3
    g = torch.Generator().manual_seed(777 + T + n_splits)
    mul_spl = torch.randn((n_splits, T, 1, N), generator=g, dtype=torch.float32).to(dev)
    sq_spl = torch.rand((n_splits, T, 1), generator=g, dtype=torch.float32).to(dev) * 100.0 + 1.0
    out_mul = torch.empty((T, 1, N), dtype=torch.float32, device=dev)
    out_sq = torch.empty((T, 1), dtype=torch.float32, device=dev)
    out_norm = torch.empty((T, N), dtype=torch.float32, device=dev)

    used = mhc_tri.mhc_reduce_partials_and_rmsnorm_triton(
        mul_spl, sq_spl, out_mul, out_sq, out_norm, rms_group_size=20480, rms_eps=1e-6, n_splits=n_splits
    )
    assert used
    if T > 0:
        ref_sq = sq_spl.sum(dim=0)
        ref_mul = mul_spl.sum(dim=0)
        rstd = torch.rsqrt(ref_sq / 20480.0 + 1e-6)
        ref_norm = (ref_mul * rstd.unsqueeze(-1)).sum(dim=-2)
        assert float((out_sq.cpu() - ref_sq.cpu()).abs().max()) < 1e-4
        assert float((out_mul.cpu() - ref_mul.cpu()).abs().max()) < 1e-4
        assert float((out_norm.cpu() - ref_norm.cpu()).abs().max()) < 5e-5
        assert _cos(out_norm, ref_norm) >= 0.999999

    sc = torch.randn((3,), generator=g, dtype=torch.float32).to(dev)
    bs = torch.randn((M3,), generator=g, dtype=torch.float32).to(dev)
    pre_t = torch.empty((T, M), dtype=torch.float32, device=dev)
    post_t = torch.empty((T, M), dtype=torch.float32, device=dev)
    comb_t = torch.empty((T, M * M), dtype=torch.float32, device=dev)
    used_split = mhc_tri.mhc_pre_split_mixes_triton(out_norm, sc, bs, pre_t, post_t, comb_t, 2.0, 1e-4)
    assert used_split
    if T > 0:
        rp, rpo, rc = mhc_shim._split_mixes(out_norm, sc, bs, M, 2.0, 1e-4)
        assert float((pre_t.cpu() - rp.cpu()).abs().max()) < 1e-5
        assert float((post_t.cpu() - rpo.cpu()).abs().max()) < 1e-5
        assert float((comb_t.cpu() - rc.cpu()).abs().max()) < 1e-5
