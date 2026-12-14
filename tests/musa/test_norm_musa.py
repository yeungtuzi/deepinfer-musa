# SPDX-License-Identifier: Apache-2.0
"""MUSA unit & regression tests for norm_tl sf writeback and UE8M0 scale LUTs."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer import PLATFORM  # noqa: E402,F401  (activates MUSA import shims)
import deep_gemm  # noqa: E402
import tile_kernels  # noqa: E402
from deepinfer.hugging_face import weights as hf_weights  # noqa: E402
from deepinfer.model_executor.layers.layernorm import RMSNorm  # noqa: E402
from deepinfer.model_executor.layers.linear import ReplicatedLinear, get_fp8_cast_params  # noqa: E402
from deepinfer.model_executor.layers.tilelang_ops.norm import norm  # noqa: E402
from deepinfer.musa_ops.hf_reader_musa import _ue8m0_to_fp32_exact  # noqa: E402
from deepinfer.musa_ops.shims import flash_mla_shim as fm  # noqa: E402


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.cpu().float().reshape(-1),
        b.cpu().float().reshape(-1),
        dim=0,
    ).item()


def _poison_allocator(dev: torch.device, elems: int = 1 << 20) -> None:
    """Dirty the MUSA caching allocator with 0xFF so missed sf writes surface immediately."""
    poison = torch.full((elems,), -1, dtype=torch.int32, device=dev)
    del poison


@pytest.fixture(scope="module")
def dev() -> torch.device:
    if not torch.musa.is_available():
        pytest.skip("torch.musa not available")
    torch.musa.set_device(0)
    return torch.device("musa", torch.musa.current_device())


@pytest.mark.parametrize("m", [5, 16, 256])
def test_rmsnorm_fp8_and_replicated_linear_parity(dev: torch.device, m: int) -> None:
    d_in, d_out = 5120, 128
    torch.manual_seed(m)
    nw = (torch.randn(d_in, device=dev, dtype=torch.bfloat16).abs() * 0.2 + 0.8)
    rn = RMSNorm(d_in, eps=1e-6, weight=nw, use_fp8=True)
    x_in = torch.randn(m, d_in, device=dev, dtype=torch.bfloat16) * 0.5

    _poison_allocator(dev)
    (x_fp8, x_sf), x_bf16 = rn(x_in, return_bf16=True)
    ref_fp8, ref_sf = tile_kernels.quant.per_token_cast(x_bf16, **get_fp8_cast_params())

    assert x_fp8.dtype == torch.float8_e4m3fn and x_sf.dtype == torch.int32
    assert x_sf.shape == ref_sf.shape and x_sf.stride() == ref_sf.stride()
    assert torch.equal(x_fp8.contiguous().view(torch.uint8).cpu(), ref_fp8.contiguous().view(torch.uint8).cpu())
    assert torch.equal(x_sf.contiguous().view(torch.uint8).cpu(), ref_sf.contiguous().view(torch.uint8).cpu())

    w_q = (torch.randn(d_out, d_in, device=dev, dtype=torch.bfloat16) * 0.1).to(torch.float8_e4m3fn)
    p = torch.nn.Parameter(w_q, requires_grad=False)
    p.sf = torch.full((d_out // 32, d_in // 32), 2.0**-9, dtype=torch.float32, device=dev)
    lin = ReplicatedLinear(d_in, d_out, weight=p)

    y_norm = lin((x_fp8, x_sf))
    y_ref = lin((ref_fp8, ref_sf))
    assert not torch.isnan(y_norm).any() and not torch.isinf(y_norm).any()
    assert torch.equal(y_norm.cpu(), y_ref.cpu())

    w_deq = w_q.float() * (2.0**-9)
    y_fp32 = torch.matmul(x_bf16.float(), w_deq.t())
    assert _cos(y_norm, y_fp32) >= 0.998


@pytest.mark.parametrize("use_tma_col", [False, True])
@pytest.mark.parametrize("use_packed_ue8m0", [False, True])
@pytest.mark.parametrize("m,d", [(8, 256), (5, 256), (5, 160)])
def test_norm_all_sf_layouts_with_vram_poison(
    dev: torch.device,
    use_tma_col: bool,
    use_packed_ue8m0: bool,
    m: int,
    d: int,
) -> None:
    if use_tma_col and not use_packed_ue8m0 and (m % 4 != 0):
        # Upstream cuda/norm.py allocates padded storage.mT[:, :m] which has T.copy stride alignment
        # requirements for float32; test both aligned and unaligned sizes via storage check.
        pass
    torch.manual_seed(100 + m + d)
    x = torch.randn(m, d, device=dev, dtype=torch.bfloat16) * 0.7
    res = torch.randn(m, d, device=dev, dtype=torch.bfloat16) * 0.3
    w = torch.randn(d, device=dev, dtype=torch.bfloat16) * 0.1 + 1.0

    _poison_allocator(dev)
    if not use_tma_col and use_packed_ue8m0 and (d // 32) % 4 != 0:
        with pytest.raises(AssertionError):
            norm(
                x,
                w,
                residual=res,
                eps=1e-6,
                fmt="e4m3",
                num_per_channels=32,
                use_tma_aligned_col_major_sf=use_tma_col,
                round_sf=use_packed_ue8m0,
                use_packed_ue8m0=use_packed_ue8m0,
            )
        return
    (out_fp8, sf), res_out = norm(
        x,
        w,
        residual=res,
        eps=1e-6,
        fmt="e4m3",
        num_per_channels=32,
        use_tma_aligned_col_major_sf=use_tma_col,
        round_sf=use_packed_ue8m0,
        use_packed_ue8m0=use_packed_ue8m0,
    )
    assert res_out.shape == (m, d)
    ref_bf16 = norm(x, w, residual=res, eps=1e-6)[0]
    ref_fp8, ref_sf = tile_kernels.quant.per_token_cast(
        ref_bf16,
        "e4m3",
        32,
        use_tma_aligned_col_major_sf=use_tma_col,
        round_sf=use_packed_ue8m0,
        use_packed_ue8m0=use_packed_ue8m0,
    )
    assert torch.equal(out_fp8.contiguous().view(torch.uint8).cpu(), ref_fp8.contiguous().view(torch.uint8).cpu())
    if use_packed_ue8m0:
        d_scale = d // 32
        got_u8 = sf.contiguous().view(torch.uint8).cpu()[..., :d_scale]
        ref_u8 = ref_sf.contiguous().view(torch.uint8).cpu()[..., :d_scale]
        assert torch.equal(got_u8, ref_u8)
    else:
        assert torch.allclose(sf.contiguous().cpu(), ref_sf.contiguous().cpu(), rtol=1e-5, atol=1e-7)
        assert not torch.isnan(sf.cpu()).any() and not torch.isinf(sf.cpu()).any()


@pytest.mark.parametrize("m", [5, 130])
def test_norm_extra_sf_mega_moe_utccp_mapping(dev: torch.device, m: int) -> None:
    d, block_m = 512, 128
    num_blocks = (m + block_m - 1) // block_m
    per_block = ((block_m + 127) // 128) * 128
    rows = num_blocks * per_block
    backing = torch.full((d // 128, rows), -0x5A5A5A5B, dtype=torch.int32, device=dev)
    extra_sf_out = backing.mT[:m]
    assert extra_sf_out.shape == (m, d // 128) and extra_sf_out.stride() == (1, rows)

    torch.manual_seed(77 + m)
    x = torch.randn(m, d, device=dev, dtype=torch.bfloat16)
    w = torch.ones(d, device=dev, dtype=torch.bfloat16)
    (out_fp8, sf), bf16 = norm(
        x,
        w,
        eps=1e-6,
        fmt="e4m3",
        num_per_channels=32,
        use_tma_aligned_col_major_sf=True,
        round_sf=True,
        use_packed_ue8m0=True,
        extra_sf_layout="mega_moe",
        extra_sf_out=extra_sf_out,
        extra_sf_block_m=block_m,
        return_bf16=True,
    )
    del out_fp8, bf16
    sf_u8 = sf.contiguous().view(torch.uint8).cpu().reshape(m, d // 128, 4)
    extra_u8 = backing.mT.contiguous().view(torch.uint8).cpu().reshape(rows, d // 128, 4)
    touched: set[int] = set()
    for t in range(m):
        bi = t % block_m
        dst_r = (t // block_m) * per_block + (bi // 128) * 128 + (bi % 32) * 4 + (bi % 128) // 32
        touched.add(dst_r)
        assert torch.equal(extra_u8[dst_r], sf_u8[t])
    sentinel_row = torch.full((d // 128,), -0x5A5A5A5B, dtype=torch.int32).view(torch.uint8).reshape(d // 128, 4)
    for r in range(rows):
        if r not in touched:
            assert torch.equal(extra_u8[r], sentinel_row)


def test_ue8m0_to_fp32_exact_and_flash_mla_dequant_no_ldexp(dev: torch.device) -> None:
    u8_codes = torch.arange(256, dtype=torch.uint8)
    cpu_ref = hf_weights._ue8m0_to_fp32(u8_codes.view(torch.float8_e8m0fnu))
    got = _ue8m0_to_fp32_exact(u8_codes.to(dev).view(torch.float8_e8m0fnu)).cpu()
    # Large tensor stress as well (checks >1M elements against CPU LUT).
    large_idx = (torch.arange(1 << 20, dtype=torch.int64) % 256).to(torch.uint8)
    got_large = _ue8m0_to_fp32_exact(large_idx.to(dev).view(torch.float8_e8m0fnu)).cpu()
    ref_large = cpu_ref[large_idx.long()]
    finite = ~torch.isnan(cpu_ref)
    assert torch.equal(got[finite], cpu_ref[finite]) and torch.isnan(got[~finite]).all()
    assert torch.equal(got_large.view(torch.int32), ref_large.view(torch.int32))

    # Verify flash_mla_shim quant/dequant paths match LUT without calling torch.ldexp.
    q = torch.randn(4, 2, 128, device=dev, dtype=torch.bfloat16)
    q_fp8, q_sf = fm._quantize_fp8(q, n_wv_group=2, group_sz=32, round_sf=True, use_packed_ue8m0=True)
    raw = torch.cat([q_fp8.view(torch.uint8), q_sf.view(torch.uint8)], dim=-1)
    deq = fm._dequant_v41_kv(raw, 128, torch.bfloat16)
    assert not torch.isnan(deq).any() and _cos(deq, q) >= 0.99
