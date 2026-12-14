# SPDX-License-Identifier: Apache-2.0
"""Round 3 MUSA unit, bitwise-parity, zero-copy layout, and Prefill microbenchmark tests."""
from __future__ import annotations

import os
import time
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer import PLATFORM  # noqa: E402,F401
import tile_kernels  # noqa: E402
from deepinfer.model_executor.layers.tilelang_ops import ops  # noqa: E402,F401
from deepinfer.model_executor.layers.tilelang_ops.cache_common import (  # noqa: E402
    V41_FORMAT,
    V41_FP4_FORMAT,
    alloc_kv_cache,
)
from deepinfer.model_executor.layers.tilelang_ops.fused_transform import (  # noqa: E402
    CastArgs,
    HadamardArgs,
    KVCacheOutArgs,
    NormArgs,
    RopeArgs,
    fused_norm_rope_hadamard_cast_store_kvcache,
)
from deepinfer.model_executor.layers.tilelang_ops.norm import norm  # noqa: E402
from deepinfer.model_executor.layers.tilelang_ops.store_kv_cache import store_kv_cache  # noqa: E402
from deepinfer.musa_ops.kernels import mp31_gemm_musa, sparse_mla_musa  # noqa: E402
from deepinfer.musa_ops.kernels.mxfp4_grouped_triton_musa import m_grouped_mxfp4_gemm_triton  # noqa: E402
from deepinfer.musa_ops.shims import deep_gemm_shim as dg  # noqa: E402
from deepinfer.musa_ops.shims import flash_mla_shim as fm  # noqa: E402
from tests.musa.test_flash_mla_fp4_layout import _pack_v41_fp4_cache  # noqa: E402
from tests.musa.test_flash_mla_shim import _make_v41_fp8_cache, _ref_attn  # noqa: E402
from tests.musa.test_norm_musa import _poison_allocator  # noqa: E402


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.cpu().float().reshape(-1),
        b.cpu().float().reshape(-1),
        dim=0,
    ).item()


@pytest.fixture(scope="module")
def dev() -> torch.device:
    if not torch.musa.is_available():
        pytest.skip("torch.musa not available")
    torch.musa.set_device(0)
    return torch.device("musa", torch.musa.current_device())


def _make_col_major_i32_sf(shape: tuple[int, ...], dev: torch.device, seed: int) -> torch.Tensor:
    """Allocate int32 exponent SF with transposed inner dims so stride(-1) != 1."""
    torch.manual_seed(seed)
    trans_shape = (*shape[:-2], shape[-1], shape[-2])
    raw = torch.randint(123, 131, trans_shape, dtype=torch.int32, device=dev)
    b0 = raw & 0xFF
    b1 = (torch.randint(123, 131, trans_shape, dtype=torch.int32, device=dev) & 0xFF) << 8
    b2 = (torch.randint(123, 131, trans_shape, dtype=torch.int32, device=dev) & 0xFF) << 16
    b3 = (torch.randint(123, 131, trans_shape, dtype=torch.int32, device=dev) & 0xFF) << 24
    packed = b0 | b1 | b2 | b3
    sf = packed.transpose(-2, -1)
    assert sf.stride(-1) != 1 and tuple(sf.shape) == tuple(shape)
    return sf


@pytest.mark.parametrize("tk1,tk2,use_sink", [(16, 0, False), (160, 0, True), (96, 96, True), (576, 0, False)])
def test_flash_mla_sparse_decode_modes_and_splits(dev: torch.device, monkeypatch, tk1: int, tk2: int, use_sink: bool) -> None:
    B, H_q, D, bs = 3, 64, 512, 32
    nb = max(8, ((tk1 + bs - 1) // bs) + 2)
    torch.manual_seed(17 + tk1 + tk2)
    q = torch.randn((B, 1, H_q, D), dtype=torch.bfloat16, device=dev) * 0.5
    sink = torch.linspace(-1.5, 1.5, H_q, dtype=torch.float32, device=dev) if use_sink else None

    # Mode 0 (BF16), Mode 1 (528B V41_FORMAT), Mode 2 (288B V41_FP4_FORMAT)
    kc_bf16 = torch.randn((nb, bs, 1, D), dtype=torch.bfloat16, device=dev) * 0.4
    kc_fp8, _ = _make_v41_fp8_cache(torch.randn((nb * bs, 1, D), dtype=torch.bfloat16, device=dev) * 0.4, bs, dev)
    kc_fp4, _ = _pack_v41_fp4_cache(torch.randn((nb * bs, 1, D), dtype=torch.bfloat16, device="cpu") * 0.4, bs, dev)

    def _rand_idx(tk: int) -> torch.Tensor:
        idx = torch.randint(0, nb * bs, (B, 1, tk), dtype=torch.int32, device=dev)
        idx[1, 0, tk // 2 :] = -1
        idx[2, 0, :] = -1  # all -1 row
        return idx

    idx1 = _rand_idx(tk1)
    tlen1 = torch.tensor([max(1, tk1 - 3), tk1 // 3, 0], dtype=torch.int32, device=dev)
    cases = [
        ("bf16", kc_bf16, idx1, tlen1, None, None, None),
        ("fp8", kc_fp8, idx1, tlen1, None, None, None),
        ("fp4", kc_fp4, idx1, tlen1, None, None, None),
    ]
    if tk2 > 0:
        idx2 = _rand_idx(tk2)
        tlen2 = torch.tensor([tk2 // 2, tk2, 0], dtype=torch.int32, device=dev)
        cases.append(("dual_528_288", kc_fp8, idx1, tlen1, kc_fp4, idx2, tlen2))

    for tag, kc1, i1, l1, kc2, i2, l2 in cases:
        out_fast, lse_fast = fm.flash_mla_with_kvcache(
            q, kc1, head_dim_v=D, softmax_scale=D**-0.5,
            indices=i1, topk_length=l1, attn_sink=sink,
            extra_k_cache=kc2, extra_indices_in_kvcache=i2, extra_topk_length=l2,
        )
        # Direct wrapper call check ensures native .mu path was eligible
        out_chk = torch.empty((B, H_q, D), dtype=torch.bfloat16, device=dev)
        lse_chk = torch.empty((B, H_q), dtype=torch.float32, device=dev)
        assert mp31_gemm_musa.flash_mla_sparse_decode_musa(
            q.reshape(B, H_q, D), kc1, i1.reshape(B, tk1), l1,
            kc2, None if i2 is None else i2.reshape(B, tk2), l2,
            D**-0.5, sink, out_chk, lse_chk,
        ), f"{tag} expected native .mu path"

        with monkeypatch.context() as mp:
            mp.setenv("DEEPINFER_MUSA_FAST_MLA_DECODE", "0")
            out_ref, lse_ref = fm.flash_mla_with_kvcache(
                q, kc1, head_dim_v=D, softmax_scale=D**-0.5,
                indices=i1, topk_length=l1, attn_sink=sink,
                extra_k_cache=kc2, extra_indices_in_kvcache=i2, extra_topk_length=l2,
            )

        assert _cos(out_fast, out_ref) >= 0.9995, f"{tag} cos drop"
        if not use_sink:
            assert torch.all(out_fast[2] == 0)
            assert torch.all(torch.isinf(lse_fast[2]))
            assert torch.allclose(lse_fast[:2], lse_ref[:2], atol=5e-3, rtol=5e-3)
        else:
            assert torch.allclose(lse_fast, lse_ref, atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_scatter_slots_musa_and_kv_store(dev: torch.device, monkeypatch, slot_dtype: torch.dtype) -> None:
    torch.manual_seed(29)
    bs, nb, n_tok, row_dim = 16, 6, 37, 528
    # Strided cache blocks
    backing_a = torch.full((nb, bs * row_dim + 64), 0x3C, dtype=torch.uint8, device=dev)
    backing_b = backing_a.clone()
    cache_a = backing_a[:, : bs * row_dim].as_strided((nb, bs, 1, row_dim), (bs * row_dim + 64, row_dim, row_dim, 1))
    cache_b = backing_b[:, : bs * row_dim].as_strided((nb, bs, 1, row_dim), (bs * row_dim + 64, row_dim, row_dim, 1))

    vals = torch.randint(0, 255, (n_tok, 1, row_dim), dtype=torch.uint8, device=dev)
    slots = torch.randperm(nb * bs, device=dev, dtype=slot_dtype)[:n_tok]
    slots[0], slots[11], slots[-1] = -1, -1, -5

    assert mp31_gemm_musa.scatter_slots_musa(cache_a, slots, vals, bs)
    for i, sl in enumerate(slots.tolist()):
        if sl >= 0:
            cache_b[sl // bs, sl % bs].copy_(vals[i])
    assert torch.equal(backing_a.cpu(), backing_b.cpu())

    # store_kv_cache shim integration
    kv = torch.randn((24, 512), dtype=torch.bfloat16, device=dev)
    sl2 = torch.arange(24, dtype=torch.int32, device=dev)
    sl2[3], sl2[17] = -1, -1
    c_fast = alloc_kv_cache(V41_FORMAT, 4, 16, device=dev).zero_()
    c_ref = c_fast.clone()
    store_kv_cache(kv, c_fast, sl2, layout=V41_FORMAT)
    with monkeypatch.context() as mp:
        mp.setenv("DEEPINFER_MUSA_DISABLE_MP31_CU", "1")
        store_kv_cache(kv, c_ref, sl2, layout=V41_FORMAT)
    assert torch.equal(c_fast.cpu(), c_ref.cpu())


@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("conjugate", [False, True])
def test_fused_norm_rope_hadamard_cast_store_musa_paths(dev: torch.device, monkeypatch, is_neox: bool, conjugate: bool) -> None:
    torch.manual_seed(41 + int(is_neox) + 2 * int(conjugate))
    N, D, bs = 11, 512, 16
    x = torch.randn((N, 1, D), dtype=torch.bfloat16, device=dev) * 0.6
    w = torch.randn((D,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    pos = torch.randint(0, 32, (N,), dtype=torch.int32, device=dev)
    cs = torch.randn((32, 64), dtype=torch.float32, device=dev)
    slots = torch.arange(N, dtype=torch.int32, device=dev)
    slots[2], slots[9] = -1, -1

    c_fast = alloc_kv_cache(V41_FORMAT, 4, bs, device=dev).zero_()
    c_ref = c_fast.clone()
    out_fast = torch.empty_like(x)
    out_ref = torch.empty_like(x)

    kw = dict(
        norm_args=NormArgs(w, 1e-6),
        rope_args=RopeArgs(pos, cs, 64, is_neox, 448, conjugate=conjugate),
        hadamard_args=HadamardArgs(1.0 / (D**0.5)),
        cast_args=CastArgs("e4m3", 32, True, "ue8m0"),
    )
    fused_norm_rope_hadamard_cast_store_kvcache(
        x, **kw, out_args=KVCacheOutArgs(c_fast, slots, out=out_fast, out_stage="cast_back"),
    )
    with monkeypatch.context() as mp:
        mp.setenv("DEEPINFER_MUSA_DISABLE_MP31_CU", "1")
        fused_norm_rope_hadamard_cast_store_kvcache(
            x, **kw, out_args=KVCacheOutArgs(c_ref, slots, out=out_ref, out_stage="cast_back"),
        )

    assert _cos(out_fast, out_ref) >= 0.9999
    assert torch.equal(c_fast.cpu(), c_ref.cpu())


@pytest.mark.parametrize("shape_3d", [False, True])
@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("d", [160, 512])
def test_rmsnorm_fp8_musa_all_paths(dev: torch.device, monkeypatch, shape_3d: bool, with_residual: bool, d: int) -> None:
    torch.manual_seed(73 + d + int(shape_3d) * 10 + int(with_residual))
    shape = (2, 7, d) if shape_3d else (7, d)
    M_tot = 14 if shape_3d else 7
    x = torch.randn(shape, dtype=torch.bfloat16, device=dev) * 0.5
    w = torch.randn((d,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    res = torch.randn(shape, dtype=torch.bfloat16, device=dev) * 0.3 if with_residual else None

    # TMA aligned col-major packed ue8m0 (covers non-4-multiple num_groups=5 at D=160)
    extra_backing = None
    extra_sf_out = None
    if not shape_3d and d == 512:
        block_m = 128
        extra_backing = torch.full((d // 128, block_m), -0x5A5A5A5B, dtype=torch.int32, device=dev)
        extra_sf_out = extra_backing.mT[:M_tot]

    _poison_allocator(dev)
    res_fast = norm(
        x, w, residual=res, eps=1e-6, fmt="e4m3", num_per_channels=32,
        out_scale=0.5, use_tma_aligned_col_major_sf=True, round_sf=True,
        use_packed_ue8m0=True, extra_sf_layout=("mega_moe" if extra_sf_out is not None else None),
        extra_sf_out=extra_sf_out, extra_sf_block_m=(128 if extra_sf_out is not None else 0), return_bf16=True,
    )
    extra_backing_ref = None if extra_backing is None else torch.full_like(extra_backing, -0x5A5A5A5B)
    extra_sf_ref = None if extra_backing_ref is None else extra_backing_ref.mT[:M_tot]
    with monkeypatch.context() as mp:
        mp.setenv("DEEPINFER_MUSA_DISABLE_MP31_CU", "1")
        res_ref = norm(
            x, w, residual=res, eps=1e-6, fmt="e4m3", num_per_channels=32,
            out_scale=0.5, use_tma_aligned_col_major_sf=True, round_sf=True,
            use_packed_ue8m0=True, extra_sf_layout=("mega_moe" if extra_sf_ref is not None else None),
            extra_sf_out=extra_sf_ref, extra_sf_block_m=(128 if extra_sf_ref is not None else 0), return_bf16=True,
        )

    # Unpack outputs depending on (residual is not None, return_bf16=True)
    if with_residual:
        ((q_f, sf_f), bf16_f), ro_f = res_fast
        ((q_r, sf_r), bf16_r), ro_r = res_ref
        assert torch.equal(ro_f.cpu(), ro_r.cpu())
    else:
        (q_f, sf_f), bf16_f = res_fast
        (q_r, sf_r), bf16_r = res_ref

    assert _cos(bf16_f, bf16_r) >= 0.99999
    assert torch.equal(q_f.contiguous().view(torch.uint8).cpu(), q_r.contiguous().view(torch.uint8).cpu())
    assert torch.equal(sf_f.contiguous().view(torch.uint8).cpu(), sf_r.contiguous().view(torch.uint8).cpu())
    if d == 160:
        # Tail bytes 5..7 in packed ue8m0 words must be zero.
        tail = sf_f.contiguous().view(torch.uint8).cpu()[..., 5:]
        assert torch.equal(tail, torch.zeros_like(tail))
    if extra_backing is not None and extra_backing_ref is not None:
        assert torch.equal(extra_backing.cpu(), extra_backing_ref.cpu())

    # Also test row-major fp32 sf
    if d == 512:
        res_fp32 = norm(
            x, w, residual=res, eps=1e-6, fmt="e4m3", num_per_channels=32,
            use_tma_aligned_col_major_sf=False, round_sf=False, use_packed_ue8m0=False,
        )
        with monkeypatch.context() as mp:
            mp.setenv("DEEPINFER_MUSA_DISABLE_MP31_CU", "1")
            ref_fp32 = norm(
                x, w, residual=res, eps=1e-6, fmt="e4m3", num_per_channels=32,
                use_tma_aligned_col_major_sf=False, round_sf=False, use_packed_ue8m0=False,
            )
        (qf32, sf32) = res_fp32[0] if with_residual else res_fp32
        (qr32, sr32) = ref_fp32[0] if with_residual else ref_fp32
        assert _cos(qf32.float(), qr32.float()) >= 0.9999
        assert torch.allclose(sf32.cpu(), sr32.cpu(), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("use_tma_col,use_packed,pad_zero", [
    (False, False, True),
    (True, False, True),
    (True, True, True),
    (False, True, True),
    (False, True, False),
])
def test_per_token_cast_fp8_ue8m0_and_bitwise_e4m3fn(dev: torch.device, monkeypatch, use_tma_col: bool, use_packed: bool, pad_zero: bool) -> None:
    torch.manual_seed(91)
    R, W = (7, 512) if not use_packed else (7, 160 if use_tma_col else 512)
    x = torch.randn((R, W), dtype=torch.bfloat16, device=dev) * 2.5
    fast = mp31_gemm_musa.per_token_cast_fp8_ue8m0_musa(x, use_tma_aligned_col_major_sf=use_tma_col, use_packed_ue8m0=use_packed, pad_zero=pad_zero)
    assert fast is not None
    fq, fsf = fast
    if pad_zero:
        with monkeypatch.context() as mp:
            mp.setenv("DEEPINFER_MUSA_DISABLE_MP31_CU", "1")
            rq, rsf = tile_kernels.quant.per_token_cast(
                x, "e4m3", 32,
                use_tma_aligned_col_major_sf=use_tma_col,
                round_sf=True,
                use_packed_ue8m0=use_packed,
            )
        assert torch.equal(fq.contiguous().view(torch.uint8).cpu(), rq.contiguous().view(torch.uint8).cpu())
        if use_packed:
            d_scale = W // 32
            assert torch.equal(fsf.contiguous().view(torch.uint8).cpu()[..., :d_scale], rsf.contiguous().view(torch.uint8).cpu()[..., :d_scale])
        else:
            assert torch.allclose(fsf.contiguous().cpu(), rsf.contiguous().cpu(), rtol=1e-5, atol=1e-7)

    # Bitwise E4M3FN check with known scale = 1.0 (column 0 set to 448.0 so amax = 448.0 => scale = 1.0)
    vals = torch.tensor([
        448.0, 0.0, -0.0, 2.0**-9, -2.0**-9, 7.0 * (2.0**-9), -7.0 * (2.0**-9), 2.0**-6,
        -2.0**-6, 0.125, -0.125, 1.0, -1.0, 1.5, 3.75, -3.75,
        12.25, -12.25, 255.0, -255.0, 447.0, -447.0, -448.0, 0.0625,
        0.5, -0.5, 2.0, -2.0, 32.0, -32.0, 64.0, -64.0,
    ], dtype=torch.float32, device=dev)
    xb = vals.unsqueeze(0).repeat(2, 1).to(torch.bfloat16)
    out = mp31_gemm_musa.per_token_cast_fp8_ue8m0_musa(xb, use_tma_aligned_col_major_sf=False, use_packed_ue8m0=True, pad_zero=False)
    assert out is not None
    got_q, _ = out
    ref_q = xb.to(torch.float8_e4m3fn)
    assert torch.equal(got_q.view(torch.uint8).cpu(), ref_q.view(torch.uint8).cpu())


@pytest.mark.parametrize("n_tok,rank", [(6, 0), (1100, 1), (6, 7)])
def test_ep_pack_route_gather_combine_musa_kernels(dev: torch.device, n_tok: int, rank: int) -> None:
    torch.manual_seed(111 + n_tok + rank)
    world, topk, n_local, H = 8, 4, 6, 128
    num_experts = world * n_local
    t_max = n_tok + 1
    local_t = n_tok
    x = torch.randn((local_t, H), dtype=torch.bfloat16, device=dev)
    sf = torch.randint(120, 132, (local_t, H // 32), dtype=torch.int32, device=dev)
    idx = torch.randint(0, num_experts, (local_t, topk), dtype=torch.int32, device=dev)
    idx[0, 1] = -1
    if rank == 7:
        # Force empty rank (total_mine == 0)
        idx.fill_(0)
    w = torch.rand((local_t, topk), dtype=torch.float32, device=dev)

    x_bytes = H * 2
    sf_bytes = (H // 32) * 4
    idx_bytes = topk * 4
    w_bytes = topk * 4
    align16 = lambda v: (v + 15) & ~15
    off_x = 0
    off_sf = align16(x_bytes)
    off_idx = off_sf + align16(sf_bytes)
    off_w = off_idx + align16(idx_bytes)
    row_bytes = off_w + align16(w_bytes)

    send_slab = torch.empty((t_max, row_bytes), dtype=torch.uint8, device=dev)
    assert mp31_gemm_musa.ep_pack_slab_musa(x, x_bytes, sf, sf_bytes, idx, topk, w, w_bytes, send_slab, row_bytes, off_x, off_sf, off_idx, off_w, local_t, t_max)
    # Check padded tail row index bytes are filled with 0xFF (-1)
    assert torch.all(send_slab[local_t:, off_idx : off_idx + idx_bytes] == 0xFF)

    # Simulate single-rank recv_slab for world=1 route plan test (total tokens = t_max)
    recv_slab = send_slab.unsqueeze(0).contiguous()
    n_slots = t_max * topk
    counts = torch.empty((n_local,), dtype=torch.int32, device=dev)
    tot_buf = torch.empty((1,), dtype=torch.int32, device=dev)
    ms_buf = torch.empty((n_slots,), dtype=torch.int64, device=dev)
    mt_buf = torch.empty((n_slots,), dtype=torch.int64, device=dev)
    blk_tmp = torch.empty((64 * n_local,), dtype=torch.int32, device=dev) if n_slots > 4096 else None
    assert mp31_gemm_musa.ep_route_plan_musa(
        recv_slab, off_idx, row_bytes, t_max, topk, rank, n_local, num_experts,
        counts, tot_buf, blk_tmp, ms_buf, mt_buf,
    )
    tot = int(tot_buf.item())

    all_idx = torch.full((t_max, topk), -1, dtype=torch.int64, device=dev)
    all_idx[:local_t] = idx.to(torch.int64)
    flat_exp = all_idx.reshape(-1)
    valid = (flat_exp >= 0) & (flat_exp < num_experts) & (torch.div(flat_exp, n_local, rounding_mode="floor") == rank)
    ref_slots = torch.nonzero(valid, as_tuple=False).reshape(-1)
    if ref_slots.numel() == 0:
        assert tot == 0
        return
    ref_local = flat_exp.index_select(0, ref_slots) - rank * n_local
    perm = torch.argsort(ref_local, stable=True)
    ref_slots = ref_slots.index_select(0, perm)
    ref_tok = torch.div(ref_slots, topk, rounding_mode="floor")
    ref_counts = torch.bincount(ref_local.index_select(0, perm), minlength=n_local).to(torch.int32)

    assert tot == int(ref_slots.numel())
    assert torch.equal(counts.cpu(), ref_counts.cpu())
    assert torch.equal(ms_buf[:tot].cpu(), ref_slots.cpu())
    assert torch.equal(mt_buf[:tot].cpu(), ref_tok.cpu())

    gx = torch.empty((tot, H), dtype=torch.bfloat16, device=dev)
    gsf = torch.empty((tot, H // 32), dtype=torch.int32, device=dev)
    gw = torch.empty((tot,), dtype=torch.float32, device=dev)
    assert mp31_gemm_musa.ep_gather_from_slab_musa(recv_slab, row_bytes, off_x, x_bytes, off_sf, sf_bytes, off_w, w_bytes, topk, ms_buf[:tot], mt_buf[:tot], gx, gsf, gw, tot)
    all_x = torch.cat([x, torch.zeros((1, H), dtype=torch.bfloat16, device=dev)], dim=0)
    all_sf = torch.cat([sf, torch.zeros((1, H // 32), dtype=torch.int32, device=dev)], dim=0)
    all_w = torch.cat([w, torch.zeros((1, topk), dtype=torch.float32, device=dev)], dim=0).reshape(-1)
    assert torch.equal(gx.cpu(), all_x.index_select(0, ref_tok).cpu())
    assert torch.equal(gsf.cpu(), all_sf.index_select(0, ref_tok).cpu())
    assert torch.equal(gw.cpu(), all_w.index_select(0, ref_slots).cpu())

    # Test combine scatter_add_f32 + finalize_bf16
    if t_max <= 16:
        partial = torch.empty((t_max, H), dtype=torch.float32, device=dev)
        assert mp31_gemm_musa.ep_combine_scatter_add_f32_musa(gx, mt_buf[:tot], partial)
        ref_partial = torch.zeros((t_max, H), dtype=torch.float32, device=dev)
        ref_partial.index_add_(0, ref_tok, gx.float())
        assert torch.allclose(partial.cpu(), ref_partial.cpu(), rtol=1e-5, atol=1e-5)

        bias = torch.randn((local_t, H), dtype=torch.bfloat16, device=dev)
        out_b = torch.empty((local_t, H), dtype=torch.bfloat16, device=dev)
        assert mp31_gemm_musa.ep_combine_finalize_bf16_musa(partial[:local_t].contiguous(), bias, out_b)
        assert torch.equal(out_b.cpu(), (partial[:local_t] + bias.float()).to(torch.bfloat16).cpu())


def test_col_major_int32_sf_zero_copy_parity(dev: torch.device) -> None:
    torch.manual_seed(149)
    M, N, K, E = 4, 128, 256, 3

    # 1. dequant_fp4_2d_musa & dequant_fp8_2d_musa with col-major int32 sf
    q4 = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev)
    sf4_col = _make_col_major_i32_sf((N, K // 128), dev, 151)
    d4_col = mp31_gemm_musa.dequant_fp4_2d_musa(q4, sf4_col, 1, 32)
    d4_row = mp31_gemm_musa.dequant_fp4_2d_musa(q4, sf4_col.contiguous(), 1, 32)
    assert d4_col is not None and d4_row is not None
    assert torch.equal(d4_col.cpu(), d4_row.cpu())

    q8 = (torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 2.0).to(torch.float8_e4m3fn)
    sf8_col = _make_col_major_i32_sf((N, K // 128), dev, 153)
    d8_col = mp31_gemm_musa.dequant_fp8_2d_musa(q8, sf8_col, 1, 32)
    d8_row = mp31_gemm_musa.dequant_fp8_2d_musa(q8, sf8_col.contiguous(), 1, 32)
    assert d8_col is not None and d8_row is not None
    assert torch.equal(d8_col.cpu(), d8_row.cpu())

    # 2. fp8_block_gemv_musa with col-major int32 sf
    a = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
    out_c, out_r = torch.empty((M, N), dtype=torch.bfloat16, device=dev), torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    assert mp31_gemm_musa.fp8_block_gemv_musa(a, q8, sf8_col, out_c, 1, 32)
    assert mp31_gemm_musa.fp8_block_gemv_musa(a, q8, sf8_col.contiguous(), out_r, 1, 32)
    assert _cos(out_c, out_r) >= 0.99999 and torch.equal(out_c.cpu(), out_r.cpu())

    # 3. m_grouped_mxfp4_gemv_musa with col-major int32 sf
    bq = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
    bsf_col = _make_col_major_i32_sf((E, N, K // 128), dev, 157)
    psum = torch.tensor([1, 1, M], dtype=torch.int32, device=dev)
    gc, gr = torch.empty((M, N), dtype=torch.bfloat16, device=dev), torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    assert mp31_gemm_musa.m_grouped_mxfp4_gemv_musa(a, bq, bsf_col, psum, gc)
    assert mp31_gemm_musa.m_grouped_mxfp4_gemv_musa(a, bq, bsf_col.contiguous(), psum, gr)
    assert torch.equal(gc.cpu(), gr.cpu())


@pytest.mark.parametrize("dv,use_sink", [(512, False), (448, True)])
def test_sparse_mla_fwd_triton_fused_bf16(dev: torch.device, dv: int, use_sink: bool) -> None:
    torch.manual_seed(171 + dv + int(use_sink))
    total_q, total_k, H_q, head_dim, tk = 6, 48, 64, 512, 16
    q = torch.randn((total_q, H_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    kv = torch.randn((total_k, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    idx = torch.randint(0, total_k, (total_q, tk), dtype=torch.int32, device=dev)
    idx[-1, :] = -1  # all -1 row
    tlen = torch.tensor([16, 8, 4, 12, 1, 0], dtype=torch.int32, device=dev)
    sink = torch.linspace(-1.0, 1.0, H_q, dtype=torch.float32, device=dev) if use_sink else None

    out, max_l, lse = sparse_mla_musa.flash_mla_sparse_fwd_triton(
        q, kv, idx, head_dim**-0.5, dv, attn_sink=sink, topk_length=tlen, finalize_fn=fm._finalize_attn,
    )
    assert out.dtype == torch.bfloat16 and out.shape == (total_q, H_q, dv)

    valid = (idx >= 0) & (idx < total_k) & (torch.arange(tk, device=dev).unsqueeze(0) < tlen.unsqueeze(1))
    k_g = kv[idx.clamp_min(0)].unsqueeze(2)
    ref_o, ref_l = _ref_attn(q, k_g, k_g[..., :dv], valid, head_dim**-0.5, sink=sink)
    assert _cos(out, ref_o) >= 0.9995
    assert torch.allclose(lse[:-1], ref_l[:-1], atol=5e-3, rtol=5e-3)
    if not use_sink:
        assert torch.all(out[-1] == 0) and torch.all(torch.isinf(lse[-1]))

    # num_cand == 0 empty boundary
    out0, _, lse0 = sparse_mla_musa.flash_mla_sparse_fwd_triton(
        q, kv, torch.empty((total_q, 0), dtype=torch.int32, device=dev), head_dim**-0.5, dv,
        attn_sink=sink, finalize_fn=fm._finalize_attn,
    )
    assert out0.shape == (total_q, H_q, dv) and lse0.shape == (total_q, H_q)


@pytest.mark.parametrize("expr", ["bhr,hdr->bhd", "bhd,hdr->bhr"])
@pytest.mark.parametrize("out_fp8_tuple", [False, True])
def test_fp8_einsum_fast_paths(dev: torch.device, monkeypatch, expr: str, out_fp8_tuple: bool) -> None:
    torch.manual_seed(211 + int(out_fp8_tuple))
    B, H, R, D = 6, 8, 128, 128
    in_last = R if expr == "bhr,hdr->bhd" else D
    out_last = D if expr == "bhr,hdr->bhd" else R

    a_raw = torch.randn((B, H, in_last), dtype=torch.bfloat16, device=dev) * 1.5
    aq_t, asf_t = tile_kernels.quant.per_token_cast(a_raw.reshape(B * H, in_last), "e4m3", 32, round_sf=True, use_packed_ue8m0=True)
    a = (aq_t.reshape(B, H, in_last), asf_t.reshape(B, H, -1))

    b_raw = torch.randn((H, D, R), dtype=torch.bfloat16, device=dev) * 0.8
    bq = b_raw.to(torch.float8_e4m3fn)
    bsf = torch.full((H, D // 32, R // 32), 1.0, dtype=torch.float32, device=dev)
    b = (bq, bsf)

    if out_fp8_tuple:
        packs = ((out_last // 32) + 3) // 4
        d_fast = (torch.empty((B, H, out_last), dtype=torch.float8_e4m3fn, device=dev), torch.empty((B, H, packs), dtype=torch.int32, device=dev))
        d_ref = (torch.empty_like(d_fast[0]), torch.empty_like(d_fast[1]))
    else:
        d_fast = torch.empty((B, H, out_last), dtype=torch.bfloat16, device=dev)
        d_ref = torch.empty_like(d_fast)

    dg.fp8_einsum(expr, a, b, d_fast, recipe=(1, 32, 32))
    with monkeypatch.context() as mp:
        mp.setenv("DEEPINFER_MUSA_FAST_EINSUM", "0")
        dg.fp8_einsum(expr, a, b, d_ref, recipe=(1, 32, 32))

    if out_fp8_tuple:
        dec_f = dg._dequant(d_fast, 1, 32, torch.float32)
        dec_r = dg._dequant(d_ref, 1, 32, torch.float32)
        assert _cos(dec_f, dec_r) >= 0.999
    else:
        assert _cos(d_fast, d_ref) >= 0.9995


def test_grouped_fp4_zero_copy_prefill_parity_and_bench(dev: torch.device, monkeypatch) -> None:
    # 1. Verify Triton grouped FP4 is disabled by default (prefill gate: .mu zero-copy is 2.7x-7.9x faster)
    torch.manual_seed(307)
    E, M, N, K = 6, 192, 128, 256
    a = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
    bq = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
    bsf_col = _make_col_major_i32_sf((E, N, K // 128), dev, 311)
    # Include empty experts (idx 1 == 40, idx 2 == 40, idx 4 == 192)
    m_indices = torch.tensor([40, 40, 110, 192, 192, 192], dtype=torch.int32, device=dev)

    d_tmp = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    assert m_grouped_mxfp4_gemm_triton(a, bq, bsf_col, m_indices, d_tmp) is False

    # 2. Verify zero-copy col-major & row-major int32 b_sf grouped FP4 GEMM parity vs fallback
    for sf_case, b_sf in (("col_major", bsf_col), ("row_major", bsf_col.contiguous())):
        d_fast = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        d_ref = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        dg.m_grouped_fp8_fp4_gemm_nt_contiguous(a, (bq, b_sf), d_fast, m_indices, use_psum_layout=True)
        with monkeypatch.context() as mp:
            mp.setenv("DEEPINFER_MUSA_DISABLE_MP31_CU", "1")
            dg.m_grouped_fp8_fp4_gemm_nt_contiguous(a, (bq, b_sf), d_ref, m_indices, use_psum_layout=True)
        assert _cos(d_fast, d_ref) >= 0.9999, f"zero-copy grouped fp4 parity failed on {sf_case}"

    # 3. Prefill shape parity & timing: E=48, N=4608, K=5120, M in (256, 1024, 4096)
    Eb, Nb, Kb = 48, 4608, 5120
    bq_b = torch.randint(0, 256, (Eb, Nb, Kb // 2), dtype=torch.uint8, device=dev)
    bsf_b = _make_col_major_i32_sf((Eb, Nb, Kb // 128), dev, 313)
    for Mb in (256, 1024, 4096):
        ab = torch.randn((Mb, Kb), dtype=torch.bfloat16, device=dev) * 0.25
        db_fast = torch.empty((Mb, Nb), dtype=torch.bfloat16, device=dev)
        db_ref = torch.empty((Mb, Nb), dtype=torch.bfloat16, device=dev)
        per_e = torch.zeros((Eb,), dtype=torch.int32, device=dev)
        for e in range(24):
            per_e[e * 2] = Mb // 24 + (1 if e < (Mb % 24) else 0)
        ps = torch.cumsum(per_e, dim=0, dtype=torch.int32)

        dg.m_grouped_fp8_fp4_gemm_nt_contiguous(ab, (bq_b, bsf_b), db_fast, ps, use_psum_layout=True)
        if Mb == 256:
            with monkeypatch.context() as mp:
                mp.setenv("DEEPINFER_MUSA_DISABLE_MP31_CU", "1")
                dg.m_grouped_fp8_fp4_gemm_nt_contiguous(ab, (bq_b, bsf_b), db_ref, ps, use_psum_layout=True)
            cos_b = _cos(db_fast, db_ref)
            assert cos_b >= 0.9999, f"prefill zero-copy parity cos={cos_b}"

        for _ in range(2):
            dg.m_grouped_fp8_fp4_gemm_nt_contiguous(ab, (bq_b, bsf_b), db_fast, ps, use_psum_layout=True)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            dg.m_grouped_fp8_fp4_gemm_nt_contiguous(ab, (bq_b, bsf_b), db_fast, ps, use_psum_layout=True)
        torch.musa.synchronize()
        fast_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
        print(f"\n[BENCH zero-copy E={Eb},M={Mb},N={Nb},K={Kb}] mu_mublas_ms={fast_ms:.3f}")
