# SPDX-License-Identifier: Apache-2.0
"""T13N: max_seqlen_k / max_context_len width, -inf padding, packed int32 sf, and bounded memory."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.model_executor.layers.tilelang_ops.musa.core_ops import candidate_block_max_tl  # noqa: E402
from deepinfer.musa_ops.shims import deep_gemm_shim as dg  # noqa: E402
from deepinfer.musa_ops.shims.deep_select_shim import topk  # noqa: E402


@pytest.fixture(scope="module")
def dev():
    if not torch.musa.is_available():
        pytest.skip("torch.musa not available")
    return torch.device("musa", 0)


def _mk_dense(T: int, H: int, D: int, K: int, dev: torch.device, byte_val: int | None = None):
    g = torch.Generator(device="cpu").manual_seed(7)
    if byte_val is None:
        qq = torch.randint(0, 120, (T, H, D), generator=g, dtype=torch.uint8).to(dev)
        kq = torch.randint(0, 120, (K, D), generator=g, dtype=torch.uint8).to(dev)
        w = torch.randn((T, H), generator=g, dtype=torch.bfloat16).to(dev)
    else:
        qq = torch.full((T, H, D), byte_val, dtype=torch.uint8, device=dev)
        kq = torch.full((K, D), byte_val, dtype=torch.uint8, device=dev)
        w = torch.full((T, H), -1.0, dtype=torch.bfloat16, device=dev)
    qsf = torch.full((T, H, D // 32), 127, dtype=torch.uint8, device=dev)
    ksf = torch.full((K, D // 32), 127, dtype=torch.uint8, device=dev)
    return (qq, qsf), (kq, ksf), w


def test_width_and_invalid_raises(dev):
    T, H, D, K = 2, 4, 128, 32
    q, kv, w = _mk_dense(T, H, D, K, dev)
    ks, ke = torch.tensor([0, 4], dtype=torch.int32, device=dev), torch.tensor([12, 24], dtype=torch.int32, device=dev)
    ref = dg.fp8_fp4_mqa_logits(q, kv, w, ks, ke, max_seqlen_k=0)
    out = dg.fp8_fp4_mqa_logits(q, kv, w, ks, ke, max_seqlen_k=64)
    assert ref.shape == (2, 20) and out.shape == (2, 64) and out.dtype == torch.bfloat16
    assert torch.equal(out[:, :20], ref) and not torch.isnan(out).any()
    assert bool((out[0, 12:].float() < -1e29).all()) and bool((out[1, 20:].float() < -1e29).all())
    with pytest.raises(ValueError, match="max_seqlen_k"):
        dg.fp8_fp4_mqa_logits(q, kv, w, ks, ke, max_seqlen_k=10)
    rec, blk = D // 2 + D // 32, 4
    cache = torch.randint(0, 8, (4, blk, 1, rec), dtype=torch.uint8, device=dev)
    bt = torch.tensor([[0, 1, -1], [2, 3, -1]], dtype=torch.int32, device=dev)
    lens = torch.tensor([[3], [6]], dtype=torch.int32, device=dev)
    dg._MQA_DIM[0] = D
    p_ref = dg.fp8_fp4_paged_mqa_logits(q[:2], cache, w[:2], lens, bt, torch.empty(0, dtype=torch.int32, device=dev), 6)
    p_out = dg.fp8_fp4_paged_mqa_logits(q[:2], cache, w[:2], lens, bt, torch.empty(0, dtype=torch.int32, device=dev), 32)
    assert p_out.shape == (2, 32) and torch.equal(p_out[:, :6], p_ref) and not torch.isnan(p_out).any()
    assert bool((p_out[0, 3:].float() < -1e29).all()) and bool((p_out[1, 6:].float() < -1e29).all())
    with pytest.raises(ValueError, match="max_context_len"):
        dg.fp8_fp4_paged_mqa_logits(q[:2], cache, w[:2], lens, bt, torch.empty(0, dtype=torch.int32, device=dev), 4)


def test_padding_excluded_from_topk(dev):
    T, H, D, K, W = 4, 4, 128, 32, 64
    q, kv, w = _mk_dense(T, H, D, K, dev, byte_val=0x38)
    ks, klen = torch.zeros(T, dtype=torch.int32, device=dev), torch.tensor([16, 12, 8, 20], dtype=torch.int32, device=dev)
    p_sum = dg.fp8_fp4_mqa_logits(q, kv, w, ks, klen, max_seqlen_k=W)
    _, idx = topk(p_sum, 8, sorted=True)
    for t in range(T):
        assert bool((idx[t] < klen[t]).all())
    polluted = p_sum.clone(); polluted[:, 20:] = 0.0
    assert bool((topk(polluted, 8, sorted=True)[1][0] >= 20).any())
    bs, vb = torch.empty((T, W // 8), dtype=torch.bfloat16, device=dev), torch.empty((T,), dtype=torch.int32, device=dev)
    candidate_block_max_tl(W, 8)(p_sum, klen, bs, vb)
    c_out = torch.empty((T, 4), dtype=torch.int32, device=dev)
    topk(bs, 4, sorted=False, end=vb, indices_type=torch.int32, sorted_index=True, output_idx=c_out, idx_oob_fill_value=-1, return_value=False)
    for t in range(T):
        assert bool((c_out[t][c_out[t] >= 0] < vb[t]).all())


def test_packed_int32_sf_h32(dev):
    T, H, D, K, W = 512, 32, 128, 256, 512
    g = torch.Generator(device="cpu").manual_seed(19)
    qq = torch.randint(-128, 128, (T, H, D // 2), generator=g, dtype=torch.int8).to(dev)
    kq = torch.randint(-128, 128, (K, D // 2), generator=g, dtype=torch.int8).to(dev)
    q_u8 = torch.randint(124, 130, (T, H, 4), generator=g, dtype=torch.uint8).to(dev)
    k_u8 = torch.randint(124, 130, (K, 4), generator=g, dtype=torch.uint8).to(dev)
    q_i32 = (q_u8.to(torch.int32) << torch.tensor([0, 8, 16, 24], device=dev)).sum(-1).to(torch.int32)
    k_i32 = (k_u8.to(torch.int32) << torch.tensor([0, 8, 16, 24], device=dev)).sum(-1).to(torch.int32)
    w = torch.randn((T, H), generator=g, dtype=torch.bfloat16).to(dev)
    ks, ke = torch.zeros(T, dtype=torch.int32, device=dev), torch.full((T,), K, dtype=torch.int32, device=dev)
    dg._MQA_DIM[0] = None
    out_u8 = dg.fp8_fp4_mqa_logits((qq, q_u8), (kq, k_u8), w, ks, ke, max_seqlen_k=W)
    out_i32 = dg.fp8_fp4_mqa_logits((qq, q_i32), (kq, k_i32), w, ks, ke, max_seqlen_k=W)
    assert out_i32.shape == (T, W) and torch.equal(out_i32, out_u8)


def test_large_peak_memory(dev):
    T, H, D, K, W = 8192, 8, 128, 16384, 16384
    qq, qsf = torch.full((T, H, D // 2), 0x11, dtype=torch.uint8, device=dev), torch.full((T, H, D // 32), 127, dtype=torch.uint8, device=dev)
    kq, ksf = torch.full((K, D // 2), 0x11, dtype=torch.uint8, device=dev), torch.full((K, D // 32), 127, dtype=torch.uint8, device=dev)
    w = torch.ones((T, H), dtype=torch.bfloat16, device=dev)
    ks = torch.zeros(T, dtype=torch.int32, device=dev); ks[1:] = 1
    ke = torch.full((T,), K, dtype=torch.int32, device=dev)
    torch.musa.synchronize(dev); torch.musa.empty_cache(); torch.musa.reset_peak_memory_stats(dev)
    before = torch.musa.memory_allocated(dev)
    out = dg.fp8_fp4_mqa_logits((qq, qsf), (kq, ksf), w, ks, ke, max_seqlen_k=W)
    torch.musa.synchronize(dev)
    peak_delta = torch.musa.max_memory_allocated(dev) - before
    print(f"[T13N] large (T={T}, W={W}) peak_delta={peak_delta / 2**20:.1f} MiB")
    assert out.shape == (T, W) and out.dtype == torch.bfloat16
    assert peak_delta <= 1.5 * 1024**3, f"peak_delta={peak_delta / 2**30:.2f} GiB > 1.5 GiB"
