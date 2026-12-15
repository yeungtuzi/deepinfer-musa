# SPDX-License-Identifier: Apache-2.0
"""Round 11 MUSA native kernel parity & edge-case tests for non-graph Decode ops."""

import pytest
import torch

torch_musa = pytest.importorskip("torch_musa")

import deepinfer.model_executor.layers.tilelang_ops.ops as _ops_mod  # noqa: F401
from deepinfer.model_executor.layers.tilelang_ops import ops
from deepinfer.model_executor.layers.tilelang_ops.common import DRAFT_POS_HASH_MUL
from deepinfer.model_executor.layers.tilelang_ops.gather_engram_tokens_zos import gather_engram_tokens_zos_ref
from deepinfer.model_executor.layers.tilelang_ops.gather_input_ids_zos import gather_input_ids_zos_ref
from deepinfer.model_executor.layers.tilelang_ops.musa.spec_ops import (
    gather_engram_tokens_zos_host,
    gather_input_ids_zos_host,
    get_accept_result_host,
)
from deepinfer.model_executor.layers.tilelang_ops.prepare_v4_decode_metadata import prepare_v4_decode_metadata_ref
from deepinfer.model_executor.layers.tilelang_ops.sampler import (
    expand_sampling_params_ref,
    map_lookup_ref,
    prepare_verification_metadata_ref,
)
from deepinfer.musa_ops.kernels.mp31_gemm_musa import fused_sample_greedy_fast_musa

DEV = "musa:0"


def _build_compact_bts(seqlens_k: torch.Tensor, min_ratio: int, cmin_tpb: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    rows = []
    offsets = [0]
    next_blk = 10
    max_blks = 0
    for sk in seqlens_k.tolist():
        cn_k = (int(sk) + min_ratio - 1) // min_ratio
        n_blk = max((cn_k + cmin_tpb - 1) // cmin_tpb, 1)
        blks = list(range(next_blk, next_blk + n_blk))
        next_blk += n_blk + 3
        rows.extend(blks)
        offsets.append(len(rows))
        max_blks = max(max_blks, n_blk)
    return (
        torch.tensor(rows, dtype=torch.int32, device=DEV),
        torch.tensor(offsets, dtype=torch.int32, device=DEV),
        max_blks,
    )


@pytest.mark.parametrize(
    "n_seq,max_seqlen_q,has_placeholder,row_pad,use_ca,pass_bt_out",
    [
        (1, 1, False, 0, True, True),
        (4, 4, True, 64, True, True),
        (17, 3, True, 32, True, False),
        (8, 2, False, 0, False, True),
    ],
)
def test_round11_prepare_v4_decode_metadata_parity(
    monkeypatch, n_seq, max_seqlen_q, has_placeholder, row_pad, use_ca, pass_bt_out
):
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_META", "1")
    torch.musa.manual_seed(1101 + n_seq)
    ca_ratios = (1, 4) if use_ca else ()
    dense_ratios = (1,) if use_ca else ()
    sparse_ratios = (4,) if use_ca else ()
    block_size = 128
    window_size = 4096
    swa_block_size = 8192
    max_num_blocks = 16

    seqlens_q = torch.randint(1, max_seqlen_q + 1, (n_seq,), dtype=torch.int32, device=DEV)
    seqlens_k = seqlens_q + torch.randint(0, 600, (n_seq,), dtype=torch.int32, device=DEV)
    cu_seqlens_q = torch.cumsum(seqlens_q, dim=0, dtype=torch.int32)
    total_q = int(cu_seqlens_q[-1].item())

    if use_ca:
        min_r = min(ca_ratios)
        bt_in, bt_off, actual_max = _build_compact_bts(seqlens_k, min_r, block_size // min_r)
        max_num_blocks = max(max_num_blocks, actual_max)
    else:
        bt_in = torch.zeros((0,), dtype=torch.int32, device=DEV)
        bt_off = torch.zeros((n_seq + 1,), dtype=torch.int32, device=DEV)

    state_idx_in = torch.randint(0, 50, (n_seq,), dtype=torch.int32, device=DEV)
    is_ph = torch.zeros((n_seq,), dtype=torch.bool, device=DEV)
    if has_placeholder and n_seq > 1:
        is_ph[n_seq // 2 :] = True

    q_stride = total_q + row_pad

    def _alloc():
        return (
            torch.zeros(total_q, dtype=torch.int32, device=DEV),
            torch.zeros(total_q, dtype=torch.bool, device=DEV),
            torch.zeros(total_q, dtype=torch.bool, device=DEV),
            torch.zeros(total_q, dtype=torch.bool, device=DEV),
            torch.zeros(total_q, dtype=torch.int32, device=DEV),
            torch.zeros((max(len(sparse_ratios), 1), q_stride), dtype=torch.int32, device=DEV),
            torch.zeros((max(len(dense_ratios), 1), q_stride, 2), dtype=torch.int32, device=DEV),
            torch.zeros((total_q, 2), dtype=torch.int32, device=DEV),
            torch.zeros(total_q, dtype=torch.int32, device=DEV),
            torch.zeros(total_q, dtype=torch.int32, device=DEV),
            torch.zeros(total_q, dtype=torch.int32, device=DEV),
            torch.full((total_q, max_num_blocks), -99, dtype=torch.int32, device=DEV),
            torch.zeros((max(len(ca_ratios), 1), q_stride), dtype=torch.int32, device=DEV),
            torch.zeros((max(len(ca_ratios), 1), q_stride), dtype=torch.int32, device=DEV),
        )

    out_mu = _alloc()
    out_fb = _alloc()
    out_ref = _alloc()

    k_fn = ops.prepare_v4_decode_metadata_tl(
        max_seqlen_q, max_num_blocks, window_size, swa_block_size, block_size, True,
        ca_ratios, dense_ratios, sparse_ratios,
    )
    args_mu = (
        seqlens_q, seqlens_k, cu_seqlens_q, bt_in, bt_off, state_idx_in, is_ph,
        *out_mu[:11], out_mu[12], out_mu[13],
    )
    if pass_bt_out:
        k_fn(*args_mu, out_mu[11])
    else:
        k_fn(*args_mu)

    # Upstream ref crashes when block_tables_in has shape (0,), whereas our .mu path handles empty blocks safely;
    # provide a 1-element dummy bt_in for the ref/fallback path when use_ca=False so both paths can still be compared.
    bt_in_fb = bt_in if bt_in.numel() > 0 else torch.zeros((1,), dtype=torch.int32, device=DEV)
    args_fb = (
        seqlens_q, seqlens_k, cu_seqlens_q, bt_in_fb, bt_off, state_idx_in, is_ph,
        *out_fb[:11], out_fb[12], out_fb[13],
    )
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_META", "0")
    if pass_bt_out:
        k_fn(*args_fb, out_fb[11])
    else:
        k_fn(*args_fb)

    torch.musa.synchronize()
    check_ids = range(len(out_mu)) if pass_bt_out else [i for i in range(len(out_mu)) if i != 11]
    for idx in check_ids:
        assert torch.equal(out_mu[idx], out_fb[idx]), f"fast vs fallback mismatch at idx={idx}"

    if use_ca:
        prepare_v4_decode_metadata_ref(
            seqlens_q, seqlens_k, cu_seqlens_q, bt_in, bt_off, state_idx_in, is_ph,
            *out_ref[:11], out_ref[11], out_ref[12], out_ref[13],
            max_seqlen_q=max_seqlen_q, max_num_blocks=max_num_blocks,
            window_size=window_size, swa_block_size=swa_block_size, block_size=block_size,
            ca_ratios=ca_ratios, dense_ratios=dense_ratios, sparse_ratios=sparse_ratios,
            force_load_balance=True,
        )
        torch.musa.synchronize()
        # Non-ratio outputs 0..10 excluding sparse klen (5) match ref bitwise (test_decode_metadata_musa.py:22-25)
        for idx in (0, 1, 2, 3, 4, 6, 7, 8, 9, 10):
            assert torch.equal(out_mu[idx], out_ref[idx]), f"fast vs ref mismatch at idx={idx}"


def test_round11_copy_block_tables_sentinel_preservation(monkeypatch):
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_META", "1")
    seqlens_q = torch.tensor([1, 3, 2], dtype=torch.int32, device=DEV)
    cu_seqlens_q = seqlens_q.cumsum(0, dtype=torch.int32)
    bt_off = torch.tensor([0, 3, 5, 10], dtype=torch.int32, device=DEV)
    bt_in = torch.arange(100, 110, dtype=torch.int32, device=DEV)
    sentinel = 77777
    bt_mu_full = torch.full((6, 12), sentinel, dtype=torch.int32, device=DEV)
    bt_ref_full = bt_mu_full.clone()

    bt_mu = bt_mu_full[:, :8]  # non-contiguous outer stride 12
    bt_ref = bt_ref_full[:, :8]

    ops.copy_block_tables_tl(3, 8)(seqlens_q, cu_seqlens_q, bt_in, bt_off, bt_mu)
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_META", "0")
    ops.copy_block_tables_tl(3, 8)(seqlens_q, cu_seqlens_q, bt_in, bt_off, bt_ref)
    torch.musa.synchronize()
    assert torch.equal(bt_mu_full, bt_ref_full)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("B,V", [(1, 129280), (4, 129280), (3, 4097)])
@pytest.mark.parametrize("temp_mode", ["zero", "tiny_clear", "tie_zero"])
def test_round11_fused_sample_greedy_fast_parity(monkeypatch, dtype, B, V, temp_mode):
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_META", "1")
    torch.musa.manual_seed(1103)
    logits = torch.randn((B, V), dtype=dtype, device=DEV)
    if temp_mode == "tie_zero":
        # Verify tie breaking chooses smallest column index matching torch.argmax
        for r in range(B):
            logits[r, 17] = 25.0
            logits[r, 1025] = 25.0
        temps = torch.zeros((B,), dtype=torch.float32, device=DEV)
        top_p = torch.ones((B,), dtype=torch.float32, device=DEV)
        top_k = torch.full((B,), -1, dtype=torch.int32, device=DEV)
    elif temp_mode == "tiny_clear":
        for r in range(B):
            logits[r, (313 * (r + 1)) % V] = 40.0  # gap >> 1e-5 * 90
        temps = torch.full((B,), 1e-6, dtype=torch.float32, device=DEV)
        top_p = torch.full((B,), 0.9, dtype=torch.float32, device=DEV)
        top_k = torch.full((B,), 1, dtype=torch.int32, device=DEV)
    else:
        temps = torch.zeros((B,), dtype=torch.float32, device=DEV)
        top_p = torch.ones((B,), dtype=torch.float32, device=DEV)
        top_k = torch.full((B,), -1, dtype=torch.int32, device=DEV)

    lp_mu = torch.empty_like(logits)
    cands_mu = torch.empty((B,), dtype=torch.int32, device=DEV)
    lse_mu = torch.empty((B, 2), dtype=torch.float32, device=DEV)

    ok = fused_sample_greedy_fast_musa(logits, temps, top_p, top_k, lp_mu, cands_mu, lse_mu, True)
    assert ok, "Expected fast greedy kernel to handle this configuration"
    torch.musa.synchronize()

    expected_ids = logits.float().argmax(dim=-1).to(torch.int32)
    expected_max = logits.float().max(dim=-1).values
    assert torch.equal(cands_mu, expected_ids)
    assert torch.equal(lse_mu[:, 0], torch.zeros((B,), dtype=torch.float32, device=DEV))
    assert torch.equal(lse_mu[:, 1], -expected_max)

    expected_lp = torch.full_like(logits, float("-inf"))
    expected_lp[torch.arange(B, device=DEV), expected_ids.long()] = 0.0
    assert torch.equal(lp_mu, expected_lp)

    # Also test do_sample=False
    lp_nosamp = torch.empty_like(logits)
    lse_nosamp = torch.empty((B, 2), dtype=torch.float32, device=DEV)
    assert fused_sample_greedy_fast_musa(logits, temps, top_p, top_k, lp_nosamp, None, lse_nosamp, False)
    assert torch.equal(lp_nosamp, expected_lp)
    assert torch.equal(lse_nosamp, lse_mu)


def test_round11_fused_sample_greedy_fallback_cases(monkeypatch):
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_META", "1")
    B, V = 4, 512
    logits = torch.randn((B, V), dtype=torch.float32, device=DEV)
    lp = torch.empty_like(logits)
    cands = torch.empty((B,), dtype=torch.int32, device=DEV)
    lse = torch.empty((B, 2), dtype=torch.float32, device=DEV)
    top_p = torch.ones((B,), dtype=torch.float32, device=DEV)
    top_k = torch.full((B,), -1, dtype=torch.int32, device=DEV)

    # 1. Positive temp > 1e-5 falls back
    assert not fused_sample_greedy_fast_musa(logits, torch.full((B,), 0.7, device=DEV), top_p, top_k, lp, cands, lse, True)

    # 2. NaN falls back
    logits_nan = logits.clone()
    logits_nan[2, 99] = float("nan")
    assert not fused_sample_greedy_fast_musa(logits_nan, torch.zeros((B,), device=DEV), top_p, top_k, lp, cands, lse, True)

    # 3. All -inf falls back
    logits_neginf = logits.clone()
    logits_neginf[1, :] = float("-inf")
    assert not fused_sample_greedy_fast_musa(logits_neginf, torch.zeros((B,), device=DEV), top_p, top_k, lp, cands, lse, True)

    # 4. +inf falls back
    logits_posinf = logits.clone()
    logits_posinf[0, 5] = float("inf")
    assert not fused_sample_greedy_fast_musa(logits_posinf, torch.zeros((B,), device=DEV), top_p, top_k, lp, cands, lse, True)

    # 5. Tiny positive temp with tie falls back
    logits_tie = logits.clone()
    logits_tie[3, 10] = 50.0
    logits_tie[3, 20] = 50.0
    assert not fused_sample_greedy_fast_musa(
        logits_tie, torch.full((B,), 1e-6, device=DEV), top_p, torch.full((B,), 1, dtype=torch.int32, device=DEV), lp, cands, lse, True
    )


def test_round11_prepare_verification_and_expand_params(monkeypatch):
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_META", "1")
    seqlen_q = torch.tensor([1, 4, 2, 70], dtype=torch.int32, device=DEV)  # >64 loops in verify kernel
    req_cnt = int(seqlen_q.numel())
    ftp = torch.zeros((req_cnt,), dtype=torch.int32, device=DEV)
    ftp[1:] = seqlen_q.cumsum(0, dtype=torch.int32)[:-1]
    total_q = int(seqlen_q.sum().item())

    r2r_mu = torch.empty((total_q,), dtype=torch.int32, device=DEV)
    ls_mu = torch.empty((total_q,), dtype=torch.int32, device=DEV)
    isv_mu = torch.empty((total_q,), dtype=torch.bool, device=DEV)

    ops.prepare_verification_metadata_tl(70)(ftp, seqlen_q, r2r_mu, ls_mu, isv_mu)
    r2r_ref, ls_ref, isv_ref = prepare_verification_metadata_ref(ftp, seqlen_q, total_q)
    torch.musa.synchronize()
    assert torch.equal(r2r_mu, r2r_ref)
    assert torch.equal(ls_mu, ls_ref)
    assert torch.equal(isv_mu, isv_ref)

    temps = torch.tensor([0.0, 0.7, 1.0, 0.2], dtype=torch.float32, device=DEV)
    top_ps = torch.tensor([1.0, 0.9, 0.85, 0.5], dtype=torch.float32, device=DEV)
    top_ks = torch.tensor([-1, 50, 1, 20], dtype=torch.int32, device=DEV)
    spos = torch.tensor([3, 19, 0, 1024], dtype=torch.int32, device=DEV)
    # Include high bits > 2^63 to test true uint64 handling without IndexMusa UInt64 error
    seeds = torch.tensor([11, (1 << 63) + 77, 123456789012345, (1 << 64) - 5], dtype=torch.uint64, device=DEV)

    tq_mu = torch.empty((total_q,), dtype=torch.float32, device=DEV)
    pq_mu = torch.empty((total_q,), dtype=torch.float32, device=DEV)
    kq_mu = torch.empty((total_q,), dtype=torch.int32, device=DEV)
    spq_mu = torch.empty((total_q,), dtype=torch.int32, device=DEV)
    sq_mu = torch.empty((total_q,), dtype=torch.uint64, device=DEV)

    ops.expand_sampling_params_tl()(temps, top_ps, top_ks, spos, seeds, r2r_mu, ls_mu, tq_mu, pq_mu, kq_mu, spq_mu, sq_mu)
    req = r2r_ref.long()
    assert torch.equal(tq_mu, temps.index_select(0, req))
    assert torch.equal(pq_mu, top_ps.index_select(0, req))
    assert torch.equal(kq_mu, top_ks.index_select(0, req))
    assert torch.equal(spq_mu, spos.index_select(0, req) + ls_ref * DRAFT_POS_HASH_MUL)
    assert torch.equal(sq_mu.view(torch.int64), seeds.view(torch.int64).index_select(0, req))


@pytest.mark.parametrize("mode", ["by_index", "by_key"])
@pytest.mark.parametrize("width", [0, 16, 128, 1024])
def test_round11_map_lookup_parity(monkeypatch, mode, width):
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_META", "1")
    rows = 12
    dtypes = [torch.float32, torch.float16, torch.bfloat16] + ([torch.int32, torch.int64] if mode == "by_index" else [])
    for vdtype in dtypes:
        if vdtype.is_floating_point:
            val_pad = torch.randn((rows, width + 4), dtype=vdtype, device=DEV)
        else:
            val_pad = torch.randint(-1000, 1000, (rows, width + 4), dtype=vdtype, device=DEV)
        val = val_pad[:, :width]

        if mode == "by_index":
            query = torch.randint(-2, max(width + 3, 2), (rows, 1), dtype=torch.int32, device=DEV)
            key = None
        else:
            # Distinct keys + explicit duplicate key in row 1 so highest-column semantics is tested deterministically
            base_keys = torch.arange(width + 2, dtype=torch.int32, device=DEV).unsqueeze(0).expand(rows, -1).clone()
            key = base_keys[:, :width].contiguous()
            if width >= 4:
                key[1, 3] = key[1, 0]
            qvals = [int(key[0, min(3, width - 1)].item()) if width > 0 else 5,
                     int(key[1, 0].item()) if width > 0 else 7, -999999]
            while len(qvals) < rows:
                qvals.append(int(key[len(qvals), len(qvals) % width].item()) if width > 0 else len(qvals))
            query = torch.tensor(qvals, dtype=torch.int32, device=DEV).unsqueeze(-1)

        out = torch.empty((rows, 1), dtype=vdtype, device=DEV)
        ops.map_lookup_tl(width, mode=mode, value_dtype=vdtype)(key, val, query, out)
        torch.musa.synchronize()
        if width == 0:
            oob = float("-inf") if vdtype.is_floating_point else -1
            assert torch.equal(out.cpu(), torch.full((rows, 1), oob, dtype=vdtype))
        else:
            # Last-match semantics (matches cuda/sampler.py & test_spec_ops_musa.py:276)
            ref = map_lookup_ref(key.cpu() if key is not None else None, val.cpu(), query.cpu(), mode=mode)
            if mode == "by_key" and width >= 4:
                ref[1] = val[1, 3].cpu()
            assert torch.equal(out.cpu().squeeze(-1), ref), f"mismatch for mode={mode}, width={width}, dtype={vdtype}"


@pytest.mark.parametrize("N,M,D,dtype", [
    (0, 8, 16, torch.bfloat16),
    (32, 12, 1, torch.bool),
    (32, 12, 3, torch.bfloat16),   # non-4B aligned row
    (64, 16, 7168, torch.bfloat16),
    (16, 9, 127, torch.float32),
])
def test_round11_gather_rows_zero_oob_parity(monkeypatch, N, M, D, dtype):
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_META", "1")
    if dtype == torch.bool:
        x = (torch.arange(N * D, device=DEV) % 3 == 0).reshape(N, D)
    elif dtype.is_floating_point:
        x = torch.randn((N, D), dtype=dtype, device=DEV)
    else:
        x = torch.randint(0, 100, (N, D), dtype=dtype, device=DEV)
    index = torch.randint(-3, max(N + 3, 2), (M,), dtype=torch.int32, device=DEV)
    y_mu = torch.empty((M, D), dtype=dtype, device=DEV)
    y_ref = torch.empty((M, D), dtype=dtype, device=DEV)

    ops.gather_tl(D, dtype, torch.int32, x.stride(0))(x, index, y_mu)
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_META", "0")
    ops.gather_tl(D, dtype, torch.int32, x.stride(0))(x, index, y_ref)
    torch.musa.synchronize()
    assert torch.equal(y_mu, y_ref)


@pytest.mark.parametrize("prev_n_seq,nextn,max_seqlen_q", [(0, 0, 4), (6, 2, 4), (5, 4, 4)])
def test_round11_gather_input_ids_zos_parity(monkeypatch, prev_n_seq, nextn, max_seqlen_q):
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_META", "1")
    n_seq = 6
    seqlens_q = torch.tensor([1, 4, 2, 3, 4, 1], dtype=torch.int32, device=DEV)
    cu_seqlens_q = seqlens_q.cumsum(0, dtype=torch.int32)
    total_q = int(cu_seqlens_q[-1].item())
    fresh = torch.randint(10, 500, (n_seq, max_seqlen_q), dtype=torch.int32, device=DEV)
    prev_sampled = torch.randint(1000, 2000, (prev_n_seq,), dtype=torch.int32, device=DEV)
    prev_predict = torch.randint(2000, 3000, (prev_n_seq, nextn), dtype=torch.int32, device=DEV)
    remap = torch.tensor([0 if prev_n_seq > 0 else -1, -1, 1 if prev_n_seq > 1 else -1, -1, 2 if prev_n_seq > 2 else -1, -1], dtype=torch.int32, device=DEV)

    out_mu = torch.full((total_q,), -777, dtype=torch.int32, device=DEV)
    out_ref = torch.full((total_q,), -777, dtype=torch.int32, device=DEV)
    gather_input_ids_zos_host(fresh, prev_sampled, prev_predict, remap, seqlens_q, cu_seqlens_q, out_mu)
    gather_input_ids_zos_ref(fresh, prev_sampled, prev_predict, remap, seqlens_q, cu_seqlens_q, out_ref, max_seqlen_q=max_seqlen_q)
    torch.musa.synchronize()
    assert torch.equal(out_mu, out_ref)


@pytest.mark.parametrize("max_seqlen_q,max_ngram_size", [(1, 3), (4, 3)])
def test_round11_gather_engram_tokens_zos_parity(monkeypatch, max_seqlen_q, max_ngram_size):
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_META", "1")
    n_seq = 5
    prev_n_seq = 4
    nextn = max_seqlen_q - 1
    window_size = nextn + max_ngram_size - 1
    vocab = 512
    pad_tok = 9
    img_sentinel = -1

    seqlens_q = torch.ones((n_seq,), dtype=torch.int32, device=DEV) if max_seqlen_q == 1 else torch.tensor([1, 4, 2, 3, 2], dtype=torch.int32, device=DEV)
    cu_seqlens_q = seqlens_q.cumsum(0, dtype=torch.int32)
    total_q = int(cu_seqlens_q[-1].item())
    win = torch.randint(10, 100, (n_seq, window_size), dtype=torch.int32, device=DEV)
    win[0, 0] = img_sentinel
    fresh = torch.randint(100, 200, (n_seq, max_seqlen_q), dtype=torch.int32, device=DEV)
    fresh[1, min(1, max_seqlen_q - 1)] = img_sentinel
    prev_sampled = torch.randint(0, vocab, (prev_n_seq,), dtype=torch.int32, device=DEV)
    prev_predict = torch.randint(0, vocab, (prev_n_seq, nextn), dtype=torch.int32, device=DEV)
    prev_acc = torch.randint(0, max(nextn, 1), (prev_n_seq,), dtype=torch.int32, device=DEV) if nextn > 0 else torch.zeros((prev_n_seq,), dtype=torch.int32, device=DEV)
    remap = torch.tensor([-1, 0, -1, 2, 3], dtype=torch.int32, device=DEV)
    lookup = torch.randint(1000, 2000, (vocab,), dtype=torch.int32, device=DEV)
    lookup[prev_sampled[3]] = img_sentinel

    out_mu = torch.empty((total_q, max_ngram_size), dtype=torch.int32, device=DEV)
    gather_engram_tokens_zos_host(
        win, fresh, prev_sampled, prev_predict, prev_acc, remap, lookup, seqlens_q, cu_seqlens_q, out_mu,
        max_seqlen_q=max_seqlen_q, max_ngram_size=max_ngram_size,
        engram_compressed_pad_token=pad_tok, image_sentinel=img_sentinel,
    )
    out_ref = gather_engram_tokens_zos_ref(
        win, fresh, prev_sampled, prev_predict, prev_acc, remap, lookup, seqlens_q, cu_seqlens_q, total_q,
        max_seqlen_q=max_seqlen_q, max_ngram_size=max_ngram_size,
        engram_compressed_pad_token=pad_tok, image_sentinel=img_sentinel,
    )
    torch.musa.synchronize()
    assert torch.equal(out_mu.cpu(), out_ref.cpu())

    with pytest.raises(ValueError, match="window_size"):
        gather_engram_tokens_zos_host(
            win[:, : max(window_size - 1, 0)] if window_size > 1 else torch.empty((n_seq, 0), dtype=torch.int32, device=DEV),
            fresh, prev_sampled, prev_predict, prev_acc, remap, lookup, seqlens_q, cu_seqlens_q, out_mu,
            max_seqlen_q=max_seqlen_q, max_ngram_size=max_ngram_size + 1,
            engram_compressed_pad_token=pad_tok, image_sentinel=img_sentinel,
        )


@pytest.mark.parametrize("golden_mode", ["none", "dummy_cand", "tensor"])
@pytest.mark.parametrize("rows_per_req", [1, 2, 5])
def test_round11_get_accept_result_parity(monkeypatch, golden_mode, rows_per_req):
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_META", "1")
    req = 8
    total_q = req * rows_per_req
    ftp = torch.tensor([r * rows_per_req for r in range(req)], dtype=torch.int32, device=DEV)
    row_to_req = torch.tensor([i // rows_per_req for i in range(total_q)], dtype=torch.int32, device=DEV)
    is_verify = torch.tensor([(i % rows_per_req) != rows_per_req - 1 for i in range(total_q)], dtype=torch.bool, device=DEV)
    raw = torch.tensor([(i * 7 + rows_per_req) % 3 != 0 for i in range(total_q)], dtype=torch.bool, device=DEV)
    pool = torch.randint(0, 500, (2 * total_q,), dtype=torch.int32, device=DEV)
    read_rows = torch.arange(total_q, dtype=torch.int32, device=DEV)
    cand = torch.randint(0, 500, (total_q,), dtype=torch.int32, device=DEV)
    golden = torch.full((total_q,), -1, dtype=torch.int32, device=DEV)
    if golden_mode == "tensor":
        golden[0] = pool[read_rows[0]]
        if total_q > rows_per_req:
            golden[rows_per_req] = cand[rows_per_req] + 999

    tok_mu = torch.empty((total_q,), dtype=torch.int32, device=DEV)
    acc_mu = torch.empty((total_q,), dtype=torch.bool, device=DEV)
    fin_mu = torch.empty((total_q,), dtype=torch.bool, device=DEV)
    tok_host = torch.empty_like(tok_mu)
    acc_host = torch.empty_like(acc_mu)
    fin_host = torch.empty_like(fin_mu)

    if golden_mode == "none":
        g_arg, has_g = None, False
    elif golden_mode == "dummy_cand":
        g_arg, has_g = cand, False
    else:
        g_arg, has_g = golden, True

    get_accept_result_host(raw, g_arg, pool, read_rows, cand, is_verify, ftp, row_to_req, tok_mu, acc_mu, fin_mu, has_golden=has_g)
    monkeypatch.setenv("DEEPINFER_MUSA_FAST_META", "0")
    get_accept_result_host(raw, g_arg, pool, read_rows, cand, is_verify, ftp, row_to_req, tok_host, acc_host, fin_host, has_golden=has_g)
    torch.musa.synchronize()
    assert torch.equal(tok_mu, tok_host)
    assert torch.equal(acc_mu, acc_host)
    assert torch.equal(fin_mu, fin_host)
