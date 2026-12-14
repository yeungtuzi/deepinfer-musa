# SPDX-License-Identifier: Apache-2.0
"""T13L: Triton-MUSA ``*_mqa_logits`` against an independent pure NumPy fp64 reference."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.musa_ops.kernels.mqa_logits_musa import (  # noqa: E402
    fp8_fp4_mqa_logits, fp8_fp4_paged_mqa_logits, fp8_fp4_paged_sparse_mqa_logits, fp8_fp4_sparse_mqa_logits,
)

COS_MIN, MAX_ULP, ULP = 0.9995, 2.0, 0.0079
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
E4M3 = np.array([
    0.0 if (c & 0x7F) == 0x7F else
    (-1.0 if (c & 0x80) else 1.0) * (((c & 7) / 8.0) * 2.0 ** -6 if ((c >> 3) & 0xF) == 0 else (1.0 + (c & 7) / 8.0) * 2.0 ** (((c >> 3) & 0xF) - 7))
    for c in range(256)
], dtype=np.float64)


def _decode_np(pay_codes: np.ndarray, sf_codes: np.ndarray, dim: int, fp4: bool) -> np.ndarray:
    c = np.asarray(pay_codes, dtype=np.int64)
    vals = E2M1[np.stack([c & 0x0F, (c >> 4) & 0x0F], axis=-1)].reshape(-1, dim) if fp4 else E4M3[c].reshape(-1, dim)
    sf = np.asarray(sf_codes, dtype=np.int64).reshape(vals.shape[0], dim // 32)
    out = np.empty_like(vals, dtype=np.float64)
    for r in range(vals.shape[0]):
        for g in range(dim // 32): out[r, g * 32:(g + 1) * 32] = vals[r, g * 32:(g + 1) * 32] * (float(2) ** (int(sf[r, g]) - 127))
    return out

def _score_np(qv: np.ndarray, kv: np.ndarray, wv: np.ndarray) -> np.ndarray:
    k = kv if kv.ndim == 3 else np.broadcast_to(kv, (qv.shape[0],) + kv.shape)
    return np.einsum("thn,th->tn", np.maximum(np.einsum("thd,tnd->thn", qv, k), 0.0), wv)

def _assert_close(out: torch.Tensor, ref: np.ndarray, mask: np.ndarray, tag: str) -> None:
    assert out.dtype == torch.bfloat16 and out.shape == ref.shape
    got = out.float().cpu().numpy().astype(np.float64)
    err = float(np.where(mask, np.abs(got - ref) / (ULP * np.maximum(np.maximum(np.abs(got), np.abs(ref)), 1.0)), 0.0).max())
    cos = float(np.dot(got[mask], ref[mask]) / (np.linalg.norm(got[mask]) * np.linalg.norm(ref[mask]) + 1e-30))
    print(f"[T13L] {tag}: cos={cos:.6f} max_err/ulp={err:.3f}")
    assert cos >= COS_MIN and err <= MAX_ULP, (tag, cos, err)

def _mk_inputs(T: int, H: int, D: int, K: int, dev, seed: int, q_fp4: bool, k_fp4: bool, W: int | None = None):
    rnd, W = np.random.RandomState(seed), (H if W is None else W)
    q_sf, k_sf = rnd.randint(125, 130, (T, H, D // 32), dtype=np.uint8), rnd.randint(125, 130, (K, D // 32), dtype=np.uint8)
    q_pay, k_pay = rnd.randint(0, 256, (T, H, D // 2 if q_fp4 else D), dtype=np.uint8), rnd.randint(0, 256, (K, D // 2 if k_fp4 else D), dtype=np.uint8)
    if not q_fp4: q_pay[q_pay & 0x7F == 0x7F] = 0x38
    if not k_fp4: k_pay[k_pay & 0x7F == 0x7F] = 0x38
    w_bf = torch.randn(T, W, generator=torch.Generator().manual_seed(seed + 17), dtype=torch.bfloat16)
    return ((torch.from_numpy(q_pay).to(dev), torch.from_numpy(q_sf).to(dev)),
            (torch.from_numpy(k_pay).to(dev), torch.from_numpy(k_sf).to(dev)), w_bf.to(dev),
            _decode_np(q_pay, q_sf, D, q_fp4).reshape(T, H, D), _decode_np(k_pay, k_sf, D, k_fp4).reshape(K, D), w_bf[:, :H].float().numpy().astype(np.float64))

@pytest.fixture(scope="module")
def dev():
    if not torch.musa.is_available(): pytest.skip("torch.musa not available")
    return torch.device("musa", 0)


def test_dense_tiny(dev):
    outs = []
    for seed in (1, 2):
        T, H, D, K, ks, ke = 2, 2, 64, 8, [0, 3], [8, 6]
        q, kv, w, qv, kvv, wv = _mk_inputs(T, H, D, K, dev, seed, True, False)
        out = fp8_fp4_mqa_logits(q, kv, w, torch.tensor(ks, dtype=torch.int32, device=dev), torch.tensor(ke, dtype=torch.int32, device=dev))
        ref, mask = np.zeros((T, 8)), np.zeros((T, 8), bool)
        for t in range(T):
            n = ke[t] - ks[t]
            ref[t, :n], mask[t, :n] = _score_np(qv[t:t + 1], kvv[None, ks[t]:ke[t]], wv[t:t + 1])[0], True
        _assert_close(out, ref, mask, f"dense_tiny(seed={seed})")
        assert bool((out.float().cpu().numpy()[~mask] < -1e29).all())
        outs.append(out)
    assert not torch.equal(outs[0], outs[1])


def test_dense_medium_wide_w_and_f8_bytes(dev):
    outs = []
    for seed in (11, 12):
        T, H, W, D, K = 64, 8, 32, 128, 512
        q, kv, w, qv, kvv, wv = _mk_inputs(T, H, D, K, dev, seed, False, False, W=W)
        out = fp8_fp4_mqa_logits(q, kv, w, torch.zeros(T, dtype=torch.int32, device=dev), torch.full((T,), K, dtype=torch.int32, device=dev))
        _assert_close(out, _score_np(qv, kvv, wv), np.ones((T, K), bool), f"dense_med_W32(seed={seed})")
        outs.append(out)
    assert not torch.equal(outs[0], outs[1])
    T, H, D, K = 4, 8, 64, 16
    raw_u8 = np.array([0xBC, 0xC0, 0xD0, 0xE0, 0xEC, 0xF0, 0x38, 0x40] * (T * H * D // 8), dtype=np.uint8).reshape(T, H, D)
    k_u8 = np.array([0xBB, 0xC4, 0xD4, 0xE4, 0xEE, 0xF4, 0x3C, 0x44] * (K * D // 8), dtype=np.uint8).reshape(K, D)
    qf8 = torch.tensor(E4M3[raw_u8].astype(np.float32), dtype=torch.float32).to(torch.float8_e4m3fn).to(dev)
    kf8 = torch.tensor(E4M3[k_u8].astype(np.float32), dtype=torch.float32).to(torch.float8_e4m3fn).to(dev)
    out = fp8_fp4_mqa_logits((qf8, torch.full((T, H, D // 32), 127, dtype=torch.uint8, device=dev)),
                             (kf8, torch.full((K, D // 32), 127, dtype=torch.uint8, device=dev)),
                             torch.ones(T, H, dtype=torch.bfloat16, device=dev),
                             torch.zeros(T, dtype=torch.int32, device=dev), torch.full((T,), K, dtype=torch.int32, device=dev))
    _assert_close(out, _score_np(E4M3[raw_u8], E4M3[k_u8], np.ones((T, H))), np.ones((T, K), bool), "f8_dtype_0xBB_0xF7")


def test_dense_fp4(dev):
    outs = []
    for seed in (21, 22):
        T, H, D, K = 32, 8, 128, 256
        q, kv, w, qv, kvv, wv = _mk_inputs(T, H, D, K, dev, seed, True, True)
        out = fp8_fp4_mqa_logits(q, kv, w, torch.zeros(T, dtype=torch.int32, device=dev), torch.full((T,), K, dtype=torch.int32, device=dev))
        _assert_close(out, _score_np(qv, kvv, wv), np.ones((T, K), bool), f"dense_fp4(seed={seed})")
        outs.append(out)
    assert not torch.equal(outs[0], outs[1])


def test_sparse_prefill(dev):
    outs = []
    for seed in (31, 32):
        T, H, D, K, B = 4, 4, 128, 64, 8
        q, kv, w, qv, kvv, wv = _mk_inputs(T, H, D, K, dev, seed, True, False)
        cand = torch.tensor([[0, 2, 5, -1], [1, -1, -1, 7], [3, 4, 6, 0], [-1, -1, -1, -1]], dtype=torch.int32, device=dev)
        out = fp8_fp4_sparse_mqa_logits(q, kv, w, cand, cand.shape[1], B, candidate_blocks=cand)
        c = cand.cpu().numpy().astype(np.int64)
        pos = c[:, np.arange(cand.shape[1] * B) // B] * B + np.arange(cand.shape[1] * B) % B
        valid = (pos >= 0) & (pos < K)
        _assert_close(out, _score_np(qv, kvv[np.clip(pos, 0, K - 1)], wv), valid, f"sparse(seed={seed})")
        assert bool((out.float().cpu().numpy()[~valid] < -1e29).all())
        outs.append(out)
    assert not torch.equal(outs[0], outs[1])


def test_paged_dense_and_sparse(dev):
    T, H, D, blk, nb, klen = 4, 4, 128, 4, 4, 8
    outs_d, outs_s = [], []
    for seed in (41, 42):
        rnd = np.random.RandomState(seed)
        q, _, w, qv, _, wv = _mk_inputs(T, H, D, 16, dev, seed, False, True, W=32)
        q4 = (q[0].unsqueeze(1), q[1].unsqueeze(1))
        pay, sf = rnd.randint(0, 256, (nb, blk, D // 2), dtype=np.uint8), rnd.randint(126, 129, (nb, blk, D // 32), dtype=np.uint8)
        cache_bytes = np.concatenate([pay.reshape(nb, blk * (D // 2)), sf.reshape(nb, blk * (D // 32))], axis=-1)
        cache = torch.from_numpy(cache_bytes.reshape(nb, blk, 1, D // 2 + D // 32).copy()).to(dev)
        kv_dec = _decode_np(pay, sf, D, True).reshape(nb, blk, D)
        bt = torch.tensor([[1, -1], [-1, 0], [2, 3], [0, 1]], dtype=torch.int32, device=dev)
        lens = torch.tensor([[6], [8], [5], [8]], dtype=torch.int32, device=dev)
        out_d = fp8_fp4_paged_mqa_logits(q4, cache, w, lens, bt, torch.empty(0, dtype=torch.int32, device=dev), klen, dim=D)
        ref_d, mask_d, bt_np, lens_np = np.zeros((T, klen)), np.zeros((T, klen), bool), bt.cpu().numpy(), lens.cpu().numpy().reshape(-1)
        for t in range(T):
            for j in range(klen):
                if j < lens_np[t]:
                    pg, mask_d[t, j] = bt_np[t, j // blk], True
                    ref_d[t, j] = _score_np(qv[t:t + 1], kv_dec[pg:pg + 1, j % blk:j % blk + 1], wv[t:t + 1])[0, 0] if pg >= 0 else 0.0
        _assert_close(out_d, ref_d, mask_d, f"paged_dense(seed={seed})")
        assert bool((out_d.float().cpu().numpy()[~mask_d] < -1e29).all())
        outs_d.append(out_d)
        cand = torch.tensor([[4, -1, 9], [-1, 8, 5], [0, 12, -1], [1, 2, 3]], dtype=torch.int32, device=dev)
        out_s = fp8_fp4_paged_sparse_mqa_logits(q4, cache, w, cand, cand.shape[1], blk, candidate_blocks=cand, dim=D)
        c, n = cand.cpu().numpy().astype(np.int64), cand.shape[1] * blk
        slot = c[:, np.arange(n) // blk] + np.arange(n) % blk
        valid_s = (c[:, np.arange(n) // blk] >= 0) & (slot >= 0) & (slot < nb * blk)
        ref_s = np.array([[_score_np(qv[t:t + 1], kv_dec[slot[t, j] // blk:slot[t, j] // blk + 1, slot[t, j] % blk:slot[t, j] % blk + 1], wv[t:t + 1])[0, 0] if valid_s[t, j] else 0.0 for j in range(n)] for t in range(T)])
        _assert_close(out_s, ref_s, valid_s, f"paged_sparse(seed={seed})")
        assert bool((out_s.float().cpu().numpy()[~valid_s] < -1e29).all())
        outs_s.append(out_s)
    assert not torch.equal(outs_d[0], outs_d[1]) and not torch.equal(outs_s[0], outs_s[1])


def test_paged_sparse_block_tables_and_strided_cache(dev, monkeypatch):
    """End-to-end check for block-wide FP4_INDEX_KV_FORMAT with padded stride(0) + logical candidate_blocks."""
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    T, H, D, blk, nb, B = 3, 4, 128, 16, 4, 8
    rec = D // 2 + D // 32
    rnd = np.random.RandomState(99)
    q, _, w, qv, _, wv = _mk_inputs(T, H, D, 16, dev, 99, False, True, W=H)
    q4 = (q[0].unsqueeze(1), q[1].unsqueeze(1))
    pay = rnd.randint(0, 256, (nb, blk, D // 2), dtype=np.uint8)
    sf = rnd.randint(125, 129, (nb, blk, D // 32), dtype=np.uint8)
    block_bytes = blk * rec
    padded_stride = ((block_bytes + 127) // 128) * 128
    raw_storage = np.zeros((nb, padded_stride), dtype=np.uint8)
    raw_storage[:, : blk * (D // 2)] = pay.reshape(nb, -1)
    raw_storage[:, blk * (D // 2) : block_bytes] = sf.reshape(nb, -1)
    storage_t = torch.from_numpy(raw_storage).to(dev)
    cache = storage_t[:, :block_bytes].view(nb, blk, 1, rec)
    assert cache.stride(0) == padded_stride and cache.stride(1) == rec

    kv_dec = _decode_np(pay, sf, D, True).reshape(nb, blk, D)
    bt = torch.tensor([[2, 0, -1], [3, 1, 2]], dtype=torch.int32, device=dev)  # 2 sequences
    qidx = torch.tensor([0, 1, 0], dtype=torch.int32, device=dev)
    klen = torch.tensor([24, 38, 12], dtype=torch.int32, device=dev)
    # Candidate block IDs are logical blocks (each block covers B=8 compressed tokens; blk=16 spans 2 blocks/page)
    cand = torch.tensor([[2, 0, -1, 5], [1, 3, 4, -1], [0, 1, 2, -1]], dtype=torch.int32, device=dev)
    dg._MQA_DIM[0] = D
    dg._MQA_CAND[0] = cand
    sched = dg.get_paged_sparse_mqa_logits_metadata(klen, bt, qidx, blk, cand, torch.int8, B)

    bt_np, qidx_np, klen_np, c_np = bt.cpu().numpy(), qidx.cpu().numpy(), klen.cpu().numpy(), cand.cpu().numpy()
    n = cand.shape[1] * B
    ref = np.zeros((T, n))
    finite_mask = np.zeros((T, n), bool)
    for t in range(T):
        seq_row = int(qidx_np[t])
        for j in range(n):
            bid = int(c_np[t, j // B])
            pos = bid * B + (j % B)
            if bid < 0 or pos < 0 or pos >= int(klen_np[t]):
                continue
            finite_mask[t, j] = True
            page = int(bt_np[seq_row, pos // blk]) if (pos // blk) < bt_np.shape[1] else -1
            if 0 <= page < nb:
                ref[t, j] = _score_np(qv[t : t + 1], kv_dec[page : page + 1, (pos % blk) : (pos % blk) + 1], wv[t : t + 1])[0, 0]

    for use_cpu in ("0", "1"):
        monkeypatch.setenv("DEEPINFER_MQA_FORCE_CPU", use_cpu)
        out_s = dg.fp8_fp4_paged_sparse_mqa_logits(q4, cache, w, sched, cand.shape[1], B)
        _assert_close(out_s, ref, finite_mask, f"paged_sparse_bt(cpu={use_cpu})")
        assert bool((out_s.float().cpu().numpy()[~finite_mask] < -1e29).all())

        out_d = dg.fp8_fp4_paged_mqa_logits(q4, cache, w, klen.unsqueeze(1), bt, torch.empty(0, dtype=torch.int32, device=dev), 40, indices=qidx)
        ref_d = np.zeros((T, 40))
        mask_d = np.zeros((T, 40), bool)
        for t in range(T):
            seq_row = int(qidx_np[t])
            for pos in range(int(klen_np[t])):
                mask_d[t, pos] = True
                page = int(bt_np[seq_row, pos // blk]) if (pos // blk) < bt_np.shape[1] else -1
                if 0 <= page < nb:
                    ref_d[t, pos] = _score_np(qv[t : t + 1], kv_dec[page : page + 1, (pos % blk) : (pos % blk) + 1], wv[t : t + 1])[0, 0]
        _assert_close(out_d, ref_d, mask_d, f"paged_dense_strided(cpu={use_cpu})")
        assert bool((out_d.float().cpu().numpy()[~mask_d] < -1e29).all())
