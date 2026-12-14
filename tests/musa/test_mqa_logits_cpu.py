# SPDX-License-Identifier: Apache-2.0
"""T13k3: the CPU/NumPy ``*_mqa_logits`` shim against an independent numpy reference.

The reference never runs the shim's helpers: payload bytes are read as the *values* the device holds
(``int()`` of each element, no dtype view), e4m3 / e2m1 / ue8m0 are decoded from code integers with
per-element Python powers, and the score is ``sum_h relu(q@k) * w`` in fp64. All grid arithmetic is
scalar, because this build's numpy returns wrong values for ``np.ldexp`` and ``float64 **`` with an
array exponent. Columns a row must not select are compared after masking: the caller only reads
``end=klen`` / ``end=compact_len`` (index_attn.py:278/:378).

Two transport facts of this build decide how the operands are handed over (measured in T13k3):
a device ``float8`` tensor stores the *value* and a host copy re-quantizes, so payloads cross as
``uint8`` that holds the e4m3 code (or as e2m1 packed codes), and a D2H of such a tensor yields the
code itself; the SIMD faces of several token records are packed directly into the paged cache.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.musa_ops.shims import deep_gemm_shim as dg  # noqa: E402

COS_MIN = 0.9995          # passes when the logits agree up to the bf16 output quantum
ULP = 0.0079              # one bf16 ulp = 2**-7 of the magnitude
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
E4M3 = np.array([0.0 if (c & 0x7F) == 0x7F else
                 (-1.0 if c & 0x80 else 1.0) * ((c & 7) / 8.0) * 2.0 ** -6 if (c >> 3) & 0xF == 0 else
                 (-1.0 if c & 0x80 else 1.0) * (1.0 + (c & 7) / 8.0) * 2.0 ** (((c >> 3) & 0xF) - 7)
                 for c in range(256)], dtype=np.float64)


def _e4m3_code(v: float) -> int:
    """e4m3fn code of a value that lies on the e4m3 grid (asserted; no rounding is hidden)."""
    if v == 0.0:
        return 0
    a, sign = abs(v), (0x80 if v < 0 else 0)
    if a < 2.0 ** -6:
        c = int(round(a * 2.0 ** 9))                       # subnormal: m * 2**-9
    else:
        e = int(np.floor(np.log2(a)))
        c = ((e + 7) << 3) | int(round((a / 2.0 ** e - 1.0) * 8.0))
    assert abs(E4M3[c | sign] - v) <= 1e-6 * max(1.0, a), (v, E4M3[c | sign])
    return c | sign


def _pow2(code: int) -> float:
    """ue8m0 code -> 2**(code-127), exact (a Python-int power; the numpy array form is unreliable)."""
    return float(2) ** (int(code) - 127)


def _bytes(t: torch.Tensor) -> np.ndarray:
    """Per-element int of a 1-byte payload: an int8/uint8 container holds the code as its value, an
    e4m3 container the value the code stands for."""
    host = t.detach().to("cpu") if t.device.type != "cpu" else t.detach()
    vals = np.array([float(v) for v in host.reshape(-1).to(torch.float64).tolist()], dtype=np.float64)
    if host.dtype not in (torch.uint8, torch.int8):
        vals = np.array([E4M3.index(v) if v in E4M3 else -1 for v in vals], dtype=np.float64)
        assert (vals >= 0).all(), "e4m3 payload holds a value off the grid (NaN byte?)"
    return np.where(vals < 0, vals + 256, vals).astype(np.int64)


def _decode(vals: np.ndarray, codes: np.ndarray, dim: int, fp4: bool) -> np.ndarray:
    """[rows, dim] fp64: group ``b`` (32 values) of row ``r`` is ``vals * 2**(codes[r*G + b] - 127)``."""
    vals = np.asarray(vals, dtype=np.float64).reshape(-1)
    codes = np.asarray(codes, dtype=np.int64).reshape(-1)
    rows, g = len(vals) // dim, dim // 32
    out = np.empty((rows, dim), dtype=np.float64)
    for r in range(rows):
        for b in range(g):
            s = _pow2(codes[r * g + b])
            for k in range(32):
                out[r, b * 32 + k] = vals[r * dim + b * 32 + k] * s
    return out


def _fp4_payload(codes: np.ndarray) -> np.ndarray:
    """e2m1 codes [rows, dim] -> packed ``uint8`` codes [rows, dim/2], low nibble first."""
    c = np.asarray(codes, dtype=np.int64)
    return (c[..., 0::2] | (c[..., 1::2] << 4)).astype(np.uint8)


def _score(q: np.ndarray, keys: np.ndarray, w: np.ndarray) -> np.ndarray:
    """[T, N] fp64, ``sum_h relu(q[t,h,:] @ k[t,n,:]) * w[t,h]``; ``keys`` is [T, N, D] or [N, D]."""
    k = keys if keys.ndim == 3 else np.broadcast_to(keys, (q.shape[0],) + keys.shape[-2:])
    hd = np.einsum("thd,tnd->thn", q, k)
    return np.einsum("thn,th->tn", np.maximum(hd, 0.0), w)


def _cmp(out: torch.Tensor, ref: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """(cosine, max |error| / bf16 ulp of the magnitude), over the valid columns."""
    got, want = out.float().cpu().numpy().astype(np.float64), ref.astype(np.float64)
    ulp = ULP * np.maximum(np.maximum(np.abs(got), np.abs(want)), 1.0)
    err = np.where(mask, np.abs(got - want) / ulp, 0.0).max()
    cos = float(np.dot(got[mask], want[mask]) / (np.linalg.norm(got[mask]) * np.linalg.norm(want[mask]) + 1e-30))
    return cos, float(err)


def _mk(T: int, H: int, D: int, Kenv: int, dev, seed: int, fp4: bool):
    """Q [T,H,D]/[T,H,D/32], K [Kenv,D]/[Kenv,D/32], the fp64 operands the device sees, bf16 weights.

    Magnitudes are on a fixed grid (e2m1 values, or e4m3 values of one decode), stored as e2m1 codes
    (``fp4``) or e4m3 codes, and scaled by ``2**(code-127)`` with codes in [124, 128): the stored byte
    is the code, so no value is re-quantized anywhere and the reference never runs the shim."""
    rnd = np.random.RandomState(seed)
    codes = rnd.randint(124, 128, (T + Kenv, D // 32))
    gmag = E2M1[1:8] if fp4 else E4M3[120:127]                          # grid (1.5..6 or 0.375..1.5)
    total = T + Kenv
    mags = [float(gmag[(i * 7 + j * 3) % len(gmag)]) * (1.0 if (i + j) % 2 else -1.0)
            for i in range(total) for j in range(D)]
    qcodes = (rnd.randint(0, 8, (T, H, D)) if fp4 else rnd.randint(120, 127, (T, H, D))).astype(np.int64)
    qpay = (torch.from_numpy(_fp4_payload(qcodes)).to(torch.uint8) if fp4
            else torch.from_numpy(np.array([[_e4m3_code(float(E4M3[c])) for c in row] for row in qcodes
                                           .reshape(T * H, D)], dtype=np.int64)).to(torch.uint8))
    qsf = np.repeat(codes[:T][:, None, :], H, axis=1)
    kcodes = np.array([[_e4m3_code(v) for v in mags[i * D:(i + 1) * D]] for i in range(total)])
    kpay = torch.from_numpy(np.ascontiguousarray(kcodes[T:])).to(torch.uint8)
    ksf = codes[T:]
    q = (qpay.reshape(T, H, -1).to(dev), torch.from_numpy(np.ascontiguousarray(qsf.astype(np.uint8))).to(dev))
    kv = (kpay.to(dev), torch.from_numpy(ksf.astype(np.uint8)).to(dev))
    wf = torch.randn(T, H, generator=torch.Generator().manual_seed(seed + 7)).numpy().astype(np.float32)
    # fp64 operands: the codes decoded on the host with the position/group scales the tensors carry
    qvals = _decode([E2M1[c] if fp4 else E4M3[c] for c in qcodes.reshape(-1)], qsf.reshape(-1), D, fp4)
    kvals = _decode([E4M3[c] for c in kcodes[T:].reshape(-1)], ksf.reshape(-1), D, False)
    # the weights are bf16 on the device (``weights_proj`` output, index_attn.py:88): the fp64 reference
    # must use the bf16 values, or a 2**-8 change in ``w`` would show up as an error of the shim
    wb = torch.from_numpy(wf).to(torch.bfloat16).to(torch.float64).numpy()
    return q, kv, qvals.reshape(T, H, D), kvals, wb, wf


@pytest.fixture(scope="module")
def dev():
    if not torch.musa.is_available():
        pytest.skip("torch.musa not available")
    return torch.device("musa", 0)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_dense_small(dev, seed):
    T, H, D, Kenv = 2, 2, 64, 8
    q, kv, qv, kvv, w, wf = _mk(T, H, D, Kenv, dev, seed, fp4=True)
    dg._MQA_DIM[0] = D
    ks, ke = [0, 3], [8, 6]
    out = dg.fp8_fp4_mqa_logits(q, kv, torch.from_numpy(wf).to(torch.bfloat16).to(dev),
                                torch.tensor(ks, dtype=torch.int32, device=dev),
                                torch.tensor(ke, dtype=torch.int32, device=dev), max_seqlen_k=Kenv)
    width = max(ke[i] - ks[i] for i in range(T))
    ref, mask = np.zeros((T, width)), np.zeros((T, width), bool)
    for t in range(T):
        n = ke[t] - ks[t]
        ref[t, :n] = _score(qv[t:t + 1], kvv[None, ks[t]:ke[t]], w[t:t + 1])[0]
        mask[t, :n] = True
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    cos, err = _cmp(out, ref, mask)
    print(f"[T13k3] dense small seed={seed} cos={cos:.6f} max_err/ulp={err:.3f}")
    assert cos >= COS_MIN and err <= 1.0, (cos, err)


def test_dense_medium(dev):
    T, H, D, Kenv = 64, 8, 128, 512
    q, kv, qv, kvv, w, wf = _mk(T, H, D, Kenv, dev, 11, fp4=False)
    dg._MQA_DIM[0] = D
    out = dg.fp8_fp4_mqa_logits(q, kv, torch.from_numpy(wf).to(torch.bfloat16).to(dev),
                                torch.zeros(T, dtype=torch.int32, device=dev),
                                torch.full((T,), Kenv, dtype=torch.int32, device=dev))
    cos, err = _cmp(out, _score(qv, kvv, w), np.ones((T, Kenv), bool))
    print(f"[T13k3] dense medium T={T} H={H} D={D} klen={Kenv} cos={cos:.6f} max_err/ulp={err:.3f}")
    assert cos >= COS_MIN and err <= 1.0, (cos, err)


def test_sparse_prefill_with_invalid_blocks(dev):
    T, H, D, Kenv, B = 4, 2, 128, 64, 8
    q, kv, qv, kvv, w, wf = _mk(T, H, D, Kenv, dev, 21, fp4=True)
    dg._MQA_DIM[0] = D
    cand = torch.tensor([[0, 2, 5, -1], [1, -1, -1, 7], [3, 4, 6, 0], [-1, -1, -1, -1]], dtype=torch.int32, device=dev)
    dg._MQA_CAND[0] = cand
    out = dg.fp8_fp4_sparse_mqa_logits(q, kv, torch.from_numpy(wf).to(torch.bfloat16).to(dev),
                                       torch.empty(0, dtype=torch.int32, device=dev), cand.shape[1], B, use_unaligned_ks=True)
    c = cand.cpu().numpy().astype(np.int64)
    pos = c[:, np.arange(c.shape[1] * B) // B] * B + np.arange(c.shape[1] * B) % B
    valid = (pos >= 0) & (pos < Kenv)
    assert out.shape == (T, c.shape[1] * B)
    cos, err = _cmp(out, _score(qv, kvv[np.clip(pos, 0, Kenv - 1)], w), valid)
    print(f"[T13k3] sparse prefill (4/16 invalid blocks) cos={cos:.6f} max_err/ulp={err:.3f}")
    assert cos >= COS_MIN and err <= 1.0, (cos, err)
    assert bool((out.float().cpu().numpy()[~valid] < -1e29).all())     # invalid slots are _MQA_NEG


def _paged_pages(rnd, nb: int, B: int, D: int) -> np.ndarray:
    """Block-wide FP4_INDEX_KV_FORMAT cache: per block [B * pay_bytes | B * scale_bytes]."""
    pay = np.array([[[_fp4_payload(rnd.randint(0, 8, (1, D)))[0] for _ in range(B)] for _ in range(nb)]]).reshape(nb, B, D // 2)
    sf = rnd.randint(126, 129, (nb, B, D // 32)).astype(np.uint8)
    raw = np.concatenate([pay.reshape(nb, B * (D // 2)), sf.reshape(nb, B * (D // 32))], axis=-1)
    return raw.reshape(nb, B, 1, D // 2 + D // 32).astype(np.uint8)


def _key_of_block(pages: np.ndarray, pg: int, tok: int, dim: int) -> np.ndarray:
    """One slot from block-wide FP4_INDEX_KV_FORMAT cache -> fp64 [1, dim]."""
    nb, B, _, rec = pages.shape
    blk = pages.reshape(nb, B * rec)[pg]
    n_pay = dim // 2
    pay = blk[tok * n_pay : (tok + 1) * n_pay].astype(np.int64)
    sf = blk[B * n_pay + tok * (dim // 32) : B * n_pay + (tok + 1) * (dim // 32)].astype(np.int64)
    code = np.stack([pay & 0x0F, (pay >> 4) & 0x0F], -1).reshape(-1)
    return _decode(E2M1[code], sf, dim, True)


def test_paged_with_empty_pages(dev):
    T, H, D, B, nb, klen = 2, 2, 128, 4, 3, 6
    rec = D // 2 + D // 32
    q, _, qv, _, w, wf = _mk(T, H, D, 16, dev, 31, fp4=False)
    dg._MQA_DIM[0] = D
    pages = _paged_pages(np.random.RandomState(31), nb, B, D)
    cache = torch.from_numpy(pages.copy()).to(dev)
    bt = torch.tensor([[1, -1], [-1, 0]], dtype=torch.int32, device=dev)          # row 0: page slot 1 empty
    lens = torch.tensor([[3], [6]], dtype=torch.int32, device=dev)
    out = dg.fp8_fp4_paged_mqa_logits(q, cache, torch.from_numpy(wf).to(torch.bfloat16).to(dev), lens, bt,
                                      torch.empty(0, dtype=torch.int32, device=dev), klen)
    ref, mask = np.zeros((T, klen)), np.zeros((T, klen), bool)
    for t in range(T):
        page = bt[t].cpu().numpy()
        for j in range(klen):
            if j >= int(lens[t, 0]) or page[j // B] < 0:          # past the row's length, or no page
                continue
            ref[t, j] = _score(qv[t:t + 1], _key_of_block(pages, int(page[j // B]), j % B, D), w[t:t + 1])[0, 0]
            mask[t, j] = True
    cos, err = _cmp(out, ref, mask)
    print(f"[T13k3] paged dense (2 absent pages) cos={cos:.6f} max_err/ulp={err:.3f}")
    assert cos >= COS_MIN and err <= 1.0, (cos, err)


def test_paged_sparse_with_invalid_blocks(dev):
    """A candidate block id ``bid < 0`` is excluded before any lookup."""
    T, H, D, B, nb = 2, 2, 128, 4, 3
    q, _, qv, _, w, wf = _mk(T, H, D, 16, dev, 41, fp4=False)
    dg._MQA_DIM[0] = D
    pages = _paged_pages(np.random.RandomState(41), nb, B, D)
    cache = torch.from_numpy(pages.copy()).to(dev)
    cand = torch.tensor([[4, -1, 9], [-1, 8, 5]], dtype=torch.int32, device=dev)   # -1: excluded; 9: no page
    dg._MQA_CAND[0] = cand
    out = dg.fp8_fp4_paged_sparse_mqa_logits(q, cache, torch.from_numpy(wf).to(torch.bfloat16).to(dev),
                                             torch.empty(0, dtype=torch.int32, device=dev), cand.shape[1], B)
    c, n = cand.cpu().numpy().astype(np.int64), cand.shape[1] * B
    ref, absent = np.zeros((T, n)), np.zeros((T, n), bool)
    for t in range(T):
        for j in range(n):
            slot = int(c[t, j // B]) + j % B
            absent[t, j] = int(c[t, j // B]) < 0 or slot // B >= nb
            if not absent[t, j]:
                ref[t, j] = _score(qv[t:t + 1], _key_of_block(pages, slot // B, slot % B, D), w[t:t + 1])[0, 0]
    assert absent.sum() == 2 * B + 1, absent.sum()               # whole blocks: 2 x id -1, 1 x id 9
    rows = [[float(v) for v in row] for row in out.float().cpu().tolist()]
    excluded = [rows[t][j] for t in range(T) for j in range(n) if absent[t, j]]
    assert len(excluded) == 2 * B + 1 and all(v < -1e29 for v in excluded), f"excluded ids score: {excluded[:8]}"
    finite = np.array([[rows[t][j] > -1e29 for j in range(n)] for t in range(T)])   # validity off the output
    assert not (finite & absent).any(), "an excluded id produced a finite score"
    ts = torch.tensor([rows[t][j] if finite[t, j] else -1e30 for t in range(T) for j in range(n)], dtype=torch.float32)
    cos, err = _cmp(ts, np.where(finite, ref, 0.0).reshape(-1), finite.reshape(-1))
    print(f"[T13k3] paged sparse (2 negative + 1 past-end block excluded) cos={cos:.6f} max_err/ulp={err:.3f}")
    assert cos >= COS_MIN and err <= 1.0, (cos, err)


def test_paged_sparse_physical_slots(dev):
    T, H, D, B, blk, nb = 2, 2, 128, 4, 16, 4
    q, _, qv, _, w, wf = _mk(T, H, D, 16, dev, 43, fp4=False)
    dg._MQA_DIM[0] = D
    pages = _paged_pages(np.random.RandomState(43), nb, B, D)
    cache = torch.from_numpy(pages.copy()).to(dev)
    bt = torch.tensor([[1, 0, 1, 0, 1, 0, 1, 0], [1, 0, 1, 0, 1, 0, 1, 0]], dtype=torch.int32, device=dev)   # blocks 0..7
    dg._MQA_BT[0] = bt
    cand = torch.tensor([[4, 4], [4, 4]], dtype=torch.int32, device=dev)
    dg._MQA_CAND[0] = cand
    out = dg.fp8_fp4_paged_sparse_mqa_logits(q, cache, torch.from_numpy(wf).to(torch.bfloat16).to(dev),
                                             torch.empty(0, dtype=torch.int32, device=dev), cand.shape[1], B)
    n = cand.shape[1] * B
    c = cand.cpu().numpy().astype(np.int64)
    ref, mask = np.zeros((T, n)), np.zeros((T, n), bool)
    for t in range(T):
        for j in range(n):
            slot = int(c[t, j // B]) * B + j % B
            page = int(bt[t, slot // B].item()) if slot // B < bt.shape[1] else -1
            if page < 0 or page >= nb:
                continue
            ref[t, j] = _score(qv[t:t + 1], _key_of_block(pages, page, slot % B, D), w[t:t + 1])[0, 0]
            mask[t, j] = True
    assert mask.any(), "no candidate block resolved"
    cos, err = _cmp(out, ref, mask)
    print(f"[T13k3] paged sparse physical slots ({int(mask.sum())} resolved) cos={cos:.6f} max_err/ulp={err:.3f}")
    assert cos >= COS_MIN and err <= 1.0, (cos, err)


def test_paged_sparse_with_metadata_block_tables(dev, monkeypatch):
    T, H, D, blk, nb, B = 2, 2, 128, 8, 3, 4
    q, _, qv, _, w, wf = _mk(T, H, D, 16, dev, 55, fp4=False)
    dg._MQA_DIM[0] = D
    pages = _paged_pages(np.random.RandomState(55), nb, blk, D)
    cache = torch.from_numpy(pages.copy()).to(dev)
    bt = torch.tensor([[2, 0, -1], [1, 2, 0]], dtype=torch.int32, device=dev)
    klen = torch.tensor([10, 14], dtype=torch.int32, device=dev)
    qidx = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    cand = torch.tensor([[0, 2, 3, -1], [1, 0, 3, -1]], dtype=torch.int32, device=dev)
    dg._MQA_CAND[0] = cand
    sched = dg.get_paged_sparse_mqa_logits_metadata(klen, bt, qidx, blk, cand, torch.uint8, B)
    monkeypatch.setenv("DEEPINFER_MQA_FORCE_CPU", "1")
    out = dg.fp8_fp4_paged_sparse_mqa_logits(q, cache, torch.from_numpy(wf).to(torch.bfloat16).to(dev), sched, cand.shape[1], B)
    c, n = cand.cpu().numpy().astype(np.int64), cand.shape[1] * B
    bt_np, kl_np = bt.cpu().numpy(), klen.cpu().numpy()
    ref, mask = np.zeros((T, n)), np.zeros((T, n), bool)
    for t in range(T):
        for j in range(n):
            bid = int(c[t, j // B])
            pos = bid * B + (j % B)
            if bid < 0 or pos < 0 or pos >= int(kl_np[t]):
                continue
            mask[t, j] = True
            pg = int(bt_np[t, pos // blk])
            if 0 <= pg < nb:
                ref[t, j] = _score(qv[t:t + 1], _key_of_block(pages, pg, pos % blk, D), w[t:t + 1])[0, 0]
    cos, err = _cmp(out, ref, mask)
    assert cos >= COS_MIN and err <= 1.0, (cos, err)
    assert bool((out.float().cpu().numpy()[~mask] < -1e29).all())
