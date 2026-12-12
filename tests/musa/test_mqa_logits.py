# SPDX-License-Identifier: Apache-2.0
"""T13k: ``deep_gemm`` MQA-logits reference shim vs an explicit torch reference.

The reference is independent of the shim: ue8m0 codes are unpacked as ``2**(code-127)`` with numpy
int64 bit arithmetic (no ``ldexp``, no LUT), e2m1 nibbles through a 16-entry value table (``-0.0``
folded onto ``+0.0``), and both accumulate in fp32.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.musa_ops.shims import deep_gemm_shim as dg  # noqa: E402

H, D, BLK = 4, 128, 8
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
COS = 0.9995



def _fp8(vals: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Exact e4m3 payload for ``vals`` (values are group-scale multiples, well inside e4m3 range)."""
    return (vals.reshape(-1, D // 32, 32) * scale.reciprocal()).reshape(-1, D).to(torch.float8_e4m3fn)


def _pow2(codes: torch.Tensor) -> torch.Tensor:
    # Byte payloads are read through ``Tensor.numpy()``: on this torch_musa build an explicit
    # ``.view(torch.uint8)`` is not byte-faithful (it upcasts to int32 slots) although
    # ``element_size()`` reports 1, so no byte reinterpretation of a dtype view is trusted here.
    flat = codes.reshape(-1).cpu()          # 1-D before numpy(): a 2-D view loses its byte layout
    if flat.dtype == torch.uint8:
        e = np.frombuffer(np.ascontiguousarray(flat.numpy()).tobytes(), dtype=np.uint8).astype(np.int64)
    else:
        e = (np.ascontiguousarray(flat.numpy()).astype(np.int64) & 0xFF)
    # ``astype``, not ``.view``: numpy upcasts in the bit view above, so a byte view of the shift
    # result is not float32-reinterpretable (measured on this build, 2026-12-13).
    return torch.from_numpy(((np.int64(1) << (e - 127))).astype(np.float32)).to(codes.device)


def _unpack(raw: torch.Tensor, dim: int) -> torch.Tensor:
    """Payload -> fp32 values: e2m1 (low nibble first) or e4m3, shape [N, dim]."""
    if raw.element_size() == 1 and raw.dtype in (torch.int8, torch.uint8) and raw.shape[-1] * 2 == dim:
        b = raw.cpu().view(torch.uint8)
        nib = torch.stack([b & 0xF, (b >> 4) & 0xF], dim=-1).reshape(*b.shape[:-1], dim)
        return torch.tensor(E2M1, dtype=torch.float32)[nib.long()]
    return raw.cpu().float()


def _exact(vals: torch.Tensor) -> torch.Tensor:
    """Page values -> the e2m1 grid value the cache actually stores (two's-complement code 8..15)."""
    code = torch.bucketize(vals.cpu().abs(), torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])).to(torch.uint8)
    code = code + (vals.cpu() < 0).to(torch.uint8) * 8
    return torch.tensor(E2M1, dtype=torch.float32)[code.long()]


def _logits(qf: torch.Tensor, kf: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """[T, N] fp32: sum_h relu(q[t,h,:] @ k[n,:]) * w[t,h]."""
    qh = (qf.float() if qf.dim() == 3 else qf.reshape(int(qf.shape[0]), -1, D).float())   # [rows, H, D]
    hd = torch.matmul(qh.float(), kf.to(qh.device).float().t()).relu()  # [rows, H, keys]
    return (hd * w.to(qh.device).float().t().unsqueeze(-1)).sum(1).reshape(int(qh.shape[0]), -1)


def _cos(out: torch.Tensor, ref: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(out.cpu().float().reshape(-1), ref.float().reshape(-1), dim=0).item()


def _mk(T: int, K: int, fp4: bool, dev, seed: int, nq: int = H):
    """Q [T,H,D] / K [K,D] plus their ue8m0 codes (one per 32 columns, [124, 132]); H may be 0
    for a cache-only query. Returns packed operands, K plus codes, and the exact reference values."""
    g = torch.Generator().manual_seed(seed)
    e = torch.randint(124, 132, (T + K, D // 32), generator=g)
    unit = torch.randn(T + K, D // 32, 32, generator=g).sign() * torch.randint(1, 7, (T + K, D // 32, 32), generator=g).float()
    sc = _pow2(e.to(torch.uint8)).reshape(T + K, D // 32).unsqueeze(-1)   # one code per 32 columns
    vals = (unit * sc).view(T + K, D)
    if fp4:
        code = torch.zeros_like(vals, dtype=torch.uint8)
        for c, v in enumerate(E2M1):
            code = torch.where(vals == v, torch.full_like(code, c), code)
        pack = lambda lo, n: (code[lo:lo + n, 0::2] | (code[lo:lo + n, 1::2] << 4)).to(dev).view(torch.int8)
        q, k = pack(0, T), pack(T, K)
    else:
        q = _fp8(vals[:T], sc[:T])
        k = _fp8(vals[T:], sc[T:])
    sf = e.to(torch.uint8).to(dev)
    # exact reference values (no dtype views: only ``reshape``, see _pow2)
    if nq == 0:
        return q, (k, sf[T:]), (vals[:T], vals[T:], sf[T:])
    # exact reference Q: fp4 grid values / fp8 payloads times their group scale (fp4 keeps the scale)
    qh = (vals[:T].reshape(T, D // 32, 32).to(torch.float32) * sc[:T]).reshape(T, -1)
    sfb = sf[:T].contiguous()
    sfqh = sfb.reshape(T, 1, D // 32).expand(T, nq, D // 32).contiguous()   # ue8m0 is shared by heads
    return (q.reshape(T, nq, -1), sfqh), (k, sf[T:]), (qh, vals[T:].float(), sfb)


@pytest.fixture(scope="module")
def dev():
    if not torch.musa.is_available():
        pytest.skip("torch.musa not available")
    return torch.device("musa", 0)


@pytest.mark.parametrize("fp4", [False, True])
def test_mqa_logits_dense_windows(dev, fp4):
    T, K = 6, 16
    q, kv, _ = _mk(T, K, fp4, dev, 7 if fp4 else 3)
    qv = dg._mqa_qh(q, D).reshape(T, H, D)                  # reference: same dequant, explicit matmul
    kref = dg._mqa_dequant(kv, dg._mqa_value_dim(q, kv)).reshape(K, D)
    w = torch.randn(T, H, generator=torch.Generator().manual_seed(11)).to(dev)
    outs = []
    for ks, ke, ch in ((torch.tensor([0, 4, 9, 15]), torch.tensor([16, 16, 12, 15]), slice(0, 4)),
                       (torch.tensor([1, 5, 8, 14]), torch.tensor([15, 14, 11, 16]), slice(2, 6))):
        ks, ke = ks.to(dev).to(torch.int32), ke.to(dev).to(torch.int32)
        out = dg.fp8_fp4_mqa_logits((q[0][ch], q[1][ch]), kv, w[ch], ks[ch], ke[ch], max_seqlen_k=K)
        ref = torch.stack([torch.cat([_logits(qv[i], kref[int(ks[i]):int(ke[i])], w[i:i + 1]).reshape(-1),
                                      out.new_zeros(out.shape[1] - int(ke[i] - ks[i]))]) for i in range(int(ch.start), int(ch.stop))])
        mask = torch.arange(out.shape[1]).unsqueeze(0) < (ke - ks)[ch].long().unsqueeze(1)
        assert out.shape == ref.shape and out.dtype == torch.bfloat16 and _cos(out[mask], ref[mask]) >= COS
        outs.append(out.clone())
    assert not torch.allclose(outs[0], outs[1])


def test_sparse_prefill_candidate_grid(dev):
    T, K, nb = 6, 40, 4
    q, kv, _ = _mk(T, K, True, dev, 21)
    qv = dg._mqa_qh(q, D).reshape(T, H, D)
    kref = dg._mqa_dequant(kv, dg._mqa_value_dim(q, kv)).reshape(K, D)
    w = torch.randn(T, H, generator=torch.Generator().manual_seed(5)).to(dev)
    cand = torch.tensor([[0, 1, 2, -1], [1, 2, 3, 4], [0, -1, -1, 3], [2, 3, 4, -1], [4, 0, 1, 2], [3, -1, 2, 0]],
                        dtype=torch.int32, device=dev)
    dg._MQA_CAND[0] = cand                                         # the caller stashes the block ids
    meta = dg.get_sparse_mqa_logits_metadata(torch.zeros(T, dtype=torch.int32, device=dev), None, K, cand, torch.int8, BLK)
    out = dg.fp8_fp4_sparse_mqa_logits(q, kv, w, meta, nb, BLK, use_unaligned_ks=True)
    pos = cand.long().unsqueeze(-1) * BLK + torch.arange(BLK, device=dev)
    ref = torch.stack([_logits(qv[i], kref[pos[i].clamp(min=0).reshape(-1)], w[i:i + 1]).reshape(-1) for i in range(T)])
    assert _cos(out[pos >= 0], ref[pos >= 0]) >= COS
    alt = cand.clone()
    alt[0, 0] = 3                                                  # a different grid: the output must move
    dg._MQA_CAND[0] = alt
    assert not torch.allclose(dg.fp8_fp4_sparse_mqa_logits(q, kv, w, meta, nb, BLK), out)


def _page_cache(vals: torch.Tensor, dev):
    """[pages, per_page, D] -> FP4_INDEX_KV_FORMAT rows [pages, per_page, 1, per_tok]."""
    code = torch.bucketize(vals.abs(), torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])).to(torch.uint8)
    code = code + (vals < 0).to(torch.uint8) * 8
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    sfc = torch.full(vals.shape[:-1] + (D // 32,), 127, dtype=torch.uint8)
    rec = torch.cat([packed.reshape(-1, D // 2), sfc.reshape(-1, D // 32)], 1)
    return rec.view(*vals.shape[:-1], -1).unsqueeze(2).to(dev), packed.to(dev), sfc


@pytest.mark.parametrize("sparse", [False, True])
def test_paged_block_table_with_empty_pages(dev, sparse):
    T, per_page, pages = 5, 8, 4
    q, _, _ = _mk(T, 0, True, dev, 33, nq=0)
    qf = dg._mqa_qh(q, D).reshape(-1, D)                  # one [H * D] row per query position
    w = torch.randn(T, H, generator=torch.Generator().manual_seed(9)).to(dev)
    klen = torch.tensor([20, 32, 8, 24, 15], dtype=torch.int32, device=dev)
    bt = torch.tensor([[3, 1, 2, -1], [0, 2, 1, 6], [5, -1, -1, -1], [4, 3, 7, 0], [2, 6, -1, -1]],
                      dtype=torch.int32, device=dev)
    vals = torch.randn(8, per_page, D, generator=torch.Generator().manual_seed(4)) * 2
    cache, packed, sfc = _page_cache(vals, dev)
    outs = []
    for scale in (1, 2):
        ww = w * scale
        meta = dg.get_paged_mqa_logits_metadata(klen.unsqueeze(1), per_page, 8, indices=None)
        if sparse:
            cand = torch.stack([torch.div(klen, BLK, rounding_mode="floor") - 1, torch.zeros_like(klen),
                                torch.ones_like(klen) * 2, -torch.ones_like(klen)])
            cand = cand.t().contiguous().to(torch.int32)
            dg._MQA_CAND[0] = cand
            dg._MQA_BT[0] = bt
            out = dg.fp8_fp4_paged_sparse_mqa_logits(q, cache, ww, meta, pages, BLK)
            pos = cand.long().unsqueeze(-1) * BLK + torch.arange(BLK, device=dev)
            valid = (pos >= 0) & (pos < klen.long().unsqueeze(1))
        else:
            out = dg.fp8_fp4_paged_mqa_logits(q, cache, ww, klen.unsqueeze(1), bt, meta, int(klen.max()),
                                              indices=torch.arange(T, device=dev))
            pos = torch.arange(out.shape[1], device=dev).unsqueeze(0).expand(T, -1)
            valid = pos < klen.long().unsqueeze(1)
        # Reference keys: slots of the block table, decoded with the page values (empty page -> zero).
        kmap = {j: vals[bt[i, j].item()] if bt[i, j] >= 0 else torch.zeros(per_page, D) for i in range(T) for j in range(pages)}
        kvals = torch.stack([torch.stack([kmap[i][int(p) // per_page][int(p) % per_page] for p in pos[i]]).to(dev) for i in range(T)])
        ref = torch.stack([_logits(qf[i], _exact(kvals[i]), ww[i:i + 1]).reshape(-1) for i in range(T)])
        assert out.dtype == torch.bfloat16 and _cos(out[valid], ref[valid]) >= COS
        outs.append(out.clone())
    assert not torch.allclose(outs[0], outs[1])
