# SPDX-License-Identifier: Apache-2.0
"""T13Q: the DFlash input kernels of the ``musa`` tilelang_ops backend against explicit torch.

The references below never call ``tilelang_ops.dflash`` / ``dflash_copy`` / ``get_kv_index``; they expand
the CUDA kernels' semantics (``cuda/dflash.py:82-119``, ``cuda/dflash_copy.py:13-82``,
``cuda/get_kv_index.py:69-138``) with plain indexing, so a shared mistake cannot pass twice. Device values
cross as Python floats (``tolist`` rows are ndarrays on this build; ``torch.tensor`` would forward them).
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.model_executor.layers.tilelang_ops import ops  # noqa: E402

DEV = "musa"
COS_MIN = 0.9995
KEYS = ("first_token_positions", "last_valid_offset", "golden_tokens", "sample_positions", "temperatures",
        "top_ps", "top_ks", "seq_seeds", "mtp_info_write_slots")
DTYPES = (torch.int32, torch.int32, torch.int32, torch.int32, torch.float32, torch.float32, torch.int32,
          torch.uint64, torch.int32)


def _host(t: torch.Tensor) -> list:
    """Python values of a tensor in row-major order, via a CPU copy (``tolist`` rows are ndarrays here)."""
    flat = t.detach().float().cpu().reshape(-1).tolist() if t.dtype != torch.uint64 else t.detach().cpu().reshape(-1).tolist()
    return [int(v) if t.dtype == torch.uint64 else float(v) for v in flat]


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


# --- dflash_input_store: out[n, :] = mean_hc x[n, :, :], fp32 accumulate, bf16 store -------------------
def _store_ref(x: torch.Tensor, hc: int) -> torch.Tensor:
    if hc == 1:
        return x[:, 0, :].float().cpu().clone()                               # the copy is exact: compare values
    sums = x.float().sum(1).cpu()                                            # fp32 sum, then one rounding;
    rows = [[float(v) / hc for v in r] for r in sums.tolist()]                # the mean is done on the host
    return torch.tensor(rows, dtype=torch.float32, device="cpu")


@pytest.mark.parametrize("n,hc,D", [(37, 4, 64), (5, 1, 32), (0, 4, 16)])
def test_input_store(n: int, hc: int, D: int) -> None:
    x = torch.randn(n, hc, D, dtype=torch.bfloat16, device=DEV) * 2.0
    buf = torch.randn(n, 3 * D + 4, dtype=torch.bfloat16, device=DEV)   # strided [n, D] window of a wider buffer
    before = buf.clone()
    ops.dflash_input_store_tl(D, hc)(x, buf[:, D:2 * D])
    ref = _store_ref(x, hc)
    rows = buf[:, D:2 * D].float().cpu().tolist()      # plain host rows via the CPU copy
    got = torch.tensor([[float(v) for v in r] for r in rows], dtype=torch.float32, device="cpu")
    for r in range(n):                                  # only the window changes; neighbours keep their bits
        assert torch.equal(before[r, :D].cpu(), buf[r, :D].cpu()) and torch.equal(before[r, 2 * D:].cpu(), buf[r, 2 * D:].cpu())
    if n == 0:
        return
    if hc == 1:                                         # bit-exact copy: same quantized bits, no float detour
        assert (got - ref.to(torch.float32)).abs().max() == 0, "hc_mult=1 must be a bit-exact copy"
    else:
        assert float((got - ref.float()).abs().max()) < 1e-2
        assert _cos(got, ref) >= COS_MIN


# --- copy_dflash_decode_input: src rows first, padding rows fill the tail; follower copies ftp only ------
def _mtp(n: int, base: int) -> dict:
    vals = [base + i for i in range(n)]
    return {k: (torch.tensor([float(v) + 0.5 for v in vals], dtype=torch.float32, device=DEV)
                if d is torch.float32 else torch.tensor(vals, dtype=d, device=DEV))
            for k, d in zip(KEYS, DTYPES, strict=True)}


def _copy_ref(dst: dict, src: dict, pad: dict, has_driver: bool) -> dict:
    n_src, n_dst = len(_host(dst["first_token_positions"])), len(_host(src["first_token_positions"]))
    out = {}
    for k in KEYS:
        want = _host(dst[k])
        if has_driver or k == "first_token_positions":
            for i in range(min(n_src, n_dst)):
                want[i] = _host(src[k])[i]
            for i in range(n_src, n_dst):
                want[i] = _host(pad[k])[i - n_src]
        out[k] = want
    return out


@pytest.mark.parametrize("n_src,n_dst,has_driver", [(7, 16, True), (7, 16, False), (0, 9, True), (9, 9, True)])
def test_copy_decode_input(n_src: int, n_dst: int, has_driver: bool) -> None:
    src, pad, dst = _mtp(n_src, 10), _mtp(n_dst, 100), _mtp(n_dst, 1000)
    args = [src[k] if has_driver or k == "first_token_positions" else None for k in KEYS]
    args += [pad[k] if has_driver or k == "first_token_positions" else None for k in KEYS]
    args += [dst[k] for k in KEYS]
    ops.copy_dflash_decode_input_tl(has_driver)(*args)
    want = _copy_ref(dst, src, pad, has_driver)
    for k in KEYS:
        assert _host(dst[k]) == want[k], k


# --- fused_dflash_get_input: contract of cuda/get_kv_index.py:94-138 (and get_kv_index.py:155-205) -----
def _fused_ref(sm: list, pos: list, ftp: list, lvo: list, swa: int, bs: int, win: int, padded: int) -> tuple:
    kv_len = win + bs
    newx, posd, kvi = [], [], []
    for r, f in enumerate(ftp):
        if f < 0:
            newx += [-1] * bs
            posd += [0] * bs
            kvi.append([-1] * padded)
            continue
        so = sm[f] - pos[f] % swa
        ap = pos[f] + lvo[r]
        newx += [(ap + 1 + b) % swa + so for b in range(bs)]
        posd += [ap + 1 + b for b in range(bs)]
        kvi.append([(ap - win + 1 + c) % swa + so if c < kv_len and ap - win + 1 + c >= 0 else -1
                    for c in range(padded)])
    return newx, posd, [x for x in kvi for _ in range(bs)]


@pytest.mark.parametrize("rc,pad,bs,swa,seed", [(13, 3, 5, 2048, 7), (6, 0, 3, 16, 11), (0, 0, 5, 128, 13)])
@pytest.mark.parametrize("mask,gfr", [(True, True), (False, False)])
def test_fused_dflash_input(rc: int, pad: int, bs: int, swa: int, seed: int, mask: bool, gfr: bool) -> None:
    win = 128 if swa == 2048 else 4
    kv_len, padded = win + bs, (win + bs + 63) // 64 * 64
    g = torch.Generator(device="cpu").manual_seed(seed)
    lens = torch.randint(1, 16, (max(rc, 1),), generator=g).tolist()
    ftp = [sum(lens[:i]) for i in range(rc)]
    for i in range(rc - pad, rc):
        ftp[i] = -1
    total_q = max(sum(lens[:rc]), 1)
    sm = [int(v) for v in (torch.randint(0, 100000, (total_q,), generator=g) * 64).tolist()]
    pos = [int(v) for v in torch.randint(0, 5000, (total_q,), generator=g).tolist()]
    pos[0], lvo = 0, [int(v) for v in torch.randint(0, 6, (max(rc, 1),), generator=g).tolist()]  # kv pos < 0

    d = lambda v, t=torch.int32: torch.tensor(v, dtype=t, device=DEV)  # noqa: E731
    outs = [torch.full((rc, bs), 7, dtype=torch.int32, device=DEV), torch.full((rc, bs), 7, dtype=torch.int32, device=DEV),
            torch.full((rc, bs), 7, dtype=torch.int32, device=DEV)]
    vtm = torch.zeros((rc, bs), dtype=torch.bool, device=DEV) if mask else None
    gfo = torch.ones((rc, bs), dtype=torch.bool, device=DEV) if gfr else None
    kv = torch.full((rc * bs, padded), 7, dtype=torch.int32, device=DEV)
    ops.get_fused_dflash_get_input_tl(swa, padded, mask, gfr)(d(sm), d(pos), d(ftp), d(lvo), *outs, vtm, gfo, kv, kv_len, win)
    newx, posd, kvi = _fused_ref(sm, pos, ftp, lvo, swa, bs, win, padded)
    assert _host(outs[0]) == newx, "newx_slot_mapping"
    assert _host(outs[1]) == posd, "positions"
    assert _host(outs[2]) == [0] * (rc * bs), "input_ids"
    assert _host(kv) == [v for row in kvi for v in row], "kv_index"
    if mask:
        assert _host(vtm) == [f >= 0 for f in ftp for _ in range(bs)], "valid_token_mask"
    if gfr:
        assert not any(_host(gfo)), "gate_force_random"
