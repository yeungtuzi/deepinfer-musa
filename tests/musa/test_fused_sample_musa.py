"""T13S: MUSA ``fused_sample_tl`` against a pure-numpy reference."""

import numpy as np
import pytest
import torch

import deepinfer.model_executor.layers.tilelang_ops.ops as _ops_mod  # noqa: F401  (installs the MUSA import shims)
from deepinfer.model_executor.layers.tilelang_ops import ops
from deepinfer.model_executor.layers.tilelang_ops.musa import fused_sample_ops as fso

VOCAB, ROWS, DEV = 64, 48, "cpu"


def _ref(x: np.ndarray, temps, top_p, top_k, seeds, pos, keep=None):
    """numpy reference: lse, retained mask (or ``keep``), renormalized logprobs, curand sample."""
    s = (x * (1.0 / np.asarray(temps, dtype=np.float32))[:, None]).astype(np.float32)
    m, lse1 = s.max(-1, keepdims=True), -s.max(-1)  # m is (rows, 1), lse1 is (rows,)
    lse0 = -np.log(np.exp(s - m).sum(-1))
    p = np.exp(s.astype(np.float64) - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    ps = np.floor(np.asarray(top_p, np.float64) * 2**31).astype(np.int64) + 1
    ks = np.where((top_k >= 0) & (top_k < p.shape[1]), top_k, p.shape[1] + 1)
    # Radix-filter semantics: smallest descending prefix whose cumulative mass
    # reaches ps, intersected with the ks-wide top_k prefix (see _filter).
    srt = np.sort(p, axis=-1)[:, ::-1]
    prev = np.concatenate([np.zeros_like(srt[:, :1]), srt.cumsum(-1)[:, :-1]], -1)
    n_p = np.where(prev * 2**31 < ps[:, None], np.arange(p.shape[1]) + 1, 0).max(-1).clip(1)
    cut = np.minimum(ks, n_p)
    thr = np.take_along_axis(srt, np.minimum(cut - 1, p.shape[1] - 1)[:, None], 1).squeeze(1) * (1.0 - 2.0**-52)
    rise = p > np.minimum(thr[:, None] * (1.0 - 2.0**-52), np.nextafter(thr[:, None], 0.0))  # 2-ulp slack on the boundary
    tie = p == thr[:, None]
    mask = rise | tie  # budget loop below caps ties at ``cut`` in token order
    for r in range(p.shape[0]):  # CUDA keeps the first (cut - mass_at_cut) ties in token order
        mask[r, np.flatnonzero(tie[r])[int(cut[r] - rise[r].sum()) :]] = False
    mask = mask if keep is None else (keep & mask)  # keep = implementation mask; intersect once more
    lp = np.where(mask, s + lse1[:, None], -np.inf).astype(np.float32)
    lp = lp - np.log(np.where(mask, np.exp(lp), 0).sum(-1, keepdims=True))
    u = np.array([fso._curand_words(int(a) & (2**64 - 1), int(b) * 3, 1)[0] + 1 for a, b in zip(seeds, pos)]) * 2.0**-32
    cdf = np.cumsum(np.where(mask, np.exp(lp), 0.0), -1)
    ids = (cdf > (u * cdf[:, -1])[:, None]).argmax(-1)
    return lse0, lse1, mask, lp, np.where(cdf[:, -1] > 0, ids, p.argmax(-1)).astype(np.int32)


def _inputs(rows=ROWS, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(rows, VOCAB, generator=g),
        torch.full((rows,), 0.7),
        torch.ones(rows),
        torch.full((rows,), -1, dtype=torch.int32),
        torch.randint(0, 10**6, (rows,), generator=g, dtype=torch.int32),
        torch.randint(0, 2**40, (rows,), generator=g, dtype=torch.int64),
    )


def _run(x, t, p, k, pos, seeds):
    out = {"lp": torch.empty(x.shape), "ids": torch.empty(x.shape[0], dtype=torch.int32), "lse": torch.empty(x.shape[0], 2)}
    dummy = torch.empty(x.shape[0], dtype=torch.int32)
    ops.fused_sample_tl(x.shape[1], True, False)(x, t, p, k, pos, seeds, None, out["lp"], out["ids"], x, None, dummy, None, None, None, 0, out["lse"])
    out["keep"] = fso._filter(x * (1.0 / t).unsqueeze(1), p.float(), k.int()).numpy()
    return out


def _params(kind, rows, g):
    t, p, k = torch.full((rows,), 0.7), torch.ones(rows), torch.full((rows,), -1, dtype=torch.int32)
    if kind == "top_k":
        k[:] = torch.randint(1, VOCAB + 1, (rows,), generator=g, dtype=torch.int32)
    elif kind == "top_p":
        p[:] = torch.rand(rows, generator=g) * 0.9 + 0.1
    elif kind == "both":
        k[:] = torch.randint(3, 20, (rows,), generator=g, dtype=torch.int32)
        p[:] = torch.rand(rows, generator=g) * 0.8 + 0.2
    elif kind == "ties":
        x = torch.zeros(rows, VOCAB)
        x[:, ::2] = -0.0
        x.scatter_(1, torch.randint(0, VOCAB, (rows, 4), generator=g), 0.5)
        return x, t, p, k
    return torch.randn(rows, VOCAB, generator=g), t, p, k


@pytest.mark.parametrize("kind", ["plain", "top_k", "top_p", "both", "ties"])
def test_fused_sample_tl_matches_reference(kind):
    g = torch.Generator().manual_seed(11)
    x, t, p, k = _params(kind, ROWS, g)
    pos = torch.randint(0, 2**30, (ROWS,), generator=g, dtype=torch.int32)
    seeds = torch.randint(0, 2**63 - 1, (ROWS,), generator=g, dtype=torch.int64)
    out = _run(x, t, p, k, pos, seeds)
"""T13S: MUSA ``fused_sample_tl`` against a pure-numpy reference."""

import numpy as np
import pytest
import torch

import deepinfer.model_executor.layers.tilelang_ops.ops as _ops_mod  # noqa: F401  (installs the MUSA import shims)
from deepinfer.model_executor.layers.tilelang_ops import ops
from deepinfer.model_executor.layers.tilelang_ops.musa import fused_sample_ops as fso

VOCAB, ROWS, DEV = 64, 48, "cpu"


def _ref(x: np.ndarray, temps, top_p, top_k, seeds, pos, keep=None):
    """numpy reference: lse, retained mask (or ``keep``), renormalized logprobs, curand sample."""
    s = (x * (1.0 / np.asarray(temps, dtype=np.float32))[:, None]).astype(np.float32)
    m, lse1 = s.max(-1, keepdims=True), -s.max(-1)  # m is (rows, 1), lse1 is (rows,)
    lse0 = -np.log(np.exp(s - m).sum(-1))
    p = np.exp(s.astype(np.float64) - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    ps = np.floor(np.asarray(top_p, np.float64) * 2**31).astype(np.int64) + 1
    ks = np.where((top_k >= 0) & (top_k < p.shape[1]), top_k, p.shape[1] + 1)
    # Radix-filter semantics: smallest descending prefix whose cumulative mass
    # reaches ps, intersected with the ks-wide top_k prefix (see _filter).
    srt = np.sort(p, axis=-1)[:, ::-1]
    prev = np.concatenate([np.zeros_like(srt[:, :1]), srt.cumsum(-1)[:, :-1]], -1)
    n_p = np.where(prev * 2**31 < ps[:, None], np.arange(p.shape[1]) + 1, 0).max(-1).clip(1)
    cut = np.minimum(ks, n_p)
    thr = np.take_along_axis(srt, np.minimum(cut - 1, p.shape[1] - 1)[:, None], 1).squeeze(1) * (1.0 - 2.0**-52)
    rise = p > np.minimum(thr[:, None] * (1.0 - 2.0**-52), np.nextafter(thr[:, None], 0.0))  # 2-ulp slack on the boundary
    tie = p == thr[:, None]
    mask = rise | tie  # budget loop below caps ties at ``cut`` in token order
    for r in range(p.shape[0]):  # CUDA keeps the first (cut - mass_at_cut) ties in token order
        mask[r, np.flatnonzero(tie[r])[int(cut[r] - rise[r].sum()) :]] = False
    mask = mask if keep is None else (keep & mask)  # keep = implementation mask; intersect once more
    lp = np.where(mask, s + lse1[:, None], -np.inf).astype(np.float32)
    lp = lp - np.log(np.where(mask, np.exp(lp), 0).sum(-1, keepdims=True))
    u = np.array([fso._curand_words(int(a) & (2**64 - 1), int(b) * 3, 1)[0] + 1 for a, b in zip(seeds, pos)]) * 2.0**-32
    cdf = np.cumsum(np.where(mask, np.exp(lp), 0.0), -1)
    ids = (cdf > (u * cdf[:, -1])[:, None]).argmax(-1)
    return lse0, lse1, mask, lp, np.where(cdf[:, -1] > 0, ids, p.argmax(-1)).astype(np.int32)


def _inputs(rows=ROWS, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(rows, VOCAB, generator=g),
        torch.full((rows,), 0.7),
        torch.ones(rows),
        torch.full((rows,), -1, dtype=torch.int32),
        torch.randint(0, 10**6, (rows,), generator=g, dtype=torch.int32),
        torch.randint(0, 2**40, (rows,), generator=g, dtype=torch.int64),
    )


def _run(x, t, p, k, pos, seeds):
    out = {"lp": torch.empty(x.shape), "ids": torch.empty(x.shape[0], dtype=torch.int32), "lse": torch.empty(x.shape[0], 2)}
    dummy = torch.empty(x.shape[0], dtype=torch.int32)
    ops.fused_sample_tl(x.shape[1], True, False)(x, t, p, k, pos, seeds, None, out["lp"], out["ids"], x, None, dummy, None, None, None, 0, out["lse"])
    out["keep"] = fso._filter(x * (1.0 / t).unsqueeze(1), p.float(), k.int()).numpy()
    return out


def _params(kind, rows, g):
    t, p, k = torch.full((rows,), 0.7), torch.ones(rows), torch.full((rows,), -1, dtype=torch.int32)
    if kind == "top_k":
        k[:] = torch.randint(1, VOCAB + 1, (rows,), generator=g, dtype=torch.int32)
    elif kind == "top_p":
        p[:] = torch.rand(rows, generator=g) * 0.9 + 0.1
    elif kind == "both":
        k[:] = torch.randint(3, 20, (rows,), generator=g, dtype=torch.int32)
        p[:] = torch.rand(rows, generator=g) * 0.8 + 0.2
    elif kind == "ties":
        x = torch.zeros(rows, VOCAB)
        x[:, ::2] = -0.0
        x.scatter_(1, torch.randint(0, VOCAB, (rows, 4), generator=g), 0.5)
        return x, t, p, k
    return torch.randn(rows, VOCAB, generator=g), t, p, k


@pytest.mark.parametrize("kind", ["plain", "top_k", "top_p", "both", "ties"])
def test_fused_sample_tl_matches_reference(kind):
    g = torch.Generator().manual_seed(11)
    x, t, p, k = _params(kind, ROWS, g)
    pos = torch.randint(0, 2**30, (ROWS,), generator=g, dtype=torch.int32)
    seeds = torch.randint(0, 2**63 - 1, (ROWS,), generator=g, dtype=torch.int64)
    out = _run(x, t, p, k, pos, seeds)
    lse0, lse1, mask, lp, ids = _ref(x.numpy(), t.numpy(), p.numpy(), k.numpy(), seeds.numpy(), pos.numpy(), keep=out["keep"])
    d0 = np.nanmax(np.abs(out["lse"][:, 0].numpy() - lse0) / np.maximum(np.abs(lse0), 1.0))
    d1 = np.nanmax(np.abs(out["lse"][:, 1].numpy() - lse1) / np.maximum(np.abs(lse1), 1.0))
    assert max(d0, d1) < 1e-5, f"lse relative max diff {d0:.2e}/{d1:.2e}"
    fin = np.isfinite(lp)
    assert np.array_equal(np.isfinite(out["lp"].numpy()), fin) and mask.sum(1).min() > 0
    got = out["lp"].numpy()[fin]
    cos = float(np.dot(got.astype(np.float64), lp[fin].astype(np.float64)) / (np.linalg.norm(got.astype(np.float64)) * np.linalg.norm(lp[fin].astype(np.float64))))
    assert cos >= 0.9995 and np.allclose(got, lp[fin], atol=1e-5)
    assert np.all(fin[np.arange(ROWS), out["ids"].numpy()]), "sampled token must be retained"
    assert (out["ids"].numpy() == ids).mean() >= 0.9, f"token agreement {(out['ids'].numpy() == ids).mean():.2f}"


def test_fused_sample_tl_seed_reproducibility_and_distribution():
    x, t, p, k, pos, seeds = _inputs(seed=2)
    k[:] = 8
    first, second = _run(x, t, p, k, pos, seeds), _run(x, t, p, k, pos, seeds)
    assert torch.equal(first["ids"], second["ids"]), "same seeds must reproduce"
    assert not torch.equal(first["ids"], _run(x.flip(0), t, p, k, pos, seeds)["ids"])
    counts, trials = torch.zeros(VOCAB), 64
    for r in range(trials):
        g = torch.Generator().manual_seed(1000 + r)
        pos = torch.randint(0, 2**30, (ROWS,), generator=g, dtype=torch.int32)
        seeds = torch.randint(0, 2**63 - 1, (ROWS,), generator=g, dtype=torch.int64)
        counts.add_(torch.bincount(_run(x, t, p, k, pos, seeds)["ids"].long(), minlength=VOCAB))
    q = np.exp(_ref(x.numpy(), t.numpy(), p.numpy(), k.numpy(), seeds.numpy(), pos.numpy())[3])
    q = np.where(np.isfinite(q), q, 0).mean(0)
    tv = 0.5 * np.abs(counts.numpy() / counts.sum().item() - q).sum()
    assert tv < 0.1, f"TV distance {tv:.3f} (4-sigma binomial band at {ROWS * trials} draws)"


def test_fused_sample_tl_greedy_and_reject():
    x, t, p, k, pos, seeds = _inputs(seed=3)
    t[::2] = 0.0
    assert torch.equal(_run(x, t, p, k, pos, seeds)["ids"][::2], x[::2].argmax(-1).int()), "T<=0 must be greedy"
    out = {"lp": torch.empty(ROWS, VOCAB), "ids": torch.empty(ROWS, dtype=torch.int32), "lse": torch.empty(ROWS, 2)}
    acc, dsel, aprob = torch.empty(ROWS, dtype=torch.bool), torch.empty(ROWS), torch.empty(ROWS)
    draft = out["lp"] = _run(x, torch.ones(ROWS), torch.ones(ROWS), k, pos, seeds)["lp"].clone()
    draft_id = torch.randint(0, VOCAB, (ROWS,), generator=torch.Generator().manual_seed(7), dtype=torch.int32)
    draft_id[::3] = -1
    ops.fused_sample_tl(VOCAB, True, True)(
        x, torch.ones(ROWS), torch.ones(ROWS), k, pos, seeds, torch.ones(ROWS, dtype=torch.bool), out["lp"], out["ids"],
        draft, torch.arange(ROWS, dtype=torch.int32), draft_id, acc, dsel, aprob, 0, out["lse"],
    )
    assert not bool(acc[::3].any()) and torch.isneginf(dsel[::3]).all()
    picked = draft.gather(1, draft_id.clamp(min=0).long().unsqueeze(1)).squeeze(1)
    ok = torch.arange(ROWS) % 3 != 0
    assert torch.equal(dsel[ok], picked[ok])
    assert torch.equal(out["ids"][ok & acc], draft_id[ok & acc]) and bool(((aprob >= 0) & (aprob <= 1)).all())
    d0 = np.nanmax(np.abs(out["lse"][:, 0].numpy() - lse0) / np.maximum(np.abs(lse0), 1.0))
    d1 = np.nanmax(np.abs(out["lse"][:, 1].numpy() - lse1) / np.maximum(np.abs(lse1), 1.0))
    assert max(d0, d1) < 1e-5, f"lse relative max diff {d0:.2e}/{d1:.2e}"
    fin = np.isfinite(lp)
    assert np.array_equal(np.isfinite(out["lp"].numpy()), fin) and mask.sum(1).min() > 0
    got = out["lp"].numpy()[fin]
    cos = float(np.dot(got.astype(np.float64), lp[fin].astype(np.float64)) / (np.linalg.norm(got.astype(np.float64)) * np.linalg.norm(lp[fin].astype(np.float64))))
    assert cos >= 0.9995 and np.allclose(got, lp[fin], atol=1e-5)
    assert np.all(fin[np.arange(ROWS), out["ids"].numpy()]), "sampled token must be retained"
    assert (out["ids"].numpy() == ids).mean() >= 0.9, f"token agreement {(out['ids'].numpy() == ids).mean():.2f}"


def test_fused_sample_tl_seed_reproducibility_and_distribution():
    x, t, p, k, pos, seeds = _inputs(seed=2)
    k[:] = 8
    first, second = _run(x, t, p, k, pos, seeds), _run(x, t, p, k, pos, seeds)
    assert torch.equal(first["ids"], second["ids"]), "same seeds must reproduce"
    assert not torch.equal(first["ids"], _run(x.flip(0), t, p, k, pos, seeds)["ids"])
    counts, trials = torch.zeros(VOCAB), 64
    for r in range(trials):
        g = torch.Generator().manual_seed(1000 + r)
        pos = torch.randint(0, 2**30, (ROWS,), generator=g, dtype=torch.int32)
        seeds = torch.randint(0, 2**63 - 1, (ROWS,), generator=g, dtype=torch.int64)
        counts.add_(torch.bincount(_run(x, t, p, k, pos, seeds)["ids"].long(), minlength=VOCAB))
    q = np.exp(_ref(x.numpy(), t.numpy(), p.numpy(), k.numpy(), seeds.numpy(), pos.numpy())[3])
    q = np.where(np.isfinite(q), q, 0).mean(0)
    tv = 0.5 * np.abs(counts.numpy() / counts.sum().item() - q).sum()
    assert tv < 0.1, f"TV distance {tv:.3f} (4-sigma binomial band at {ROWS * trials} draws)"


def test_fused_sample_tl_greedy_and_reject():
    x, t, p, k, pos, seeds = _inputs(seed=3)
    t[::2] = 0.0
    assert torch.equal(_run(x, t, p, k, pos, seeds)["ids"][::2], x[::2].argmax(-1).int()), "T<=0 must be greedy"
    out = {"lp": torch.empty(ROWS, VOCAB), "ids": torch.empty(ROWS, dtype=torch.int32), "lse": torch.empty(ROWS, 2)}
    acc, dsel, aprob = torch.empty(ROWS, dtype=torch.bool), torch.empty(ROWS), torch.empty(ROWS)
    draft = out["lp"] = _run(x, torch.ones(ROWS), torch.ones(ROWS), k, pos, seeds)["lp"].clone()
    draft_id = torch.randint(0, VOCAB, (ROWS,), generator=torch.Generator().manual_seed(7), dtype=torch.int32)
    draft_id[::3] = -1
    ops.fused_sample_tl(VOCAB, True, True)(
        x, torch.ones(ROWS), torch.ones(ROWS), k, pos, seeds, torch.ones(ROWS, dtype=torch.bool), out["lp"], out["ids"],
        draft, torch.arange(ROWS, dtype=torch.int32), draft_id, acc, dsel, aprob, 0, out["lse"],
    )
    assert not bool(acc[::3].any()) and torch.isneginf(dsel[::3]).all()
    picked = draft.gather(1, draft_id.clamp(min=0).long().unsqueeze(1)).squeeze(1)
    ok = torch.arange(ROWS) % 3 != 0
    assert torch.equal(dsel[ok], picked[ok])
    assert torch.equal(out["ids"][ok & acc], draft_id[ok & acc]) and bool(((aprob >= 0) & (aprob <= 1)).all())
