"""MUSA pure-PyTorch ``fused_sample_tl`` (T13S).  ``to-be-GPU-ized``: see
``docs/musa/T13S_FUSED_SAMPLE.md`` and ``docs/musa/SLOW_OPS_BACKLOG.md``.

Contract = ``cuda/fused_sample.py`` (factory args, buffer order, in-place writes) +
``random_sampling.py``.  Semantics follow the CUDA/TileLang sources, which differ from
``fused_sample_ref`` in ways that do not change a P4-visible token:

* **RNG.** ``T.rng_init(seed, seq)`` lowers to ``curand_init(seed, seq, 0, &state)`` and
  ``T.rng_rand()`` to ``curand(&state)`` (``cuda/language/random.py`` +
  ``src/cuda/codegen/codegen_cuda.cc:5010-5035``): cuRAND Philox4_32_10 with
  ``ctr = (0, 0, seq_lo, seq_hi)``, ``key = (0, 0)``, ``STATE = offset & 3``.
  ``seq = sample_positions * 3 + {0 fresh, 1 residual, 2 verify}``.  ``rng_rand_float(32)`` is
  ``_curand_uniform / 2**32``.  Token ids equal ``random_sampling_ref``'s (both hash to ~24-bit).
* **Filter.** ``1/T`` in fp32; no T==0 branch in the kernel (callers clamp at ``SAMPLING_EPS``,
  ``sampling_params.py:76``).  ``top_p`` active iff ``< 1``, threshold ``floor(p*2**31)+1`` in
  true-softmax mass; ``ks = vocab+1`` unless ``0 <= top_k < vocab`` (so ``top_k == 0`` is not
  greedy); ties at the cut keep ascending token order.  ``logprobs`` renormalized over the
  retained set, ``-inf`` elsewhere.  ``temperatures <= 0`` falls back to ``argmax`` (the kernel
  would divide by zero).
* **Reject sampling (full).** Verify rows whose draft id is retained use the kernel branch
  (accept iff ``u32 < exp(min(lp_t - lp_d, 0))``, acceptance ~ ``accept_probs``).  Verify rows
  with a negative or cut-off draft id reject, then sample the residual ``max(q - alpha p, 0)``
  (``alpha = exp(-DRAFT_PROB_PENALTY)``), falling back to the first max logit on zero mass.
  Fresh rows keep their target sample with ``accept_probs = 1``.
"""

import os
import sys
from typing import Any

import numpy as np
import torch

from deepinfer.model_executor.layers.tilelang_ops.common import DRAFT_PROB_PENALTY

_U32 = 0xFFFFFFFF
_SCALE = float(1 << 31)
_M0, _M1 = 0xD2511F53, 0xCD9E8D57
_W0, _W1 = 0x9E3779B9, 0xBB67AE85


def _philox(x: int, z: int, kx: int, ky: int) -> list[int]:
    """``curand_Philox4x32_10`` from counter ``(0, 0, x, z)``: output words (0..3)."""
    y = w = 0
    for _ in range(10):
        p0, p1 = _M0 * x, _M1 * z
        x, y, z, w = ((p1 >> 32) ^ y ^ kx) & _U32, p1 & _U32, ((p0 >> 32) ^ w ^ ky) & _U32, p0 & _U32
        kx, ky = (kx + _W0) & _U32, (ky + _W1) & _U32
    return [x, y, z, w]


def _curand_words(seed: int, seq: int, n: int) -> list[int]:
    """First ``n`` words of ``curand(..)`` after ``curand_init(seed, seq, 0)``."""
    seed, seq = seed & (2**64 - 1), seq & (2**64 - 1)
    words = _philox(seq & _U32, seq >> 32, seed & _U32, seed >> 32)
    return [words[i % 4] for i in range(n)]


def _filter(scaled: torch.Tensor, top_p: torch.Tensor, top_k: torch.Tensor) -> torch.Tensor:
    """Retained mask with the CUDA radix-filter thresholds (computed on the host).

    Pass r compares the mass strictly above the current bucket (``prev``) with ``ps =
    floor(top_p*2**31)+1``; the final pass keeps ``p > thr`` (``thr`` = mass at rank cut-1, one
    ulp below) and, on the cut bucket, the first ``ks - |p>thr|`` equal tokens in ascending token
    order.  ``top_p == 1`` passes everything, ``top_k < 0`` keeps all ranks.  Host-side because
    this build's muDNN Softmax rejects float64 and float ops on device ``where`` results are
    unreliable (T13S, AGENTS §2.15).
    """
    rows, vocab = scaled.shape
    x, p, k = scaled.cpu().double().numpy(), top_p.cpu().double().numpy(), top_k.cpu().numpy()
    ps = np.clip(np.floor(p * _SCALE) + 1, 1, _SCALE + 1).astype(np.int64)
    ks = np.where((k >= 0) & (k < vocab), k, vocab + 1).astype(np.int64)
    e = np.exp(x - x.max(-1, keepdims=True))
    probs = e / e.sum(-1, keepdims=True)
    srt = np.sort(probs, -1)[:, ::-1]
    prev = np.concatenate([np.zeros_like(srt[:, :1]), srt.cumsum(-1)[:, :-1]], -1)
    n_p = np.where(prev * _SCALE < ps[:, None], np.arange(vocab) + 1, 0).max(-1).clip(1)
    cut = np.minimum(ks, n_p)
    thr = np.take_along_axis(srt, np.minimum(cut - 1, vocab - 1)[:, None], 1).squeeze(1) * (1.0 - 2.0**-52)
    rise = probs > thr[:, None]
    tie = (probs == thr[:, None]) & ~rise
    keep = rise | tie
    for r in range(rows):  # cap the cut bucket's ties at ks in ascending token order
        keep[r, np.flatnonzero(tie[r])[int(cut[r] - rise[r].sum()) :]] = False
    return torch.from_numpy(keep).to(scaled.device)


def _logprobs(scaled: torch.Tensor, keep: torch.Tensor, greedy: torch.Tensor, dev: Any) -> torch.Tensor:
    """``logprobs = x - lse`` over the retained set, computed on the host (T13S, to-be-GPU-ized).

    This build returns non-zero results for ``4.2786488 - 4.2786488`` when the whole logprob
    pipeline runs on the device in one call (observed 1e30 / +4.16 where 0 is expected), while
    each op in isolation is correct; AGENTS §2.15 allows the numpy + H2D fallback here.
    """
    x, k, g = scaled.cpu().double().numpy(), keep.cpu().numpy(), greedy.cpu().numpy()[:, None]
    k = k & ~g
    m = np.where(k, x, -np.inf).max(-1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    lp = np.where(k, x - m, -np.inf)
    denom = np.where(k, np.exp(lp), 0.0).sum(-1, keepdims=True)
    log_denom = np.log(np.where(denom > 0.0, denom, 1.0))
    lp = np.where(k, lp - log_denom, -np.inf)
    return torch.from_numpy(np.where(g, 0.0, lp).astype(np.float32)).to(dev)


def _sample_host(
    probs: torch.Tensor, weights: torch.Tensor, seeds: torch.Tensor, pos: torch.Tensor, case: int, dev: Any
) -> torch.Tensor:
    """Weighted CDF sample on the host with the cuRAND draw for stream ``seed * 3 + case``."""
    w = weights.cpu().numpy().astype(np.float64)
    cdf = np.cumsum(w, -1)
    total = cdf[:, -1]
    keys = seeds.cpu().tolist()
    u = np.array([_curand_words(int(a) & (2**64 - 1), int(b) * 3 + case, 1)[0] for a, b in zip(keys, pos.cpu().tolist())])
    u = (u.astype(np.float64) + 1.0) * 2.0**-32
    hit = np.where(cdf > (u * total)[:, None], cdf, np.inf).argmin(-1)
    out = np.where(total > 0, hit, probs.cpu().numpy().argmax(-1))
    return torch.from_numpy(out.astype(np.int32)).to(dev)


_DEBUG_CALLS = 0


def fused_sample_tl(vocab_size: int, do_sample: bool, do_reject_sampling: bool) -> Any:
    assert vocab_size >= 32, "fused_sample requires vocab_size >= 32"
    assert not do_reject_sampling or do_sample, "reject sampling requires sampling"

    def _fused_sample(
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_p: torch.Tensor,
        top_k: torch.Tensor,
        sample_positions: torch.Tensor | None,
        seq_seeds: torch.Tensor | None,
        is_verify: torch.Tensor | None,
        logprobs: torch.Tensor,
        candidate_token_ids: torch.Tensor | None,
        last_nextn_token_logprobs: torch.Tensor,
        mtp_info_read_rows: torch.Tensor | None,
        last_next_n_token_ids: torch.Tensor,
        accept_result_verify: torch.Tensor | None,
        draft_selected_logprobs: torch.Tensor | None,
        accept_probs: torch.Tensor | None,
        seed_offset: int,
        lse_workspace: torch.Tensor,
    ) -> None:
        if logits.shape[0] == 0:
            return
        if (
            not do_reject_sampling
            and logits.device.type == "musa"
            and logits.shape[-1] >= 2
            and os.environ.get("DEEPINFER_MUSA_DEBUG_SAMPLE") != "1"
            and os.environ.get("DEEPINFER_MUSA_FAST_SAMPLE", "1") != "0"
        ):
            from deepinfer.musa_ops.kernels.mp31_gemm_musa import fused_sample_greedy_fast_musa

            if fused_sample_greedy_fast_musa(
                logits,
                temperatures,
                top_p,
                top_k,
                logprobs,
                candidate_token_ids,
                lse_workspace,
                bool(do_sample),
            ):
                return
        if logits.device.type == "musa" and logits.shape[-1] >= 2 and os.environ.get("DEEPINFER_MUSA_DEBUG_SAMPLE") != "1":
            from deepinfer.musa_ops.kernels.mp31_gemm_musa import fused_sample_general_musa

            if fused_sample_general_musa(
                logits,
                temperatures,
                top_p,
                top_k,
                sample_positions,
                seq_seeds,
                is_verify,
                logprobs,
                candidate_token_ids,
                last_nextn_token_logprobs if do_reject_sampling else None,
                mtp_info_read_rows if do_reject_sampling else None,
                last_next_n_token_ids if do_reject_sampling else None,
                accept_result_verify,
                draft_selected_logprobs,
                accept_probs,
                seed_offset,
                lse_workspace,
                DRAFT_PROB_PENALTY,
                bool(do_sample),
                bool(do_reject_sampling),
            ):
                return
        if (
            not do_reject_sampling
            and logits.device.type == "musa"
            and logits.shape[-1] >= 2
            and os.environ.get("DEEPINFER_MUSA_DEBUG_SAMPLE") != "1"
            and os.environ.get("DEEPINFER_MUSA_FAST_SAMPLE", "1") != "0"
        ):
            temps = temperatures.float()
            max_temp = float(temps.reshape(-1).max(dim=0).values.item())
            if max_temp <= 1e-4:
                lf = logits.float()
                V = int(lf.shape[-1])
                top2_v, top2_i = torch.topk(lf, 2, dim=-1, largest=True, sorted=True)
                is_zero_t = temps <= 0
                safe_t = temps.clamp_min(1e-30)
                inv_t = 1.0 / safe_t
                gap_scaled = (top2_v[:, 0] - top2_v[:, 1]) * inv_t
                tp = top_p.float()
                tk = top_k.int()
                keep_only_top1 = (~is_zero_t) & ((tp <= 1.0 - 1e-6) | (tk == 1))
                keep_all = (~is_zero_t) & (tp >= 1.0) & ((tk < 0) | (tk >= V))
                # When top2 gap/T > 25, exp(-25) < 1.4e-11: top-1 captures >99.999999998% probability mass.
                unambiguous = (
                    is_zero_t | ((gap_scaled > 25.0) & (keep_only_top1 | keep_all))
                ) & torch.isfinite(top2_v[:, 0])
                all_ok, any_keep_all, any_keep_only_top1, any_zero = (
                    torch.stack([unambiguous.all(), keep_all.any(), keep_only_top1.any(), is_zero_t.any()])
                    .to(torch.int32)
                    .cpu()
                    .tolist()
                )
                if all_ok == 1:
                    lse_workspace[:, 0].zero_()
                    lse_workspace[:, 1].copy_(torch.where(is_zero_t, torch.zeros_like(temps), -(top2_v[:, 0] * inv_t)))
                    if any_keep_all == 1:
                        inv_col = inv_t.unsqueeze(1)
                        logprobs.copy_(lf * inv_col - (top2_v[:, :1] * inv_col))
                        if any_keep_only_top1 == 1:
                            logprobs.masked_fill_(keep_only_top1.unsqueeze(1), float("-inf"))
                        if any_zero == 1:
                            logprobs.masked_fill_(is_zero_t.unsqueeze(1), 0.0)
                    else:
                        logprobs.fill_(float("-inf"))
                        if any_zero == 1:
                            logprobs.masked_fill_(is_zero_t.unsqueeze(1), 0.0)
                    logprobs.scatter_(1, top2_i[:, :1], 0.0)
                    if do_sample:
                        candidate_token_ids.copy_(top2_i[:, 0].to(torch.int32))
                    return
        temps = temperatures.float()
        greedy = temps <= 0
        scaled = logits.float() * torch.where(greedy, torch.ones_like(temps), 1.0 / temps).unsqueeze(1)
        max_v = torch.where(greedy, torch.zeros_like(temps), scaled.max(-1).values)
        sum_v = torch.where(greedy, torch.ones_like(max_v), torch.exp(scaled - max_v.unsqueeze(1)).sum(-1))
        bad = torch.isnan(sum_v) | (sum_v <= 0) | torch.isinf(max_v)
        lse0, lse1 = -torch.log(torch.where(bad, torch.ones_like(sum_v), sum_v)), -max_v
        lse_workspace[:, 0].copy_(lse0)
        lse_workspace[:, 1].copy_(lse1)
        keep = _filter(scaled, top_p.float(), top_k.int()) & ~greedy.unsqueeze(1)
        lp = _logprobs(scaled, keep, greedy, logprobs.device)
        logprobs.copy_(lp)
        if not do_sample:
            return
        if bool(greedy.any()):
            argmax_np = np.where(greedy.cpu().numpy(), scaled.cpu().float().numpy().argmax(-1), 0).astype(np.int32)
            argmax = torch.from_numpy(argmax_np).to(logprobs.device)
        else:
            argmax = torch.zeros_like(top_k, dtype=torch.int32)
        probs = torch.where(keep, lp.exp(), torch.zeros_like(lp))
        seeds = seq_seeds.to(torch.int64) + seed_offset
        pos = sample_positions.int()
        token = torch.where(greedy, argmax, _sample_host(probs, probs, seeds, pos, 0, logprobs.device))
        global _DEBUG_CALLS
        if os.environ.get("DEEPINFER_MUSA_DEBUG_SAMPLE") == "1" and _DEBUG_CALLS < 5:
            _DEBUG_CALLS += 1
            lf = logits.detach().float().cpu()
            nan_cnt = int(torch.isnan(lf).sum().item())
            inf_cnt = int(torch.isinf(lf).sum().item())
            amax = lf.argmax(-1).tolist()
            print(
                f"[MUSA_DEBUG_SAMPLE #{_DEBUG_CALLS}] shape={tuple(lf.shape)} min={lf.min().item():.4g} "
                f"max={lf.max().item():.4g} nan={nan_cnt} inf={inf_cnt} greedy={greedy.cpu().tolist()} "
                f"logits_argmax={amax} cand={token[:4].cpu().tolist()}",
                file=sys.stderr,
                flush=True,
            )
        if not do_reject_sampling:
            candidate_token_ids.copy_(token)
            return
        verify = is_verify.bool()
        read_idx = (
            mtp_info_read_rows.to(torch.int64)
            if mtp_info_read_rows is not None
            else torch.arange(logits.shape[0], dtype=torch.int64, device=logits.device)
        )
        draft_ids = last_next_n_token_ids.index_select(0, read_idx).long()
        draft_row_lps = last_nextn_token_logprobs.index_select(0, read_idx).float()
        safe = draft_ids.clamp(min=0).unsqueeze(1)
        draft_lp = draft_row_lps.gather(1, safe).squeeze(1)
        draft_selected_logprobs.copy_(draft_lp.masked_fill(draft_ids < 0, float("-inf")))
        residual = (probs - torch.exp(draft_row_lps - DRAFT_PROB_PENALTY)).clamp_min(0)
        accept_p = (1.0 - residual.sum(-1)).clamp_min(0.0)
        words = [_curand_words(int(a) & (2**64 - 1), int(b) * 3 + 2, 1)[0] for a, b in zip(seeds.cpu().tolist(), pos.cpu().tolist())]
        u = torch.from_numpy((np.array(words, dtype=np.float64) + 1.0) * 2.0**-32).to(logprobs.device)
        accept = (torch.exp(torch.clamp(lp.gather(1, safe).squeeze(1) - draft_lp, max=0)) > u) & (draft_ids >= 0)
        resample = _sample_host(probs, residual.masked_fill(~verify.unsqueeze(1), 0), seeds, pos, 1, logprobs.device)
        candidate_token_ids.copy_(torch.where(verify, torch.where(accept, draft_ids.int(), resample), token))
        accept_result_verify.copy_((accept | ~verify).bool())
        accept_probs.copy_(torch.where(verify, accept_p, torch.ones_like(accept_p)))

    return _fused_sample
