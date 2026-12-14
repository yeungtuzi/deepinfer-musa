"""T13X: MUSA ``prepare/finalize_verification_tl`` vs the repo's ``_ref`` implementations."""

import pytest
import torch

import deepinfer.model_executor.layers.tilelang_ops.ops as _ops  # noqa: F401  (installs the MUSA import shims)
from deepinfer.model_executor.layers.tilelang_ops import ops
from deepinfer.model_executor.layers.tilelang_ops.sampler import (
    compute_confidence_error_ref,
    finalize_verification_ref,
    prepare_verification_metadata_ref,
)

DEV = "musa" if torch.musa.is_available() else "cpu"
G = torch.Generator(device=DEV)


def _req(seed, req_cnt, lo, hi):
    """``seqlen_q`` lengths in ``[lo, hi)`` with ``ftp`` as their prefix sums."""
    G.manual_seed(seed)
    seqlen_q = torch.randint(lo, hi, (req_cnt,), generator=G, dtype=torch.int32, device=DEV)
    ftp = torch.zeros(req_cnt, dtype=torch.int32, device=DEV)
    ftp[1:] = seqlen_q.cumsum(0, dtype=torch.int32)[:-1]
    return ftp, seqlen_q


@torch.compiler.disable
def _prep_ref(ftp, seqlen_q):
    return prepare_verification_metadata_ref(ftp, seqlen_q, int(seqlen_q.sum()))


def _prep(ftp, seqlen_q, num_steps):
    """Run the kernel in place on sentinel buffers; returns (row_to_req, local_step, is_verify)."""
    n = int(seqlen_q.sum())
    out = [torch.full((n,), -3, dtype=torch.int32, device=DEV), torch.full((n,), -3, dtype=torch.int32, device=DEV),
           torch.full((n,), True, dtype=torch.bool, device=DEV)]
    ops.prepare_verification_metadata_tl(num_steps)(ftp, seqlen_q, *out)
    return tuple(out)


# (request-length range, num_steps): all-fresh, mixed and always-non-empty-draft inputs.
PREP_CASES = [((1, 2), 1), ((1, 7), 5), ((3, 6), 5)]


@pytest.mark.parametrize("lengths,num_steps", PREP_CASES)
@pytest.mark.parametrize("seed", [20261213, 77003])
def test_prepare_verification_metadata(lengths, num_steps, seed):
    ftp, seqlen_q = _req(seed, 256, *lengths)
    got, ref = _prep(ftp, seqlen_q, num_steps), _prep_ref(ftp, seqlen_q)
    for name, g, r in zip(("row_to_req", "local_step", "is_verify"), got, ref):
        assert g.dtype == r.dtype and torch.equal(g, r), name
    # A different input must change the output. With every request one row long, ``row_to_req``, ``local_step``
    # and ``is_verify`` are request-order/zero/False patterns and cannot move, so that case is exempt.
    if lengths[0] > 1:
        other = _prep(*_req(seed + 1, 256, *lengths), num_steps)
        assert not torch.equal(got[0], other[0]) and not torch.equal(got[1], other[1])


def _masks(ftp, seqlen_q, mode):
    """``(effective_accept, is_verify, is_final)`` with exactly one ``is_final`` row per request (``sampler.py:246-247``)."""
    total_q, req = int(seqlen_q.sum()), int(ftp.numel())
    row_to_req, local_step, is_verify = _prep_ref(ftp, seqlen_q)
    accept = torch.zeros(total_q, dtype=torch.bool, device=DEV)
    final = torch.zeros(total_q, dtype=torch.bool, device=DEV)
    final[ftp.long() + seqlen_q.long() - 1] = True  # fresh row: final for every request
    n = seqlen_q[row_to_req.long()]
    if mode == "accept":  # every draft accepted: the fresh row is the only final row
        accept = ~final
    elif mode == "reject":
        # ``is_final = alive & blocked`` (``sampler.py:247``); a rejection on offset 1 stops ``alive`` there,
        # so the final row sits on offset 1 for requests with drafts and on the fresh row otherwise.
        has_draft = n > 1
        final = torch.where(has_draft, local_step == 1, local_step == n - 1)
        accept = (local_step == 0) & has_draft  # only the candidate row of a draft request survives
    else:
        accept = ((local_step + is_verify.long()) % 2 == 0) & ~final
    assert int(final.sum()) == req
    return accept & ~final, is_verify & ~final, final


class _Payload:
    """Inputs/outputs for one ``finalize_verification_tl`` call plus the ref result it must reproduce."""

    def __init__(self, seed, mode, has_ssp, has_conf, topk_n):
        ftp, seqlen_q = _req(seed, 64, 1, 6)
        self.num_steps, self.num_stop, self.flags = 5, 2, (has_ssp, has_conf, topk_n)
        total_q, req = int(seqlen_q.sum()), int(ftp.numel())
        row_to_req, _, _ = _prep_ref(ftp, seqlen_q)
        accept, is_verify, is_final = _masks(ftp, seqlen_q, mode)
        G.manual_seed(seed + 1)
        f32 = lambda n: torch.rand(n, generator=G, device=DEV) - 0.5  # noqa: E731
        i32 = lambda n: torch.randint(0, 1000, (n,), generator=G, device=DEV, dtype=torch.int32)  # noqa: E731
        self.req, self.total_q = req, total_q
        # Absent payloads are live stand-ins, exactly as ``sampler.py:502-513`` builds them.
        self.inputs = {
            "effective_accept": accept, "is_final": is_final, "effective_token_ids": i32(total_q),
            "token_logprobs": f32(total_q), "ftp": ftp, "seqlen_q": seqlen_q, "row_to_req": row_to_req,
            "is_verify": is_verify, "sum_smaller_probs": f32(total_q),
            "top_logprobs": f32(total_q * topk_n).view(total_q, topk_n), "top_token_ids": i32(total_q * topk_n).view(total_q, topk_n),
            "accept_probs": f32(total_q), "confidence_pool": f32(1024 if has_conf else 1),
            "mtp_info_read_rows": torch.randint(0, 1024, (total_q,), generator=G, device=DEV, dtype=torch.int32),
            "stop_token_ids": i32(req * self.num_stop).view(req, self.num_stop) % 40,
        }
        if not has_ssp:  # ``ssp_in = dummy_q`` when the payload is absent (:504)
            self.inputs["sum_smaller_probs"] = self.inputs["token_logprobs"]
        self.outputs = {
            "last_valid_offset": torch.full((req,), -7, dtype=torch.int32, device=DEV),
            "num_generated_tokens": torch.full((self.num_steps,), -7, dtype=torch.int32, device=DEV),
            "num_verified_tokens": torch.full((self.num_steps,), -7, dtype=torch.int32, device=DEV),
            "batch_confidence_error": torch.full((1,), -7.0, dtype=torch.float32, device=DEV),
            "emitted_stop_token": torch.zeros((req,), dtype=torch.bool, device=DEV),
            "sampled_token_ids": torch.full((req,), -7, dtype=torch.int32, device=DEV),
            "sampled_token_logprobs": torch.full((req,), -7.0, dtype=torch.float32, device=DEV),
            "sampled_sum_smaller_probs": torch.full((req,), -7.0, dtype=torch.float32, device=DEV),
            "sampled_top_logprobs": torch.full((req, topk_n), -7.0, dtype=torch.float32, device=DEV),
            "sampled_top_token_ids": torch.full((req, topk_n), -7, dtype=torch.int32, device=DEV),
            "verified_token_ids": torch.full((total_q,), -7, dtype=torch.int32, device=DEV),
            "verified_token_logprobs": torch.full((total_q,), -7.0, dtype=torch.float32, device=DEV),
            "verified_sum_smaller_probs": torch.full((total_q,), -7.0, dtype=torch.float32, device=DEV),
            "verified_top_logprobs": torch.full((total_q, topk_n), -7.0, dtype=torch.float32, device=DEV),
            "verified_top_token_ids": torch.full((total_q, topk_n), -7, dtype=torch.int32, device=DEV),
        }

    def run(self):
        k = ops.finalize_verification_tl(self.flags[0], self.flags[1], self.num_steps, self.num_stop)
        k(*[self.inputs[n] for n in k.input_names], *[self.outputs[n] for n in k.output_names])

    @torch.compiler.disable
    def ref(self):
        i, (ssp, conf, topk) = self.inputs, self.flags
        o = finalize_verification_ref(
            i["effective_accept"], i["is_final"], i["effective_token_ids"], i["token_logprobs"],
            i["sum_smaller_probs"] if ssp else None, i["top_logprobs"] if topk else None, i["top_token_ids"] if topk else None,
            i["ftp"], i["seqlen_q"], i["row_to_req"], i["is_verify"], self.num_steps,
            i["accept_probs"] if conf else None, i["confidence_pool"] if conf else None,
            i["mtp_info_read_rows"] if conf else None, i["stop_token_ids"] if conf else None,
        )
        exp = {
            "last_valid_offset": o.last_valid_offset, "num_generated_tokens": o.num_generated_tokens,
            "num_verified_tokens": o.num_verified_tokens, "batch_confidence_error": o.batch_confidence_error.view(1),
            "sampled_token_ids": o.sampled_token_ids, "sampled_token_logprobs": o.sampled_token_logprobs,
            "verified_token_ids": o.verified_token_ids, "verified_token_logprobs": o.verified_token_logprobs,
        }
        if conf:
            # ``sampler.py:360-380``: emitted row = accepted or final; the standalone ref only sees the accepted
            # prefix, so re-derive with the kernel's rule before comparing.
            stops = i["stop_token_ids"][i["row_to_req"].long()]
            hits = (i["effective_token_ids"].unsqueeze(1) == stops).any(dim=1)
            rows = ((i["effective_accept"] | i["is_final"]) & hits).to(torch.int32)
            exp["emitted_stop_token"] = torch.zeros(self.req, dtype=torch.int32, device=DEV).scatter_add_(
                0, i["row_to_req"].long(), rows) > 0
        for n in ("sampled_sum_smaller_probs", "verified_sum_smaller_probs"):
            exp[n] = getattr(o, n) if ssp else self.outputs[n]  # untouched when the payload is absent
        for n in ("sampled_top_logprobs", "sampled_top_token_ids", "verified_top_logprobs", "verified_top_token_ids"):
            exp[n] = getattr(o, n) if topk else self.outputs[n]
        return exp


@pytest.mark.parametrize("mode", ["accept", "reject", "alternate"])
@pytest.mark.parametrize("flags", [(0, 0, 0), (1, 1, 4)])
@pytest.mark.parametrize("seed", [20261213, 77003])
def test_finalize_verification(mode, flags, seed):
    p = _Payload(seed, mode, *flags)
    expected = p.ref()
    p.run()
    for name, exp in expected.items():
        if exp.dtype.is_floating_point:
            assert torch.allclose(p.outputs[name], exp, rtol=0, atol=1e-6), name
        else:
            assert p.outputs[name].dtype == exp.dtype and torch.equal(p.outputs[name], exp), name


def test_confidence_error_matches_ref():
    p = _Payload(20261213, "alternate", 1, 1, 0)
    p.run()
    rates = p.inputs["confidence_pool"][p.inputs["mtp_info_read_rows"].long()]
    expect = compute_confidence_error_ref(p.inputs["accept_probs"], rates, p.inputs["is_verify"])
    assert torch.allclose(p.outputs["batch_confidence_error"][0], expect, rtol=0, atol=1e-5)


def _expand_payload(seed, req_cnt):
    ftp, seqlen_q = _req(seed, req_cnt, 1, 6)
    row_to_req, local_step, _ = _prep_ref(ftp, seqlen_q)
    G.manual_seed(seed + 2)
    total_q = int(seqlen_q.sum())
    f32 = lambda: torch.rand((req_cnt,), generator=G, device=DEV) + 0.5  # noqa: E731
    kernels = [f32(), f32(), torch.randint(-1, 64, (req_cnt,), generator=G, device=DEV, dtype=torch.int32),
               torch.randint(0, 1 << 20, (req_cnt,), generator=G, device=DEV, dtype=torch.int32),
               torch.randint(0, 2**62, (req_cnt,), generator=G, device=DEV, dtype=torch.int64).view(torch.uint64)]
    outs = [torch.full((total_q,), -7.0, dtype=torch.float32, device=DEV), torch.full((total_q,), -7.0, dtype=torch.float32, device=DEV),
            torch.full((total_q,), -7, dtype=torch.int32, device=DEV), torch.full((total_q,), -7, dtype=torch.int32, device=DEV),
            torch.full((total_q,), 0, dtype=torch.uint64, device=DEV)]
    return kernels, (row_to_req, local_step), outs


@pytest.mark.parametrize("req_cnt", [64, 256])
@pytest.mark.parametrize("seed", [20261213, 77003])
def test_expand_sampling_params(req_cnt, seed):
    """``cuda/sampler.py:59-81``: one gather per field; ``sample_positions`` folds in ``local_step * DRAFT_POS_HASH_MUL``."""
    (temps, top_ps, top_ks, positions, seeds), (row_to_req, local_step), outs = _expand_payload(seed, req_cnt)
    from deepinfer.model_executor.layers.tilelang_ops.common import DRAFT_POS_HASH_MUL

    ref = [temps[row_to_req.long()], top_ps[row_to_req.long()], top_ks[row_to_req.long()],
           positions[row_to_req.long()] + local_step * DRAFT_POS_HASH_MUL,
           seeds.view(torch.int64)[row_to_req.long()].view(torch.uint64)]  # no uint64 gather on this build
    ops.expand_sampling_params_tl()(temps, top_ps, top_ks, positions, seeds, row_to_req, local_step, *outs)
    for name, g, r in zip(("temps", "top_ps", "top_ks", "positions", "seeds"), outs, ref):
        assert g.dtype == r.dtype, name
        if r.dtype.is_floating_point:
            assert torch.equal(g, r), name
        elif r.numel() % 2 == 0:  # no uint64 equal kernel on this build ("Run EqualTensor"); int32 views would need
            assert torch.equal(g.reshape(-1).view(torch.int64), r.reshape(-1).view(torch.int64)), name  # an even width
