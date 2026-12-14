"""T13Y: MUSA speculative/sampling kernels of ``musa/spec_ops.py`` vs the repo's ``_ref`` implementations.

Device quirks (``spec_ops`` header): bool ``&``/``all`` are unreliable, ``argmax`` on masks is wrong and
muDNN rejects fp64, so fp64 refs and boolean verdicts run on the host.
"""

import pytest
import torch

import deepinfer.model_executor.layers.tilelang_ops.ops as _ops  # noqa: F401  (installs the MUSA import shims)
from deepinfer.model_executor.layers.tilelang_ops import ops
from deepinfer.model_executor.layers.tilelang_ops.random_sampling import random_sampling_ref
from deepinfer.model_executor.layers.tilelang_ops.compute_seqlens_k_zos import compute_seqlens_k_zos_ref
from deepinfer.model_executor.layers.tilelang_ops.dflash import confidence_head_fused_ref
from deepinfer.model_executor.layers.tilelang_ops.gather_input_ids_zos import gather_input_ids_zos

from deepinfer.model_executor.layers.tilelang_ops.schedule_mtp_varlen import compute_seqlens_q_by_confidence_rates_ref
from deepinfer.model_executor.layers.tilelang_ops.state_cache import load_state_to_cache_ref, select_state_slice_ref
from deepinfer.model_executor.layers.tilelang_ops.store_mtp_info import store_mtp_info_ref
from deepinfer.model_executor.layers.tilelang_ops.structure_output import apply_token_bitmask_by_step_inplace_ref
from deepinfer.model_executor.layers.tilelang_ops.sum_smaller_probs import sum_smaller_probs_ref
from deepinfer.model_executor.layers.tilelang_ops.musa.gather_patch import _accept_entry as _accept_body

pytest.importorskip("torch_musa")
torch.musa.set_device(0)
torch.musa.synchronize()  # flag: host-computed masks/values read queued device writes only under launch blocking

DEV = "musa" if torch.musa.is_available() else "cpu"
G = torch.Generator(device=DEV)


def _i32(shape, lo, hi, seed):
    G.manual_seed(seed)
    return torch.randint(lo, hi, shape, generator=G, device=DEV, dtype=torch.int32)


def _f32(shape, seed):
    G.manual_seed(seed)
    return torch.rand(shape, generator=G, device=DEV)


def _req(seed, req_cnt, lo, hi):
    seqlen_q = _i32((req_cnt,), lo, hi, seed)
    ftp = torch.zeros(req_cnt, dtype=torch.int32, device=DEV)
    ftp[1:] = seqlen_q.cumsum(0, dtype=torch.int32)[:-1]  # ftp = exclusive prefix sums of seqlen_q
    return ftp


def _remap(seed, q, k, vocab, pool, absent):
    """Inputs + ref result; a third of the rows hit unless ``absent`` (then every id is -1)."""
    read_rows = _i32((q,), 0, pool, seed)
    target, draft_idx = _i32((q, k), 0, vocab, seed + 1), _i32((pool, k), 0, vocab, seed + 2)
    draft_lp, draft_ids = _f32((pool, k), seed + 3) - 3.0, _i32((pool,), 0, vocab, seed + 7)
    source, hit_rows = read_rows.long()[::3], torch.arange(q, device=DEV, dtype=torch.int64)[::3]
    if absent:  # nothing matches: every aligned logprob must be -inf, every local id -1
        draft_ids = torch.full((pool,), -1, dtype=torch.int32, device=DEV)
    else:  # a hit needs the id among the pool row's draft ids and carrying a finite logprob
        draft_ids[source], draft_idx[source, 0] = target[hit_rows, 0], target[hit_rows, 0]
        draft_lp[source, 0] = draft_lp[source, 0].abs() + 0.5
    torch.musa.synchronize()
    # Explicit reference: scatter each draft logprob on its token id, then look the target ids up.
    rows = read_rows.long()
    dense = torch.full((q, vocab), float("-inf"), dtype=torch.float32, device=DEV)
    dense.scatter_(1, draft_idx.index_select(0, rows).long(), draft_lp.index_select(0, rows))
    aligned = dense.gather(1, target.long())
    eq = (target == draft_ids.index_select(0, rows).unsqueeze(1)).long().cpu()
    hit = [int(eq[r].argmax()) if int(eq[r].sum()) else -1 for r in range(q)]
    out = (aligned, torch.tensor(hit, dtype=torch.int32, device=DEV), torch.arange(q, dtype=torch.int32, device=DEV))
    return (draft_idx, draft_lp, draft_ids, target, read_rows), out


@pytest.mark.parametrize("q,k,vocab,pool,absent", [(1, 8, 4096, 64, False), (128, 8, 4096, 256, False),
                                                   (64, 4, 1024, 128, True), (33, 16, 8192, 64, False)])

@pytest.mark.parametrize("seed", [20261214, 5150])
def test_remap_draft_topk(q, k, vocab, pool, absent, seed):
    args, exp = _remap(seed, q, k, vocab, pool, absent)
    outs = [torch.full((q, k), 7.0, dtype=torch.float32, device=DEV)]
    outs += [torch.full((q,), 7, dtype=torch.int32, device=DEV) for _ in range(2)]  # two *distinct* buffers
    ops.remap_draft_topk_tl(k, vocab)(*args, *outs)
    assert torch.equal(outs[0], exp[0]) and torch.equal(outs[1], exp[1]) and torch.equal(outs[2], exp[2])
    if not absent:  # a hit row aligns a finite logprob (``absent``: all -inf)
        assert int((exp[0].max(-1).values > -1e30).long().sum()) > 0


def _sampler_iface():
    """The sampler interface after the backend patches ran (imported lazily: importing it at collection time
    re-enters ``ops``' backend scan during ``apply_patches`` and would use a pre-patch body)."""
    from deepinfer.model_executor.layers.tilelang_ops import sampler

    return sampler


def _interface_body(raw, golden, pool, read_rows, candidate, is_verify, ftp, row_to_req):
    """``sampler.get_accept_result``'s own body: returns the entry's triple (``tilelang_ops/sampler.py:251``).

    The routed entry takes the eight verification arguments and allocates the three outputs itself; the
    kernel-factory indirection lives *inside* the interface body, not in the sampler's call.
    """
    return _sampler_iface().get_accept_result(raw, golden if golden is not None else candidate, pool, read_rows,
                                              candidate, is_verify, ftp, row_to_req)


def _accept_ref(raw_accept, golden, draft_ids, candidate, is_verify, ftp, row_to_req):
    """``cuda/sampler.py:248-276`` in plain Python: the scan is ``prev < row`` within one request.

    Deliberately not ``get_accept_result_ref`` (``sampler.py:227-248``): that prefixes the whole packed batch
    inclusively, so a fresh row blocks every later row of the batch.  The kernel restarts at ``ftp[req]`` and
    stops before the current row, so only the request's earlier *verify* rows can block it.  Every operand is
    a Python list here, so the reference cannot inherit a device quirk (T14C §1).
    """
    n = len(raw_accept)
    tok, acc, fin = [], [], []
    for row in range(n):
        accept, token = bool(raw_accept[row]), int(candidate[row])
        if golden is not None and golden[row] != -1:
            accept, token = golden[row] == int(draft_ids[row]), int(golden[row])
        alive, prev = True, int(ftp[int(row_to_req[row])])
        while alive and prev < row:
            p_accept = bool(raw_accept[prev])
            if golden is not None and golden[prev] != -1:
                p_accept = golden[prev] == int(draft_ids[prev])
            alive = bool(is_verify[prev]) and p_accept
            prev += 1
        tok.append(token)
        acc.append(alive and bool(is_verify[row]) and accept)
        fin.append(alive and (not bool(is_verify[row]) or not accept))
    return tok, acc, fin


def _accept_case(mode, golden_on, seed, rows_per_req):
    """Layout ``req`` requests x ``rows_per_req`` packed rows; golden covers forced-accept, forced-reject, -1."""
    req = 12
    total_q = req * rows_per_req
    ftp = torch.tensor([r * rows_per_req for r in range(req)], dtype=torch.int32, device=DEV)
    row_to_req = torch.tensor([i // rows_per_req for i in range(total_q)], dtype=torch.int32, device=DEV)
    is_verify = torch.tensor([(i % rows_per_req) != rows_per_req - 1 for i in range(total_q)], device=DEV)
    if mode == "accept":  # every draft row is accepted: only the fresh row can be final
        raw = torch.ones(total_q, dtype=torch.bool, device=DEV)
        raw[1::2] = False
    elif mode == "reject":  # every draft row is rejected: each request's first draft row is final
        raw = torch.zeros(total_q, dtype=torch.bool, device=DEV)
        raw[1::2] = True
    else:  # alternate per row, so the scan must stop at a different row in each request
        raw = torch.tensor([(i + rows_per_req) % 3 != 0 for i in range(total_q)], device=DEV)
    pool = _i32((2 * total_q,), 0, 500, seed + 2)
    read_rows = torch.arange(total_q, dtype=torch.int32, device=DEV)  # pool row per packed row
    candidate = _i32((total_q,), 0, 500, seed + 3)
    draft_ids = pool.index_select(0, read_rows.long())
    golden = torch.full((total_q,), -1, dtype=torch.int32, device=DEV)  # -1 padding is the common case
    if golden_on:
        golden[0] = draft_ids[0]  # forced accept (equal to this row's draft id)
        golden[rows_per_req] = candidate[rows_per_req] + 500  # forced reject (cannot match a draft id)
        golden[-1] = draft_ids[-1]  # forced accept on the last (fresh) row
    # module-attribute call, like the decode path: a ``from ... import`` would keep a pre-patch body
    iface = _sampler_iface()
    assert iface.get_accept_result.__module__.endswith("musa.gather_patch"), "backend patch did not route the entry"
    outs = [torch.full((total_q,), 7, dtype=torch.int32, device=DEV)]
    outs += [torch.full((total_q,), True, device=DEV) for _ in range(2)]  # two *distinct* bool buffers
    _accept_body(raw, golden if golden_on else candidate, pool, read_rows, candidate, is_verify, ftp, row_to_req,
                  *outs)
    torch.musa.synchronize()
    outs = [o.cpu() for o in outs]
    exp = _accept_ref(raw.tolist(), golden.tolist() if golden_on else None, draft_ids.tolist(), candidate.tolist(),
                      is_verify.tolist(), ftp.tolist(), row_to_req.tolist())
    return [o.tolist() for o in outs], exp, (raw, golden if golden_on else candidate, pool, read_rows, candidate,
                                             is_verify, ftp, row_to_req)


@pytest.mark.parametrize("mode", ["accept", "reject", "alternate"])

@pytest.mark.parametrize("golden_on", [False, True])

@pytest.mark.parametrize("rows_per_req", [1, 2, 5])

@pytest.mark.parametrize("seed", [20261214, 77003])
def test_get_accept_result(mode, golden_on, rows_per_req, seed):
    """Element-by-element against ``_accept_ref``; every former shape-only case is now a value case (T14C)."""
    (tok, acc, fin), (exp_tok, exp_acc, exp_fin), (_, _, _, _, _, is_verify, _, _) = _accept_case(
        mode, golden_on, seed, rows_per_req)
    assert tok == exp_tok, f"token_ids row {next(i for i in range(len(tok)) if tok[i] != exp_tok[i])}"
    assert acc == exp_acc, f"accept row {next(i for i in range(len(acc)) if acc[i] != exp_acc[i])}"
    assert fin == exp_fin, f"is_final row {next(i for i in range(len(fin)) if fin[i] != exp_fin[i])}"
    # The layout must discriminate: a one-row-per-request layout has a single verdict by construction, so the
    # scan itself is only exercised from two rows per request on.
    if rows_per_req > 1:
        assert len(set(zip(acc, fin))) >= 2, "layout does not exercise the scan"
    assert all(not (a and not v) for a, v in zip(acc, is_verify.tolist())), "fresh row reported an accept"


def test_get_accept_result_with_absent_golden_tensor():
    """T14D: ``golden_output`` is a ``std::optional`` and is None on plain decode steps (gate crash).

    ``sampler.py:474`` forwards it verbatim; the host body must read a missing tensor as "no golden rows"
    instead of calling ``reshape`` on ``None``, and the golden-free result must match ``_accept_ref``.
    """
    (tok, acc, fin), (exp_tok, exp_acc, exp_fin), case = _accept_case("alternate", False, 99993, 2)
    raw, candidate, is_verify, ftp, row_to_req = case[0], case[4], case[5], case[6], case[7]
    got = _sampler_iface().get_accept_result(raw, None, case[2], case[3], candidate, is_verify, ftp, row_to_req)
    assert tuple(got[0].shape) == (raw.numel(),)
    assert (got[0].tolist(), got[1].tolist(), got[2].tolist()) == (exp_tok, exp_acc, exp_fin)


def test_get_accept_result_routes_to_host():
    """The interface entry must be the host body: the device body collapses past one row per request (T14C §1)."""
    entry = _sampler_iface().get_accept_result
    assert type(entry).__module__.endswith("musa.gather_patch") and type(entry).__name__ == "_AcceptKernel"
    # ``ops``' factory symbol is *not* rebound to the host body: the routing lives on the interface entry
    assert not ops.get_accept_result_tl.__module__.endswith("musa.gather_patch")


def test_get_accept_result_matches_sampler_call_shape():
    """T14D: ``sampler.py:474`` passes the eight verification arguments and unpacks three tensors.

    The routed entry is called *directly*, not through the kernel-factory protocol (``kernel(has_golden)``).
    A factory-shaped stand-in raised ``TypeError: takes 2 positional arguments but 9 were given`` on the first
    decode step of the P4 gate; this pins the interface contract without going through the factory.
    """
    _, (exp_tok, exp_acc, exp_fin), case = _accept_case("alternate", True, 99992, 2)
    entry = _sampler_iface().get_accept_result
    token_ids, accept, is_final = entry(*case)
    assert (token_ids.tolist(), accept.tolist(), is_final.tolist()) == (exp_tok, exp_acc, exp_fin)


@pytest.mark.parametrize("golden_on", [False, True])

@pytest.mark.parametrize("rows_per_req", [2, 4])
def test_get_accept_result_interface(golden_on, rows_per_req):
    """The entry the sampler calls (``sampler.py:251-299``): same values, and ``golden=None`` is honoured.

    With no golden tokens the interface passes ``candidate_token_ids`` in the ``golden`` slot; the host body
    must ignore it there, which the "forced token" assertion below would catch (a candidate value that is not
    a draft id would otherwise override both the acceptance and the output token).
    """
    (tok, acc, fin), (exp_tok, exp_acc, exp_fin), (raw, golden, _, _, candidate, is_verify, _, _) = _accept_case(
        "alternate", golden_on, 99991, rows_per_req)
    n = raw.numel()
    ftp = torch.tensor([r * rows_per_req for r in range(n // rows_per_req)], dtype=torch.int32, device=DEV)
    row_to_req = torch.tensor([i // rows_per_req for i in range(n)], dtype=torch.int32, device=DEV)
    pool = _i32((2 * n,), 0, 500, 4242)
    read_rows = torch.arange(n, dtype=torch.int32, device=DEV)
    got_tok, got_acc, got_fin = _interface_body(raw, golden if golden_on else None, pool, read_rows, candidate,
                                                is_verify, ftp, row_to_req)
    torch.musa.synchronize()
    draft_ids = pool.index_select(0, read_rows.long()).tolist()
    exp = _accept_ref(raw.tolist(), golden.tolist() if golden_on else None, draft_ids, candidate.tolist(),
                      is_verify.tolist(), ftp.tolist(), row_to_req.tolist())
    assert got_tok.cpu().tolist() == exp[0]
    assert got_acc.cpu().tolist() == [bool(v) for v in exp[1]]
    assert got_fin.cpu().tolist() == [bool(v) for v in exp[2]]
    if not golden_on:  # no forced token may leak into the output: every token is its own candidate
        assert got_tok.cpu().tolist() == candidate.cpu().tolist()


@pytest.mark.parametrize("mode,rows,width", [("by_key", 256, 8), ("by_key", 4, 4096), ("by_index", 256, 8), ("by_index", 5, 64)])
@pytest.mark.parametrize("seed", [20261214, 4242])
def test_map_lookup(mode, rows, width, seed):
    key = _i32((rows, width), 0, 1000, seed) if mode == "by_key" else None
    value = _f32((rows, width), seed + 1) - 1.5
    query = (key[:, :1] if key is not None else _i32((rows, 1), 0, width, seed + 2)).clone()
    if mode == "by_key":
        query[::7] = 100_000  # a key the row does not carry -> -inf
    else:
        query[::5] = -3  # out of bounds -> -inf for float values
    torch.musa.synchronize()
    out = torch.full((rows, 1), 9.0, device=DEV)
    ops.map_lookup_tl(width, mode=mode, value_dtype=torch.float32)(key, value, query, out)  # [rows, 1]
    # Explicit reference on the host: by_key returns the value whose key matches (-inf when absent),
    # by_index the queried column (-inf when out of bounds).
    ref = []
    for r in range(rows):
        if mode == "by_index":
            c = int(query[r, 0].cpu())
            ref.append(float(value[r, c]) if 0 <= c < width else float("-inf"))
        else:
            matches = [j for j in range(width) if int(key[r, j].cpu()) == int(query[r, 0].cpu())]
            ref.append(float(value[r, matches[-1]]) if matches else float("-inf"))  # last match wins (kernel loop)
    mism = [r for r in range(rows) if float(out[r, 0].cpu()) != ref[r]]
    assert not mism, (mode, mism[:5], [ref[r] for r in mism[:5]], [float(out[r, 0].cpu()) for r in mism[:5]])


@pytest.mark.parametrize("rows,vocab,sparse", [(512, 1024, False), (256, 129280, False), (64, 1024, True)])
@pytest.mark.parametrize("nextn", [False, True])
def test_random_sampling(rows, vocab, sparse, nextn):
    probs = torch.softmax(4.0 * _f32((rows, vocab), 11), dim=-1)
    if sparse:  # 5% of the columns keep mass (+ floor so no row is empty): zeros must never be drawn
        floor = torch.zeros((rows, vocab), device=DEV)
        floor[:, :4] = 0.25
        probs = probs * (_f32((rows, vocab), 12) < 0.05) + floor
        probs /= probs.sum(-1, keepdim=True)
    seeds = (torch.arange(rows, device=DEV) + 4096).to(torch.uint64)
    pos = _i32((rows,), 0, 4096, 13)
    for seeds_x, pos_x in ((seeds, pos), ((seeds.to(torch.int64) << 33).to(torch.uint64), pos)):  # high 64-bit seeds
        out = torch.full((rows,), -5, dtype=torch.int32, device=DEV)
        ops.random_sampling_tl(vocab, nextn)(probs, seeds_x, pos_x, out)
        # Same hash and column up to fp32/fp64 CDF rounding; never a zero-probability column.
        diff = (out.cpu() != random_sampling_ref(probs.cpu(), seeds_x.cpu(), pos_x.cpu(), nextn)).sum().item()
        assert diff <= max(1, rows // 256), f"{diff}/{rows} rows differ from the fp64 ref"
        assert bool((probs.cpu().gather(1, out.cpu().long()[:, None]) > 0).all()), "zero-probability column drawn"


@pytest.mark.parametrize("rows,vocab", [(256, 4032), (64, 129280)])
@pytest.mark.parametrize("has_reject", [False, True])
def test_sum_smaller_probs(rows, vocab, has_reject):
    logprobs = torch.log_softmax(3.0 * _f32((rows, vocab), 21), dim=-1)
    sample = _i32((rows,), 0, vocab, 22)  # every seventh row is a rejected draft (-1)
    sample[::7] = -1 if has_reject else sample[::7]
    out = torch.full((rows,), 9.0, dtype=torch.float32, device=DEV)
    ops.sum_smaller_probs_tl(vocab)(logprobs, sample, out)  # -1 rows must return 0
    assert torch.allclose(out.cpu(), sum_smaller_probs_ref(logprobs.cpu(), sample.cpu()), rtol=0, atol=2e-5)


@pytest.mark.parametrize("feat,cache_blk,tensor_blk", [(576, 258, 130), (1024, 136, 8)])
@pytest.mark.parametrize("last_hit", [500, 132])
def test_state_cache_ring(feat, cache_blk, tensor_blk, last_hit):
    st, sc = (torch.randint(0, 8, (8, n, feat), device=DEV, dtype=torch.uint8) for n in (tensor_blk, cache_blk))
    for tag, run, ref in (("select", ops.select_state_slice_tl, select_state_slice_ref),
                          ("load", ops.load_state_to_cache_tl, load_state_to_cache_ref)):
        got, want = [st.clone(), sc.clone()], [st.clone(), sc.clone()]
        run(cache_blk, tensor_blk, 8, feat)(*got, last_hit)
        ref(*want, last_hit)
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1]), tag  # bytes + untouched source


@pytest.mark.parametrize("has_index,vocab", [(False, 1024), (True, 256)])
@pytest.mark.parametrize("has_conf", [False, True])
def test_store_mtp_info(has_index, vocab, has_conf):
    req, nextn, slots = 17, 5, 24
    write_slots = torch.remainder(torch.arange(req, device=DEV, dtype=torch.int32) + 1, slots)  # distinct
    write_slots[::6] = 0  # slot 0 is reserved: its padding must survive
    logprobs = _f32((req, nextn, vocab if has_index else 64), 33) - 2.0
    idx = _i32((req, nextn, vocab), 0, 1000, 34) if has_index else None
    conf = _f32((req, nextn), 35) if has_conf else None
    rows, w = (slots + 1) * nextn, (vocab if has_index else 64)  # 64: no 1 MiB rows in a test
    idx_pool = torch.zeros((rows, w), dtype=torch.int32, device=DEV) if has_index else None
    conf_pool = torch.zeros((rows,), device=DEV) if has_conf else None
    pools = [torch.zeros((rows,), dtype=torch.int32, device=DEV), torch.zeros((rows, w), device=DEV), idx_pool, conf_pool]
    want = [p.clone() if p is not None else None for p in pools]
    token_ids = _i32((req, nextn), 0, 1000, 32)  # slot 0 rows must stay zero in both tensors
    ops.store_mtp_info_tl(nextn, vocab, has_index, has_conf)(write_slots, token_ids, logprobs, idx, conf, *pools)
    store_mtp_info_ref(write_slots, token_ids, logprobs, idx, conf, *want)
    assert all(exp is None or torch.equal(got, exp) for got, exp in zip(pools, want))


@pytest.mark.parametrize("with_ftp,step", [(False, 0), (True, 0), (True, 2)])
@pytest.mark.parametrize("seed", [20261214, 9001])
def test_apply_token_bitmask_by_step(with_ftp, step, seed):
    req, rows, vocab = 9, 40, 8256
    masks = (vocab + 31) // 32
    logits, bitmask = _f32((rows, vocab), seed) - 0.5, _i32((req, masks), -(2**31), 2**31 - 1, seed + 1)
    idx = torch.tensor([0, 2, 5, 8], dtype=torch.int32, device=DEV)  # request 8 owns a single row
    ftp = torch.tensor([0, 4, 9, 13, 18, 22, 27, 31, 35, 40], dtype=torch.int32, device=DEV) if with_ftp else None
    got, want = logits.clone(), logits.clone()
    ops.apply_token_bitmask_by_step_inplace_tl(vocab, with_ftp)(got, bitmask, idx, ftp, step)  # skips req 8
    apply_token_bitmask_by_step_inplace_ref(want, bitmask, idx, ftp, step)
    assert torch.equal(got, want)


@pytest.mark.parametrize("num_seqs,nextn,total_q", [(32, 7, 32), (16, 7, 40), (1, 5, 4)])
@pytest.mark.parametrize("fresh", [False, True])
def test_compute_seqlens_q_by_confidence_rates(num_seqs, nextn, total_q, fresh):
    n_prev = num_seqs + 3
    remap = _i32((num_seqs,), 0, n_prev, 41)
    if fresh:
        remap[::3] = -1  # fresh sequence: cumulative rate 0
    prev = _f32((n_prev, nextn), 42) * 0.9 + 0.05
    got, want = (torch.full((num_seqs,), -1, dtype=torch.int32, device=DEV) for _ in range(2))
    cum = torch.empty((num_seqs, nextn), dtype=torch.float32, device=DEV)  # kernel's cum_rates scratch
    ops.compute_seqlens_q_by_confidence_rates_tl(nextn=nextn)(remap, prev, cum, got, total_q)
    compute_seqlens_q_by_confidence_rates_ref(total_q, remap, prev, want)
    assert torch.equal(got, want) and (num_seqs * (nextn + 1) < total_q or int(got.sum()) == total_q)


def test_detect_outlier_and_abort():
    ops.detect_outlier_and_abort_tl(torch.float32, 1e11)(torch.tensor([0.0, 1e10, -1e10, 3.5], device=DEV), 0)
    for bad in (torch.nan, 1e11, -2e11):  # NaN, at the bound, past it; fp32 and fp16 (inf) alike
        with pytest.raises(RuntimeError, match=r"outlier detected: id=7, value=.*offset=2"):
            ops.detect_outlier_and_abort_tl(torch.float32, 1e11)(torch.tensor([0.0, 1.0, bad], device=DEV), 7)
    half = torch.tensor([1.0, float("inf")], dtype=torch.float16, device=DEV)  # fp16 inf
    with pytest.raises(RuntimeError, match="offset=1"):
        ops.detect_outlier_and_abort_tl(torch.float16, 1e11)(half, 3)


@pytest.mark.parametrize("markov_rank", [None, 32])
@pytest.mark.parametrize("seed", [20261214, 5150])
def test_confidence_head_fused(markov_rank, seed):
    rows, n_embed = 255, 128
    hidden = (torch.rand((rows, n_embed + 8), device=DEV) - 0.5).bfloat16()[:, :n_embed]  # stride 0 % 8 == 0
    markov = (torch.rand((rows, markov_rank or 1), device=DEV) - 0.5).bfloat16() if markov_rank else None
    weight = (torch.rand((n_embed + (markov_rank or 0), 1), device=DEV) - 0.5).bfloat16()
    got = torch.full((rows,), -7.0, device=DEV)
    ops.confidence_head_fused_tl(n_embed, markov_rank or 1, markov is not None)(hidden, markov, weight, got, 0.7)
    want = confidence_head_fused_ref(hidden, weight, 0.7, markov)
    assert torch.allclose(got, want, rtol=0, atol=2e-3) and bool(((got > 0) & (got < 1)).all())


@pytest.mark.parametrize("nextn,n_seq", [(5, 32), (3, 1)])
@pytest.mark.parametrize("fresh", [False, True])
def test_compute_seqlens_k_zos(nextn, n_seq, fresh):
    remap = _i32((n_seq,), 0, n_seq + 2, 51)  # prev-batch index per sequence
    if fresh:
        remap[::2] = -1  # -1: no previous batch, only ``+seqlens_q``
    torch.musa.synchronize()
    sk, sq = _i32((n_seq,), 1, 64, 52), _i32((n_seq,), 1, 6, 53)
    acc = _i32((n_seq + 2,), 0, nextn + 1, 54)
    want = sk.clone()
    compute_seqlens_k_zos_ref(want, sq, remap, acc, nextn=nextn)
    ops.compute_seqlens_k_zos_tl(nextn)(sk, sq, remap, acc)
    assert torch.equal(sk, want)


def _gather_case(nextn, old_ratio):
    """(kernel result, host reference) for the routed gather; host data is captured before the call."""
    n_seq, max_q = 24, 1 + nextn
    prev_n = max(1, int(n_seq * old_ratio))
    lens = _i32((n_seq,), 1, max_q + 1, 71)
    cum = lens.cumsum(0, dtype=torch.int32)
    tok = _i32((n_seq, max_q), 0, 1000, 72).cpu()
    mp = _i32((n_seq,), 0, prev_n, 73).clone()
    mp[: n_seq - prev_n] = -1  # fresh sequences copy their prompt tokens
    samp = _i32((prev_n,), 0, 1000, 74).cpu()
    nxt = _i32((prev_n, max(nextn, 1)), 0, 1000, 75)[:, :nextn].cpu() if nextn else torch.zeros((prev_n, 0),
                                                                                              dtype=torch.int32)
    out = torch.full((int(cum[-1]),), -7, dtype=torch.int32, device=DEV)
    # Host reference: old seq -> sampled token at j==0 then predict[j-1]; fresh seq -> its prompt token.
    ref = [int(tok[i, j]) if mp[i] < 0 else (int(samp[mp[i]]) if j == 0 else int(nxt[mp[i], j - 1]))
           for i in range(n_seq) for j in range(int(lens[i]))]
    gather_input_ids_zos(tok.to(DEV), samp.to(DEV), nxt.to(DEV), mp.to(DEV), lens, cum, out, max_seqlen_q=max_q)
    return out.cpu(), torch.tensor(ref, dtype=torch.int32)


@pytest.mark.parametrize("nextn", [0, 3])
@pytest.mark.parametrize("old_ratio", [0.0, 0.5, 1.0])
def test_gather_input_ids_zos(nextn, old_ratio):
    got, want = _gather_case(nextn, old_ratio)
    assert got.numel() == want.numel() and torch.equal(got, want) and int((got == -7).sum()) == 0


def test_gather_input_ids_zos_tl_refuses():
    """The ``*_tl`` factory itself cannot work on this build (docs/musa/T13Y_SPEC_OPS.md §4)."""
    with pytest.raises(RuntimeError, match="unavailable on MUSA"):
        ops.gather_input_ids_zos_tl(2)(*[torch.zeros(1, dtype=torch.int32, device=DEV)] * 7)
