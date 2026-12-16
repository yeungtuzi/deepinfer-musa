"""R14-D1: decode part microbenchmarks (no Event timing, no in-forward trace).

Splits the BS=1 decode step (R12 `runner.execute_main_model` 47.836 ms, eager) into parts
using only (A) static code shapes + byte floors and (B) isolated microbenchmarks here
(`time.perf_counter` + `torch.musa.synchronize`, median of iters).

Parts (GPU0, single card unless noted):
  attn   - decode attention core: flash_mla_with_kvcache -> mp31 flash_mla_sparse_decode_musa
           (1 token, 64 heads, D=512; paged uint8 KV, 528 B ratio-1 / 288 B ratio-2 slots)
  psum   - index_attn p_sum: fp8_fp4_paged_mqa_logits (decode) + dense + sparse-candidate variants
  topk   - deep_select topk over p_sum (topk_tokens=512)
  dense  - lm_head bf16_gemm_nt (M=1/3), wv fp8_einsum_decode, fp8_block_gemv (q_a / wo / shared)
  mhc    - deep_gemm.mega_mhc (HyperConnection hc_mult=4, sinkhorn 20 iters)
  sample - DFlash sample_drafts pieces: markov_w1 lookup, markov_w2 gemv, confidence_head_fused

Run inside container deepinfer-musa:
  source scripts/env_musa.sh && MUSA_VISIBLE_DEVICES=0 .venv/bin/python probe/r14_d1_parts.py
Result JSON: probe/r14_d1_parts_result.json. Read-only probe (no deepinfer/ or tests/ edits).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

H = 5120          # hidden_size
V = 129280        # vocab_size
NH = 64           # attention heads
D = 512           # qk/head dim (kv_lora 448 + rope 64)
IDX_H = 32        # index_n_heads
IDX_D = 128       # index_head_dim
TOPK_TOK = 512    # index_topk
HC_MULT = 4
BW_GBS = 1278.0   # BF16 GEMV measured GB/s (xiaotu-sglang README §4)
FLOPS_T = 703.0   # FP8 GEMM TFLOPS (same source)

RESULTS: dict[str, dict] = {}


def bench(fn, warmup: int = 5, iters: int = 25, inner: int = 1) -> dict:
    for _ in range(warmup):
        for _ in range(inner):
            fn()
    torch.musa.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        torch.musa.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3 / inner)
    return {"ms_median": round(statistics.median(ts), 4), "ms_min": round(min(ts), 4), "ms_max": round(max(ts), 4)}


def _rec(tag: str, **kw) -> None:
    RESULTS[tag] = kw
    line = " | ".join(f"{k}={v}" for k, v in kw.items() if not isinstance(v, dict))
    print(f"[{tag}] {line}", flush=True)


# ---------------------------------------------------------------- attention
def part_attn(dev) -> None:
    from deepinfer.musa_ops.shims.flash_mla_shim import flash_mla_with_kvcache

    q = torch.randn(1, 1, NH, D, dtype=torch.bfloat16, device=dev)  # [B=1, s_q=1, H, D]
    scale = D**-0.5
    # single-cache (non-SWA view): ca_cache paged, tlen = valid selected slots (<= topk 512)
    for bpt, btag in ((528, "r1_528B"), (288, "r2_288B")):
        nb = 128
        cache = torch.randint(0, 256, (nb, 128, 1, bpt), dtype=torch.uint8, device=dev)
        for tlen in (128, 512):
            idx = torch.randint(0, nb * 128, (1, tlen), dtype=torch.int32, device=dev)
            tl = torch.full((1,), tlen, dtype=torch.int32, device=dev)

            def fn(q=q, cache=cache, idx=idx, tl=tl):
                return flash_mla_with_kvcache(q, cache, head_dim_v=D, softmax_scale=scale,
                                              indices=idx, topk_length=tl)

            r = bench(fn)
            nbytes = tlen * bpt
            _rec(f"attn_single_{btag}_tlen{tlen}", **r,
                 bytes=f"{nbytes/1024:.1f}KiB", floor_ms=round(nbytes / (BW_GBS * 1e9) * 1e3, 4),
                 per_layer_x40_ms=round(r["ms_median"] * 40, 3))
    # SWA dual-cache: swa 128 slots (528 B) + ca extra 512 slots (288 B / 528 B)
    for ebpt, etag in ((288, "r2_288B"), (528, "r1_528B")):
        swa = torch.randint(0, 256, (64, 128, 1, 528), dtype=torch.uint8, device=dev)
        ca = torch.randint(0, 256, (128, 128, 1, ebpt), dtype=torch.uint8, device=dev)
        idx1 = torch.randint(0, 64 * 128, (1, 128), dtype=torch.int32, device=dev)
        tl1 = torch.full((1,), 128, dtype=torch.int32, device=dev)
        idx2 = torch.randint(0, 128 * 128, (1, 512), dtype=torch.int32, device=dev)
        tl2 = torch.full((1,), 512, dtype=torch.int32, device=dev)

        def fn(q=q, swa=swa, ca=ca, idx1=idx1, tl1=tl1, idx2=idx2, tl2=tl2):
            return flash_mla_with_kvcache(q, swa, head_dim_v=D, softmax_scale=scale, indices=idx1,
                                          topk_length=tl1, extra_k_cache=ca,
                                          extra_indices_in_kvcache=idx2, extra_topk_length=tl2)

        r = bench(fn)
        nbytes = 128 * 528 + 512 * ebpt
        _rec(f"attn_swa_dual_extra{etag}", **r,
             bytes=f"{nbytes/1024:.1f}KiB", floor_ms=round(nbytes / (BW_GBS * 1e9) * 1e3, 4),
             per_layer_x40_ms=round(r["ms_median"] * 40, 3))


# ---------------------------------------------------------------- index p_sum / topk
def part_psum(dev) -> None:
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dg._MQA_DIM[0] = IDX_D
    T = 1
    q = (torch.randint(0, 120, (T, IDX_H, IDX_D), dtype=torch.uint8, device=dev),
         torch.full((T, IDX_H, IDX_D // 32), 127, dtype=torch.uint8, device=dev))
    w = torch.randn(T, IDX_H, dtype=torch.bfloat16, device=dev)
    sched_empty = torch.empty(0, dtype=torch.int32, device=dev)

    # dense (prefill-style) reference
    for P in (512, 1024, 4096, 16384):
        kv = (torch.randint(0, 120, (P, IDX_D), dtype=torch.uint8, device=dev),
              torch.full((P, IDX_D // 32), 127, dtype=torch.uint8, device=dev))
        ks = torch.zeros(T, dtype=torch.int32, device=dev)
        ke = torch.full((T,), P, dtype=torch.int32, device=dev)

        def fn(q=q, kv=kv, w=w, ks=ks, ke=ke, P=P):
            return dg.fp8_fp4_mqa_logits(q, kv, w, ks, ke, max_seqlen_k=P)

        r = bench(fn, iters=15)
        nbytes = P * (IDX_D + IDX_D // 32)
        _rec(f"psum_dense_P{P}", **r, bytes=f"{nbytes/1024:.1f}KiB",
             floor_ms=round(nbytes / (BW_GBS * 1e9) * 1e3, 4))

    # paged decode path (the one index_attn._compute_decode_p_sum uses); FP4 index-K rec=68 B
    blk = 128
    rec = IDX_D // 2 + IDX_D // 32  # 68
    for P in (512, 1024, 4096, 16384):
        nb = (P + blk - 1) // blk
        cache = torch.randint(0, 8, (nb, blk, 1, rec), dtype=torch.uint8, device=dev)
        bt = torch.arange(nb, dtype=torch.int32, device=dev).view(1, nb)
        lens = torch.full((T, 1), P, dtype=torch.int32, device=dev)

        def fn(q=q, cache=cache, w=w, lens=lens, bt=bt, sched=sched_empty, P=P):
            return dg.fp8_fp4_paged_mqa_logits(q, cache, w, lens, bt, sched, P)

        r = bench(fn, iters=15)
        nbytes = P * rec
        _rec(f"psum_paged_P{P}", **r, bytes=f"{nbytes/1024:.1f}KiB",
             floor_ms=round(nbytes / (BW_GBS * 1e9) * 1e3, 4))

    # sparse candidate variant (candidate-source layers): 2048 blocks x 8 = width 16384
    nb = 128
    cache = torch.randint(0, 8, (nb, blk, 1, rec), dtype=torch.uint8, device=dev)
    bt = torch.arange(nb, dtype=torch.int32, device=dev).view(1, nb)
    lens = torch.full((T, 1), 16384, dtype=torch.int32, device=dev)
    cand = torch.randint(0, nb, (T, 2048), dtype=torch.int32, device=dev)
    sched = dg.get_paged_sparse_mqa_logits_metadata(lens, bt, None, blk, cand, torch.uint8, 8)
    dg._MQA_CAND[0:1] = [cand.contiguous()]  # index_attn._remember_candidate_blocks equivalent
    qp = (q[0].unsqueeze(1), q[1].unsqueeze(1))

    def fn(qp=qp, cache=cache, w=w, sched=sched):
        return dg.fp8_fp4_paged_sparse_mqa_logits(qp, cache, w, sched, 2048, 8)

    r = bench(fn, iters=15)
    _rec("psum_sparse_cand2048x8", **r, bytes="16384*2B(p_sum out)",
         floor_ms=round(16384 * 2 / (BW_GBS * 1e9) * 1e3, 4))


def part_topk(dev) -> None:
    from deepinfer.musa_ops.shims.deep_select_shim import topk

    for W in (1024, 16384):
        p = torch.randn(1, W, dtype=torch.bfloat16, device=dev)
        end = torch.full((1,), min(W, TOPK_TOK), dtype=torch.int32, device=dev)

        def fn(p=p, end=end):
            return topk(p, TOPK_TOK, sorted=False, end=end, indices_type=torch.int32,
                        sorted_index=True, idx_oob_fill_value=-1, return_value=False)

        r = bench(fn, iters=30, inner=4)
        _rec(f"topk_W{W}", **r, bytes=f"{W*2/1024:.1f}KiB")


# ---------------------------------------------------------------- dense
def part_dense(dev) -> None:
    from deepinfer.model_executor.layers.linear import bf16_gemm_nt
    from deepinfer.musa_ops.kernels import mp31_gemm_musa

    # lm_head bf16 GEMV: [M,5120] x [129280,5120]^T ; weights 1.32 GB
    wlm = torch.randn(V, H, dtype=torch.bfloat16, device=dev)
    for M in (1, 3):
        a = torch.randn(M, H, dtype=torch.bfloat16, device=dev)
        d = torch.empty(M, V, dtype=torch.bfloat16, device=dev)

        def fn(a=a, d=d):
            return bf16_gemm_nt(a, wlm, d)

        r = bench(fn, iters=15)
        nbytes = V * H * 2
        _rec(f"lmhead_bf16gemv_M{M}", **r, bytes=f"{nbytes/2**30:.3f}GiB",
             floor_ms=round(nbytes / (BW_GBS * 1e9) * 1e3, 3))

    # wv fp8 einsum 'bhr,hdr->bhd' via the shim dispatch (V2: dequant + bmm + cast), shapes from
    # attn.py _wv_and_o_proj: a [1, o_groups=8, wv_group_dim=4096], b [8, o_lora=1024, 4096].
    from deepinfer.musa_ops.shims import deep_gemm_shim as dgs

    gh, r_dim, d_dim = 8, (NH // 8) * D, 1024  # o_groups=8, wv_group_dim=4096, o_lora_rank=1024
    T = 1
    aq = torch.randn(T, gh, r_dim, dtype=torch.float32, device=dev).clamp(-3, 3).to(torch.float8_e4m3fn)
    asf = torch.randint(111, 128, (T, gh, r_dim // 128), dtype=torch.int32, device=dev)
    bq = torch.randn(gh, d_dim, r_dim, dtype=torch.float32, device=dev).clamp(-3, 3).to(torch.float8_e4m3fn)
    # real Wv sf layout: 32x32 blocks -> uint8 ue8m0 [o_groups, o_lora//32, wv_group_dim//32]
    bsf = torch.randint(111, 128, (gh, d_dim // 32, r_dim // 32), dtype=torch.uint8, device=dev)
    oq = torch.empty(T, gh, d_dim, dtype=torch.float8_e4m3fn, device=dev)
    osf = torch.empty_strided(
        (T, (gh * d_dim) // 128), (1, dgs.get_tma_aligned_size(T, 4)), dtype=torch.int32, device=dev)
    rc0 = mp31_gemm_musa.fp8_einsum_decode_musa(aq, asf, bq, bsf, oq, osf)  # probe; R=4096 rejects

    def fn_wv():
        return dgs.fp8_einsum("bhr,hdr->bhd", (aq, asf), (bq, bsf), (oq, osf), recipe=(1, 1, 32))

    try:
        fn_wv()
        torch.musa.synchronize()
        r = bench(fn_wv, iters=25)
        nbytes = gh * d_dim * r_dim + gh * d_dim * (r_dim // 128) * 4
        _rec("wv_fp8_einsum_shimV2", **r, bytes=f"{nbytes/2**20:.1f}MiB(fp8 w)",
             floor_ms=round(nbytes / (BW_GBS * 1e9) * 1e3, 4),
             dec_kernel_rc=rc0, per_layer_x40_ms=round(r["ms_median"] * 40, 3))
    except Exception as e:  # noqa: BLE001
        _rec("wv_fp8_einsum_shimV2", note=f"FAILED {type(e).__name__}: {str(e)[:120]}", dec_kernel_rc=rc0)

    # fp8 block gemv: q_a [1280,5120], wo [5120,8192], shared gate_up [4608,5120], shared down [5120,2304]
    def gemv_case(tag, N, K, a_dtype=torch.bfloat16):
        if a_dtype == torch.bfloat16:
            a = torch.randn(1, K, dtype=torch.bfloat16, device=dev)
        else:
            a = torch.randn(1, K, dtype=torch.float32, device=dev).clamp(-3, 3).to(a_dtype)
            a_sf = torch.full((1, K // 32), 127, dtype=torch.int32, device=dev)
        bq = torch.randn(N, K, dtype=torch.float32, device=dev).clamp(-3, 3).to(torch.float8_e4m3fn)
        bsf = torch.randint(111, 128, ((N + 31) // 32, (K + 127) // 128), dtype=torch.int32, device=dev)
        d = torch.empty(1, N, dtype=torch.bfloat16, device=dev)
        rc = mp31_gemm_musa.fp8_block_gemv_musa(a, bq, bsf, d, 32, 32)
        if not rc:
            _rec(tag, note=f"rc={rc}")
            return
        torch.musa.synchronize()
        ts = []
        for _ in range(25):
            torch.musa.synchronize()
            t0 = time.perf_counter()
            mp31_gemm_musa.fp8_block_gemv_musa(a, bq, bsf, d, 32, 32)
            torch.musa.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        nbytes = N * K + N * K // 32  # fp8 + ue8m0 sf
        _rec(tag, ms_median=round(statistics.median(ts), 4), ms_min=round(min(ts), 4),
             bytes=f"{nbytes/2**20:.1f}MiB", floor_ms=round(nbytes / (BW_GBS * 1e9) * 1e3, 4))

    gemv_case("gemv_qa_1280x5120", 1280, 5120)
    gemv_case("gemv_qb_32768x1280", 32768, 1280)
    gemv_case("gemv_kva_512x5120", 512, 5120)
    gemv_case("gemv_kvb_32768x448", 32768, 448)
    gemv_case("gemv_wo_5120x8192", 5120, 8192)
    gemv_case("gemv_shared_gateup_4608x5120", 4608, 5120)
    gemv_case("gemv_shared_down_5120x2304", 5120, 2304)


# ---------------------------------------------------------------- mega_mhc
def part_mhc(dev) -> None:
    from deepinfer.musa_ops.shims.deep_gemm_shim import mega_mhc

    T, Dm, M = 1, H, HC_MULT
    x = torch.randn(T, Dm, dtype=torch.bfloat16, device=dev)
    residual = torch.randn(T, M, Dm, dtype=torch.bfloat16, device=dev)
    prev_pre_mix = torch.randn(T, M, 1, dtype=torch.float32, device=dev)
    post_mix = torch.randn(T, M, 1, dtype=torch.float32, device=dev)
    comb_res_mix = torch.randn(T, M, M, dtype=torch.float32, device=dev)
    new_residual = torch.empty(T, M, Dm, dtype=torch.bfloat16, device=dev)
    new_prev_mix = torch.empty(T, M, 1, dtype=torch.float32, device=dev)
    new_post_mix = torch.empty(T, M, 1, dtype=torch.float32, device=dev)
    new_comb = torch.empty(T, M, M, dtype=torch.float32, device=dev)
    y_bf16 = torch.empty(T, Dm, dtype=torch.bfloat16, device=dev)
    m_pad = (T + 3) // 4 * 4
    y_gemm_sf = torch.empty(Dm // 128, m_pad, dtype=torch.int32, device=dev).mT[:T]

    for fn_dt, fn_shape in ((torch.float32, (M, M * Dm)), (torch.bfloat16, (M, M * Dm))):
        fn = torch.randn(*fn_shape, dtype=torch.float32, device=dev).to(fn_dt)
        mix_scales = torch.rand(M, dtype=torch.float32, device=dev) + 0.5
        mix_bases = torch.randn(M, dtype=torch.float32, device=dev)
        rms_w = torch.randn(Dm, dtype=torch.bfloat16, device=dev)
        try:
            def call():
                mega_mhc(x, residual, prev_pre_mix, post_mix, comb_res_mix,
                         fn=fn, mix_scales=mix_scales, mix_bases=mix_bases,
                         hc_mult=M, hc_norm_eps=1e-6, hc_pre_eps=1e-6, hc_post_scale=1.0,
                         sinkhorn_eps=1e-6, num_sinkhorn_iters=20,
                         rmsnorm_weight=rms_w, rmsnorm_eps=1e-20, rmsnorm_scale=1.0,
                         new_residual=new_residual, new_prev_mix=new_prev_mix,
                         new_post_mix=new_post_mix, new_comb_res_mix=new_comb,
                         y_bf16=y_bf16, y_gemm_sf=y_gemm_sf)
            call()
            torch.musa.synchronize()
        except Exception as e:  # noqa: BLE001
            _rec(f"mhc_fn{str(fn_dt).split('.')[-1]}", note=f"FAILED {type(e).__name__}: {str(e)[:120]}")
            continue
        ts = []
        for _ in range(25):
            torch.musa.synchronize()
            t0 = time.perf_counter()
            call()
            torch.musa.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        nbytes = T * (M * Dm * 2 * 2 + M * M * 4 + Dm * 2 + Dm + Dm // 32)
        _rec(f"mhc_fn{str(fn_dt).split('.')[-1]}", ms_median=round(statistics.median(ts), 4),
             ms_min=round(min(ts), 4), bytes=f"{nbytes/1024:.1f}KiB",
             floor_ms=round(nbytes / (BW_GBS * 1e9) * 1e3, 4), per_layer_x40_ms=round(statistics.median(ts) * 40, 3))


# ---------------------------------------------------------------- DFlash sample pieces
def part_sample(dev) -> None:
    from deepinfer.model_executor.layers.linear import bf16_gemm_nt
    from deepinfer.model_executor.layers.tilelang_ops.dflash import confidence_head_fused

    rank = 256  # dspark_markov_rank
    # markov_w1: VocabParallelEmbedding(vocab, rank) lookup for 3 draft tokens
    emb = torch.randn(V, rank, dtype=torch.bfloat16, device=dev)
    toks = torch.randint(0, V, (3,), dtype=torch.int64, device=dev)

    def fn_emb():
        return emb[toks]

    r = bench(fn_emb, iters=30, inner=8)
    _rec("markov_w1_lookup_x3", **r, bytes=f"{3*rank*2}B")

    # markov_w2: ReplicatedLinear(rank -> vocab, bf16): logits += w1 @ w2^T, per draft step
    w2 = torch.randn(V, rank, dtype=torch.bfloat16, device=dev)
    w1 = torch.randn(1, rank, dtype=torch.bfloat16, device=dev)
    logits = torch.empty(1, V, dtype=torch.bfloat16, device=dev)
    acc = torch.zeros(1, V, dtype=torch.bfloat16, device=dev)

    def fn_w2():
        return bf16_gemm_nt(w1, w2, logits, acc)

    r = bench(fn_w2, iters=15)
    nbytes = V * rank * 2
    _rec("markov_w2_gemv_perstep", **r, bytes=f"{nbytes/2**20:.1f}MiB",
         floor_ms=round(nbytes / (BW_GBS * 1e9) * 1e3, 4), x3_steps_ms=round(r["ms_median"] * 3, 4))

    # confidence_head_fused: [1, H] x proj[1, H+rank] + markov emb -> [1]
    hidden = torch.randn(1, H, dtype=torch.bfloat16, device=dev)
    weight = torch.randn(1, H + rank, dtype=torch.bfloat16, device=dev)
    memb = torch.randn(1, rank, dtype=torch.bfloat16, device=dev)
    out = torch.empty(1, dtype=torch.float32, device=dev)

    def fn_ch():
        return confidence_head_fused(hidden, weight=weight, temperature=1.0, markov_emb=memb, out=out)

    try:
        fn_ch()
        r = bench(fn_ch, iters=30, inner=4)
        _rec("confidence_head_perstep", **r, bytes=f"{(H+rank)*2}B",
             x3_steps_ms=round(r["ms_median"] * 3, 4))
    except Exception as e:  # noqa: BLE001
        _rec("confidence_head_perstep", note=f"FAILED {type(e).__name__}: {str(e)[:120]}")

    # process_sampling: covered by step_profiler (tilelang.fused_sample_tl 0.16-0.21 ms/step);
    # micro-bench its topk core here for reference.
    from deepinfer.musa_ops.shims.deep_select_shim import topk
    lg = torch.randn(1, V, dtype=torch.bfloat16, device=dev)
    end = torch.full((1,), 64, dtype=torch.int32, device=dev)  # force_topk candidate width placeholder

    def fn_ps():
        return topk(lg, 1, sorted=True, end=end, indices_type=torch.int32)

    r = bench(fn_ps, iters=15)
    _rec("sampling_topk1_over_V", **r, bytes=f"{V*2/2**20:.1f}MiB",
         floor_ms=round(V * 2 / (BW_GBS * 1e9) * 1e3, 3))


# ---------------------------------------------------------------- fused KV store / index q quant
def part_kvstore(dev) -> None:
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mg

    # ca-cache store: norm + rope + fp8(e4m3,gr32,ue8m0) cast + paged store, 1 token, D=512 (528 B/tok)
    x = torch.randn(1, 1, D, dtype=torch.bfloat16, device=dev)
    w = torch.randn(D, dtype=torch.bfloat16, device=dev)
    pos = torch.tensor([1024], dtype=torch.int32, device=dev)
    cos = torch.randn(2048, D, dtype=torch.float32, device=dev)
    sin = torch.randn(2048, D, dtype=torch.float32, device=dev)
    cache = torch.empty(8, 128, 1, D, dtype=torch.uint8, device=dev)
    csf = torch.empty(8, 128, 1, D // 32, dtype=torch.uint8, device=dev)
    slot = torch.tensor([257], dtype=torch.int32, device=dev)

    def call_store():
        return mg.fused_norm_rope_hadamard_cast_store_musa(
            x, w, 1e-6, True, pos, cos, sin, True, D, 0, True, False,
            False, 1.0, "e4m3", 32, True, "ue8m0",
            None, "", False, None, None,
            True, cache, csf, slot, 128)

    rc = call_store()
    if rc is False:
        _rec("kvstore_ca_1tok", note="kernel rejected (rc=False)")
    else:
        r = bench(call_store, iters=30, inner=4)
        _rec("kvstore_ca_1tok", **r, bytes=f"{528}B out", note=f"rc={rc}")

    # index q: norm + rope + hadamard + fp4(e2m1,gr32,ue8m0) cast, [1, 32, 128] -> [1,32,64]+sf
    xq = torch.randn(1, IDX_H, IDX_D, dtype=torch.bfloat16, device=dev)
    wq = torch.randn(IDX_D, dtype=torch.bfloat16, device=dev)
    oq = torch.empty(1, IDX_H, IDX_D // 2, dtype=torch.uint8, device=dev)
    osfq = torch.empty(1, IDX_H, IDX_D // 32, dtype=torch.uint8, device=dev)

    def call_q():
        return mg.fused_norm_rope_hadamard_cast_store_musa(
            xq, wq, 1e-6, True, pos, cos, sin, True, 64, 0, True, False,
            True, 1.0, "e2m1", 32, True, "ue8m0",
            None, "", True, oq, osfq,
            False, None, None, None, 128)

    rc = call_q()
    if rc is False:
        _rec("indexq_fp4_1tok", note="kernel rejected (rc=False)")
    else:
        r = bench(call_q, iters=30, inner=4)
        _rec("indexq_fp4_1tok", **r, bytes=f"{IDX_H*(64+4)}B out", note=f"rc={rc}")


PARTS = {
    "kvstore": part_kvstore,
    "attn": part_attn,
    "psum": part_psum,
    "topk": part_topk,
    "dense": part_dense,
    "mhc": part_mhc,
    "sample": part_sample,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="attn,psum,topk,dense,mhc,sample")
    ap.add_argument("--json", default=os.path.join(_PROJECT_ROOT, "probe", "r14_d1_parts_result.json"))
    args = ap.parse_args()

    try:
        from deepinfer.musa_ops import torch_cuda_bridge
        torch_cuda_bridge.install()
    except Exception:  # noqa: BLE001
        pass

    dev = torch.device("musa", 0)
    torch.musa.set_device(0)
    for name in args.parts.split(","):
        name = name.strip()
        if not name:
            continue
        t0 = time.perf_counter()
        print(f"===== part {name} =====", flush=True)
        try:
            PARTS[name](dev)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            RESULTS[name] = {"error": f"{type(e).__name__}: {e}"}
        print(f"===== part {name} done in {time.perf_counter()-t0:.1f}s =====", flush=True)

    with open(args.json, "w") as f:
        json.dump(RESULTS, f, indent=2)
    print(f"\n[R14-D1] wrote {args.json} ({len(RESULTS)} entries)")


if __name__ == "__main__":
    main()