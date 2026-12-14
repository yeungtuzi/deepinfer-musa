"""Unit tests for MUSA third backend of tilelang_ops (PRB-09 #1-#7)."""

import ast, glob, pytest, torch, torch.nn.functional as F, torch_musa  # noqa: F401
from deepinfer.model_executor.layers.tilelang_ops import ops
from tile_kernels import quant
from tile_kernels.torch import cast_back as torch_cast_back
from deepinfer.model_executor.layers.tilelang_ops.cache_common import (
    FP4_INDEX_KV_FORMAT, FP8_FLOAT32_SF_INDEX_KV_FORMAT, MXFP8_INDEX_KV_FORMAT, V41_FORMAT, V41_FP4_FORMAT,
    alloc_kv_cache, ref_cast_from_bf16, split_kv_cache,
)
from deepinfer.model_executor.layers.tilelang_ops.candidate_blocks import (
    candidate_block_max, candidate_block_max_ref, get_candidate_compact_lens, get_candidate_compact_lens_ref,
    restore_candidate_indices_inplace, restore_candidate_indices_inplace_ref,
)
from deepinfer.model_executor.layers.tilelang_ops.compress import (
    compress_and_update_state_decode, compress_and_update_state_decode_ref,
    compress_and_update_state_prefill, compress_and_update_state_prefill_ref,
)
from deepinfer.model_executor.layers.tilelang_ops.flash_mla_utils import convert_kv_index, convert_kv_index_ref
from deepinfer.model_executor.layers.tilelang_ops.fused_transform import (
    CastArgs, HadamardArgs, KVCacheOutArgs, NormArgs, RopeArgs, fused_norm_rope_hadamard_cast_store_kvcache, hadamard_transform_ref,
)
from deepinfer.model_executor.layers.tilelang_ops.gather import gather
from deepinfer.model_executor.layers.tilelang_ops.kv_index_cat import kv_index_cat, kv_index_cat_ref
from deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache import load_paged_kv_cache, load_paged_kv_cache_ref
from deepinfer.model_executor.layers.tilelang_ops.store_kv_cache import store_kv_cache

DEV = "musa"
_cos = lambda a, b: float(F.cosine_similarity(a.reshape(-1).float(), b.reshape(-1).float(), dim=0).item())


def _ref_store(kv: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor, layout) -> None:
    bs, sp = split_kv_cache(cache, layout)
    enc = ref_cast_from_bf16(kv, layout)
    sf = enc.sf_data.clone(memory_format=torch.contiguous_format).view(torch.uint8).view(kv.shape[0], -1) if layout.sf_format == "ue8m0" else enc.sf_data.view(kv.shape[0], -1)
    for dst, src in ((sp.quantized_data, enc.quantized_data), (sp.sf_data, sf)):
        d = dst.view(torch.uint8) if dst.dtype == torch.float8_e4m3fn else dst
        s = src.view(torch.uint8) if src.dtype == torch.float8_e4m3fn else src
        for i, sl in enumerate(slots.tolist()):
            if sl >= 0:
                d[sl // bs, sl % bs] = s[i]


def test_dispatch_and_symbol_coverage() -> None:
    assert ops._pkg.__file__.endswith("tilelang_ops/musa/__init__.py")
    for p in glob.glob("deepinfer/model_executor/layers/tilelang_ops/cuda/*.py"):
        for n in ast.parse(open(p).read()).body:
            if isinstance(n, ast.FunctionDef) and n.name.endswith("_tl"):
                assert hasattr(ops, n.name), f"missing {n.name}"
    for name in (
        "gather_tl", "load_paged_kv_cache_tl", "store_kv_cache_tl", "kv_index_cat_tl",
        "fused_norm_rope_hadamard_cast_store_kvcache_tl", "compress_and_update_state_prefill_tl",
        "compress_and_update_state_decode_tl", "candidate_block_max_tl", "get_candidate_compact_lens_tl",
        "restore_candidate_indices_inplace_tl", "convert_kv_index_tl",
    ):
        assert getattr(ops, name).__module__.startswith("deepinfer.model_executor.layers.tilelang_ops.musa.")
def test_gather_and_kv_index_cat() -> None:
    yg, yc = [], []
    for s in (0, 1):
        torch.manual_seed(s)
        x = torch.randn(32, 80, device=DEV, dtype=torch.bfloat16)[:, :64]
        idx = torch.randint(0, 32, (20,), device=DEV, dtype=torch.int32); idx[0], idx[5] = -1, 32
        y, ref = gather(x, idx), torch.zeros(20, 64, device=DEV, dtype=torch.bfloat16)
        v = (idx >= 0) & (idx < 32); ref[v] = x[idx[v].long()]
        assert _cos(y, ref) >= 0.9999 and torch.equal(y, ref); yg.append(y)
        a, b = torch.randint(0, 100, (16, 8), device=DEV, dtype=torch.int32), torch.randint(-1, 20, (16, 12), device=DEV, dtype=torch.int32)
        cat = kv_index_cat(a, b, 11, 29); assert torch.equal(cat, kv_index_cat_ref(a, b, 11, 29)); yc.append(cat)
    assert not torch.equal(yg[0], yg[1]) and not torch.equal(yc[0], yc[1])


@pytest.mark.parametrize("layout", [V41_FORMAT, V41_FP4_FORMAT, FP4_INDEX_KV_FORMAT, FP8_FLOAT32_SF_INDEX_KV_FORMAT, MXFP8_INDEX_KV_FORMAT])
def test_store_and_load_paged_kv_cache(layout) -> None:
    outs = []
    for s in (0, 1):
        torch.manual_seed(s)
        bs, kv = 16, torch.randn(20, layout.num_elements, device=DEV, dtype=torch.bfloat16)
        slots = torch.arange(20, device=DEV, dtype=torch.int32) + (s * 3); slots[2] = -1
        c1, c2 = alloc_kv_cache(layout, 4, bs, device=DEV).zero_(), alloc_kv_cache(layout, 4, bs, device=DEV).zero_()
        store_kv_cache(kv, c1, slots, layout=layout); _ref_store(kv, c2, slots, layout); assert torch.equal(c1, c2)
        segs = torch.tensor([[0, 0, bs, 0], [-1, 0, 4, bs], [1, 0, 8, bs + 4]], device=DEV, dtype=torch.int32)
        got, ref = load_paged_kv_cache(c1, segs, bs + 12, layout=layout), load_paged_kv_cache_ref(c2, segs, bs + 12, layout=layout)
        if layout.do_cast:
            assert _cos(got.bf16_data, ref.bf16_data) >= 0.9999; outs.append(got.bf16_data)
        else:
            assert torch.equal(got.quantized_data.view(torch.uint8), ref.quantized_data.view(torch.uint8))
            assert torch.equal(got.sf_data.view(torch.uint8), ref.sf_data.view(torch.uint8)); outs.append(got.quantized_data.view(torch.uint8))
    assert not torch.equal(outs[0], outs[1])


def test_fused_transform() -> None:
    ob, oq = [], []
    for s in (0, 1):
        torch.manual_seed(s)
        x = torch.randn(8, 2, 512, device=DEV, dtype=torch.bfloat16)
        w, pos, cs = torch.randn(512, device=DEV, dtype=torch.bfloat16), torch.randint(0, 32, (8,), device=DEV, dtype=torch.int32), torch.randn(32, 64, device=DEV)
        got = fused_norm_rope_hadamard_cast_store_kvcache(x, NormArgs(w, 1e-6), RopeArgs(pos, cs, 64, True, 448), HadamardArgs(1.0 / (512**0.5)))
        xf = x.float(); rw = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).bfloat16()
        cc, ss, rf = cs[pos.long(), :32].unsqueeze(1), cs[pos.long(), 32:].unsqueeze(1), rw[..., 448:].float()
        rw[..., 448:] = torch.cat((rf[..., :32] * cc - rf[..., 32:] * ss, rf[..., :32] * ss + rf[..., 32:] * cc), dim=-1).bfloat16()
        assert _cos(got, hadamard_transform_ref(rw, 1.0 / (512**0.5))) >= 0.9999; ob.append(got)
        qg, sfg = fused_norm_rope_hadamard_cast_store_kvcache(x, cast_args=CastArgs("e4m3", 32, True, "ue8m0"))
        qr, sfr = quant.per_token_cast(x.view(-1, 512), "e4m3", 32, round_sf=True, use_packed_ue8m0=True)
        assert torch.equal(qg.view(torch.uint8).view(-1, 512), qr.view(torch.uint8)) and torch.equal(sfg.view(torch.uint8).view(-1), sfr.view(torch.uint8).view(-1)); oq.append(qg.view(torch.uint8))
        cb = fused_norm_rope_hadamard_cast_store_kvcache(x[:, :1, :], cast_args=CastArgs("e4m3", 32, True, "ue8m0"), out_args=KVCacheOutArgs(alloc_kv_cache(V41_FORMAT, 2, 16, device=DEV).zero_(), torch.arange(8, device=DEV, dtype=torch.int32), out=torch.empty_like(x[:, :1, :]), out_stage="cast_back"))
        sff = (sfr.view(8, 2, -1)[:, 0].contiguous().view(torch.uint8).to(torch.int32) * (1 << 23)).view(torch.float32)
        assert _cos(cb, torch_cast_back((qr.view(8, 2, 512)[:, 0].contiguous(), sff), "bf16", block_size=(1, 32))) >= 0.9999
    assert not torch.equal(ob[0], ob[1]) and not torch.equal(oq[0], oq[1])


def test_compress_and_candidate_blocks() -> None:
    op, od, oc = [], [], []
    for s in (0, 1):
        torch.manual_seed(s)
        cu_q, cu_k, cu_c = torch.tensor([0, 4, 7], device=DEV, dtype=torch.int32), torch.tensor([0, 6, 11], device=DEV, dtype=torch.int32), torch.tensor([0, 2, 4], device=DEV, dtype=torch.int32)
        cmap, sb = torch.tensor([0, 0, 1, 1], device=DEV, dtype=torch.int32), torch.tensor([0, 1], device=DEV, dtype=torch.int32)
        sc, la, c1 = torch.randn(7, 32, device=DEV), torch.randn(7, 32, device=DEV), torch.randn(4, 16, 2, 32, device=DEV); c2 = c1.clone()
        gp, rp = compress_and_update_state_prefill(sc, la, c1, sb, cmap, cu_q, cu_k, cu_c, 2), compress_and_update_state_prefill_ref(sc, la, c2, sb, cmap, cu_q, cu_k, cu_c, 2)
        assert _cos(gp, rp) >= 0.9999 and torch.equal(c1, c2); op.append(gp)
        cl = torch.tensor([6, 7], device=DEV, dtype=torch.int32)
        gd, rd = compress_and_update_state_decode(sc[:2], la[:2], c1, sb, cl, 1, 2), compress_and_update_state_decode_ref(sc[:2], la[:2], c2, sb, cl, 1, 2)
        assert _cos(gd, rd) >= 0.9999 and torch.equal(c1, c2); od.append(gd)
        logits, vlens = torch.randn(4, 64, device=DEV, dtype=torch.bfloat16), torch.tensor([20, 35, 64, 12], device=DEV, dtype=torch.int32)
        sg, vg = candidate_block_max(logits, vlens, 8); sr, vr = candidate_block_max_ref(logits, vlens, 8)
        assert torch.equal(vg, vr) and torch.equal(sg[:, :8], sr); oc.append(sg[:, :8])
        cblk = torch.tensor([[0, 2, -1, 1], [1, 3, 4, -1], [0, 5, 7, 2], [0, 1, -1, -1]], device=DEV, dtype=torch.int32)
        assert torch.equal(get_candidate_compact_lens(cblk, vlens, 8), get_candidate_compact_lens_ref(cblk, vlens, 8))
        ci = torch.randint(-1, 32, (4, 16), device=DEV, dtype=torch.int32); cir, cbp = ci.clone(), F.pad(cblk, (0, 4), value=-1)
        off = torch.tensor([0, 100, 200, 300], device=DEV, dtype=torch.int32)
        restore_candidate_indices_inplace(ci, cbp, 8, off); restore_candidate_indices_inplace_ref(cir, cbp, 8, off); assert torch.equal(ci, cir)
        tk, cl2, bt = torch.randint(0, 64, (2, 1, 16), device=DEV, dtype=torch.int32), torch.tensor([[10], [16]], device=DEV, dtype=torch.int32), torch.randint(0, 50, (2, 8), device=DEV, dtype=torch.int32)
        tkr = convert_kv_index_ref(tk, 8, cl2, bt); convert_kv_index(tk, 8, cl2, bt); assert torch.equal(tk, tkr)
    assert not torch.equal(op[0], op[1]) and not torch.equal(od[0], od[1]) and not torch.equal(oc[0], oc[1])


def test_unavailable_stubs() -> None:
    # `norm_tl`, `expand_swa_index_tl` (T13), `fused_sample_tl` (T13S), the T13Y sampling/spec batch and
    # `gather_input_ids_zos_tl` gained real MUSA implementations, so they no longer raise. Assert only the
    # stub mechanism, on names still listed in musa/stubs.py `_STUB_NAMES` (vision / CP paths).
    for fn, args in ((ops.rgb_pad_to_patches_tl, ()), (ops.yoco_cp_boundary_fused_tl, ())):
        with pytest.raises(ops.KernelUnavailableError): fn(*args)
    with pytest.raises(ops.KernelUnavailableError): _ = ops.does_not_exist_tl


def _dst_offsets_reference(dst_offsets: torch.Tensor, seg_lens: torch.Tensor) -> torch.Tensor:
    """Elementwise reference of the destination rows, without any mask + nonzero."""
    rows = []
    for dst, length in zip(dst_offsets.tolist(), seg_lens.tolist(), strict=True):
        rows.extend(range(dst, dst + length))
    return torch.tensor(rows, dtype=torch.int64, device=dst_offsets.device)


@pytest.mark.parametrize(
    "dst,lens",
    [
        (list(range(0, 128 * 32, 32)), [32] * 128),  # gate-like: 128 full pages of 32 rows
        ([0, 32, 36, 44], [32, 4, 8, 5]),  # full page, absent page, partial tail
        ([0, 0, 10], [3, 0, 4]),  # zero-length segment in the middle
        ([9, 0, 5], [2, 3, 1]),  # unordered destinations (merged-index pattern reverses its tail)
    ],
)
def test_segment_row_helpers_match_cartesian_form(dst, lens) -> None:
    """T13h: the O(n) row mapping in `kv_ops` must equal the old mask+nonzero cartesian form."""
    from deepinfer.model_executor.layers.tilelang_ops.musa.kv_ops import (
        _rows_per_segment,
        _segment_dst_offsets,
        _segment_src_offsets,
    )

    block_size = 32
    d = torch.tensor(dst, dtype=torch.int64, device=DEV)
    length = torch.tensor(lens, dtype=torch.int64, device=DEV)
    begins = torch.tensor([(i * 7) % block_size for i in range(len(lens))], dtype=torch.int64, device=DEV)
    # Old form: (num_segments, block_size) cartesian product, masked, then nonzero.
    offsets = torch.arange(block_size, dtype=torch.int64, device=DEV)
    valid = offsets.unsqueeze(0) < length.unsqueeze(1)
    old_dst = (d.unsqueeze(1) + offsets.unsqueeze(0))[valid]
    old_src = (begins.unsqueeze(1) + offsets.unsqueeze(0))[valid]
    got_dst, got_src = _segment_dst_offsets(d, length), _segment_src_offsets(begins, length)
    assert torch.equal(got_dst, old_dst)
    assert torch.equal(got_src, old_src)
    assert torch.equal(got_dst, _dst_offsets_reference(d, length))
    seg_id, row_in_seg = _rows_per_segment(length)
    assert torch.equal(seg_id, torch.repeat_interleave(torch.arange(len(lens), device=DEV), length))
    assert torch.equal(row_in_seg, (got_src - begins[seg_id]))
    # degenerate: all segments empty
    empty = torch.zeros(2, dtype=torch.int64, device=DEV)
    assert _segment_dst_offsets(empty, empty).numel() == 0
    assert _segment_src_offsets(empty, empty).numel() == 0


def test_compress_decode_zero_context_len_and_convert_kv_index_negative() -> None:
    torch.manual_seed(42)
    dim, ratio, state_tok = 128, 2, 4
    state_cache = torch.full((3, state_tok, 2, dim), float("nan"), device=DEV, dtype=torch.float32)
    # Row 1 has clen=2 (reads slots 0 and 1 -> pre-populate slot 0 clean); Row 2 has clen=1 (writes slot 0 only); Row 0 has clen=0 (dummy)
    state_cache[1, 0].zero_()
    score = torch.randn((3, dim), device=DEV, dtype=torch.float32)
    latent = torch.randn((3, dim), device=DEV, dtype=torch.float32)
    sidx = torch.tensor([0, 1, 2], device=DEV, dtype=torch.int32)
    clens = torch.tensor([0, 2, 1], device=DEV, dtype=torch.int32)

    kv_out = compress_and_update_state_decode(score, latent, state_cache, sidx, clens, 1, compress_ratio=ratio)
    assert torch.isnan(kv_out).sum().item() == 0
    assert torch.all(kv_out[0] == 0)
    assert torch.all(kv_out[2] == 0)
    assert torch.isnan(state_cache[0]).all()  # clen=0 dummy row must not write/touch state_cache

    bt = torch.tensor([[3, 5, -1], [2, -1, 1]], device=DEV, dtype=torch.int32)
    topk_idx = torch.tensor([[[0, 9, -1, 20, 1]], [[8, -1, 4, 2, 0]]], device=DEV, dtype=torch.int32)
    cl = torch.tensor([[4], [4]], device=DEV, dtype=torch.int32)
    convert_kv_index(topk_idx, 8, cl, bt)
    # Row 0: idx 0 -> 24, idx 9 -> 41, -1 preserved, idx 20 -> bt[0,2]=-1 -> -1, col4 >= cl -> -1
    # Row 1: idx 8 -> bt[1,1]=-1 -> -1, -1 preserved, idx 4 -> 20, idx 2 -> 18, col4 >= cl -> -1
    assert topk_idx.tolist() == [[[24, 41, -1, -1, -1]], [[-1, -1, 20, 18, -1]]]


def test_store_kv_cache_fp4_index_end_to_end_with_paged_mqa_logits() -> None:
    from deepinfer.model_executor.layers.tilelang_ops.cache_common import KVCacheTensors, ref_cast_to_bf16
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    torch.manual_seed(7)
    T, H, D, blk, nb, B = 2, 8, 128, 8, 3, 4
    cache = alloc_kv_cache(FP4_INDEX_KV_FORMAT, nb, blk, device=DEV)
    cache.zero_()
    bt = torch.tensor([[2, 0], [1, 2]], dtype=torch.int32, device=DEV)
    # Populate logical positions 0..10 for seq 0 (slots on pages 2,0) and 0..9 for seq 1 (pages 1,2)
    xk = torch.randn((11, 1, D), device=DEV, dtype=torch.bfloat16)
    slots = torch.tensor([2 * blk + i for i in range(blk)] + [0 * blk + i for i in range(3)], dtype=torch.int32, device=DEV)
    store_kv_cache(xk, cache, slots)

    q_bf = torch.randn((T, H, D), device=DEV, dtype=torch.bfloat16)
    q_fmt = FP4_INDEX_KV_FORMAT
    # Reuse ref_cast_from_bf16 with an unpacked scale layout view (e2m1/32, ue8m0)
    enc_q = ref_cast_from_bf16(q_bf.reshape(-1, D), q_fmt)
    sf_q_u8 = enc_q.sf_data.clone(memory_format=torch.contiguous_format).view(torch.uint8).view(T, H, D // 32)
    q_pair = (enc_q.quantized_data.view(torch.uint8).view(T, 1, H, D // 2), sf_q_u8.unsqueeze(1))

    w = torch.randn((T, H), device=DEV, dtype=torch.bfloat16)
    klen = torch.tensor([11, 6], dtype=torch.int32, device=DEV)
    qidx = torch.tensor([0, 1], dtype=torch.int32, device=DEV)
    cand = torch.tensor([[0, 2, -1], [1, 0, -1]], dtype=torch.int32, device=DEV)

    dg._MQA_DIM[0] = D
    dg._MQA_CAND[0] = cand
    sched = dg.get_paged_sparse_mqa_logits_metadata(klen, bt, qidx, blk, cand, torch.uint8, B)
    out_sparse = dg.fp8_fp4_paged_sparse_mqa_logits(q_pair, cache, w, sched, cand.shape[1], B)

    # Reconstruct dequantized keys from stored xk and compare row 0 (positions mapped by bt[0]=[2,0])
    _, sp = split_kv_cache(cache, FP4_INDEX_KV_FORMAT)
    k_sf_f32 = (sp.sf_data.to(torch.int32) * (1 << 23)).view(torch.float32)
    k_deq_blks = ref_cast_to_bf16(
        KVCacheTensors(sp.quantized_data, k_sf_f32, None),
        FP4_INDEX_KV_FORMAT,
    ).float()
    q_sf_f32 = (sf_q_u8.reshape(T * H, D // 32).to(torch.int32) * (1 << 23)).view(torch.float32)
    q_deq = ref_cast_to_bf16(
        KVCacheTensors(enc_q.quantized_data, q_sf_f32, None),
        q_fmt,
    ).view(T, H, D).float()
    for b_slot, bid in enumerate(cand[0].tolist()):
        if bid < 0:
            assert torch.all(out_sparse[0, b_slot * B : (b_slot + 1) * B].float() < -1e29)
            continue
        for off in range(B):
            pos = bid * B + off
            col = b_slot * B + off
            if pos >= int(klen[0]):
                assert out_sparse[0, col].float().item() < -1e29
            else:
                pg = int(bt[0, pos // blk].item())
                k_vec = k_deq_blks[pg, pos % blk]
                ref_val = (torch.relu(q_deq[0] @ k_vec) * w[0].float()).sum().item()
                assert abs(out_sparse[0, col].float().item() - ref_val) <= 0.05 * max(1.0, abs(ref_val))

