"""R14 diagnostic: which sym-buffer region does the MANUAL stage1 write differently
from the .so decode path?

Sequence (T=4):
  A) .so mxfp4_mega_moe_decode (prepare+stage1+stage2) -> snapshot spans
  B) memset spans to 0, manual prepare + stage1          -> snapshot spans
  C) diff spans; then manual stage2 -> ok/fail
Spans: [0, off[0]) = decode workspace (expert counts/masks);
       [off[4], end) = l1/l2 activation pools + sf + topk_w + combine buffer.
"""
from __future__ import annotations

import ctypes
import os
import sys

import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from deepinfer.musa_ops.kernels import mp31_mega_moe_musa as m3  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r14_megamoe_stage_split import (  # noqa: E402
    E, H, I, TOPK, CLAMP_VAL,
    _Dim3, _SymBuf, _TME, _find_stub_symbol,
    make_mxfp4_weight, quant_act_gk32, smem_and_pool,
)

DEV = torch.device("musa:0")


def main() -> None:
    torch.musa.set_device(0)
    sym = m3.MusaMegaMoESymmBuffer(None, E, 128, TOPK, H, I, device=DEV)
    l1_q, l1_sf = make_mxfp4_weight(E, I * 2, H, seed=101, device=DEV)
    l2_q, l2_sf = make_mxfp4_weight(E, H, I, seed=202, device=DEV)
    lib = m3._load_lib()

    out_bytes = ctypes.c_int64(0)
    offsets = (ctypes.c_int64 * 10)()
    assert lib.mp31_mega_moe_get_layout(1, E, 256, TOPK, H, I, ctypes.byref(out_bytes), offsets) == 0
    base = sym._ipc_raw_ptr
    total = sym.ipc_num_bytes
    l1_acts = base + offsets[4]
    l1_acts_sf = base + offsets[5]
    l2_acts = base + offsets[7]
    l2_acts_sf = base + offsets[8]

    def encode(ptr, dims, strides):
        t = _TME()
        d = (ctypes.c_uint64 * 3)(*dims)
        s = (ctypes.c_uint64 * 2)(*strides)
        assert lib.muTensorDescriptorEncode(ctypes.byref(t), 1, 3, ptr, d, s, 0, 0) == 0
        return t

    lib.muTensorDescriptorEncode.argtypes = [
        ctypes.POINTER(_TME), ctypes.c_int, ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.c_uint64,
    ]
    lib.muTensorDescriptorEncode.restype = ctypes.c_int

    s1_smem, s2_smem, pool, padded_sf = smem_and_pool(E, 1)
    tme_l1_acts = encode(l1_acts, [H, pool, 1], [H, H * pool])
    tme_l2_acts = encode(l2_acts, [I, pool, 1], [I, I * pool])
    l1_w_se, l1_w_sn = int(l1_q.stride(0)), int(l1_q.stride(1))
    l2_w_se, l2_w_sn = int(l2_q.stride(0)), int(l2_q.stride(1))
    tme_l1_w = encode(l1_q.data_ptr(), [H // 2, I * 2, E], [l1_w_sn, l1_w_se])
    tme_l2_w = encode(l2_q.data_ptr(), [I // 2, H, E], [l2_w_sn, l2_w_se])

    so_path = os.path.join(_PROJECT_ROOT, "deepinfer", "musa_ops", "csrc", "_mp31_mega_moe.so")
    s1 = getattr(lib, _find_stub_symbol(so_path, "stage1_implILj256ELj5120ELj2304ELj48E"))
    s1.argtypes = [
        ctypes.c_uint, _SymBuf,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        _TME, _TME, ctypes.c_float, ctypes.c_float,
    ]
    s1.restype = None
    s2 = getattr(lib, _find_stub_symbol(so_path, "stage2_implILj256ELj5120ELj2304ELj48E"))
    s2.argtypes = [
        _SymBuf, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, _TME, _TME,
    ]
    s2.restype = None
    push = lib.__musaPushCallConfiguration
    push.argtypes = [_Dim3, _Dim3, ctypes.c_size_t, ctypes.c_void_p]
    push.restype = ctypes.c_uint

    lib.musaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.musaMemcpy.restype = ctypes.c_int
    lib.musaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.musaMemset.restype = ctypes.c_int
    MUSA_MEMCPY_D2H = 2

    stream_ptr = m3._stream_ptr(DEV)
    sym_buf = _SymBuf()
    sym_buf.base = base
    sym_buf.rank_idx = 0
    l1_sf_se, l1_sf_sn, l1_sf_sk = (int(l1_sf.stride(0)), int(l1_sf.stride(1)), int(l1_sf.stride(2)))
    l2_sf_se, l2_sf_sn, l2_sf_sk = (int(l2_sf.stride(0)), int(l2_sf.stride(1)), int(l2_sf.stride(2)))

    def do_prepare(x_fp8, x_sf, idx, tw):
        assert lib.mp31_mega_moe_prepare_inputs(
            x_fp8.data_ptr(), x_sf.data_ptr(), int(x_sf.stride(0)), int(x_sf.stride(1)), 1,
            idx.data_ptr(), tw.data_ptr(),
            sym.ipc_x_ptr, sym.ipc_x_sf_ptr, sym.ipc_topk_idx_ptr, sym.ipc_topk_w_ptr,
            x_fp8.shape[0], H, TOPK, float(m3._DECODE_SWAR112_INV_SCALE), stream_ptr,
        ) == 0

    def do_stage1(n_tok):
        assert push(_Dim3(60, 1, 1), _Dim3(896, 1, 1), s1_smem, stream_ptr) == 0
        s1(n_tok, sym_buf, l1_sf.data_ptr(), l1_acts_sf, l2_acts, l2_acts_sf,
            l1_sf_se, l1_sf_sn, l1_sf_sk, H // 128, 1, I // 128, 1,
            tme_l1_acts, tme_l1_w, CLAMP_VAL, 1.0 / 64.0)

    def do_stage2(n_tok, out_ptr):
        assert push(_Dim3(60, 1, 1), _Dim3(896, 1, 1), s2_smem, stream_ptr) == 0
        s2(sym_buf, l2_sf.data_ptr(), out_ptr, n_tok, l2_acts_sf,
            l2_sf_se, l2_sf_sn, l2_sf_sk, I // 128, 1, tme_l2_acts, tme_l2_w)

    # ---- inputs (T=4) ----
    gen = torch.Generator(device="cpu").manual_seed(999)
    x_bf = torch.randn((4, H), generator=gen, dtype=torch.float32).to(torch.bfloat16).to(DEV)
    x_fp8, x_sf = quant_act_gk32(x_bf)
    idx = torch.randint(0, E, (4, TOPK), generator=gen, dtype=torch.int64).to(DEV)
    tw = (torch.rand((4, TOPK), generator=gen, dtype=torch.float32) * 0.5 + 0.1).to(DEV)
    sym.x[:4].copy_(x_fp8); sym.x_sf[:4].copy_(x_sf)
    sym.topk_idx[:4].copy_(idx); sym.topk_weights[:4].copy_(tw)

    spans = [
        ("workspace", base, offsets[0]),
        ("pools+l2sf+comb", base + offsets[4], total - offsets[4]),
    ]

    def snapshot():
        snaps = []
        for name, ptr, n in spans:
            host = torch.empty(n, dtype=torch.uint8)
            rc = lib.musaMemcpy(host.data_ptr(), ptr, n, MUSA_MEMCPY_D2H)
            assert rc == 0, rc
            snaps.append((name, host))
        return snaps

    def memset_all():
        for _, ptr, n in spans:
            assert lib.musaMemset(ptr, 0, n) == 0

    # ---- Path A: .so decode ----
    out_a = torch.empty((4, H), dtype=torch.bfloat16, device=DEV)
    assert m3.mxfp4_mega_moe_decode(out_a, l1_q, l1_sf, l2_q, l2_sf, sym, activation_clamp=CLAMP_VAL)
    torch.musa.synchronize(DEV)
    snap_a = snapshot()
    print("[A] .so decode done", flush=True)

    # ---- Path B: manual prepare + stage1 ----
    memset_all()
    do_prepare(x_fp8, x_sf, idx, tw)
    torch.musa.synchronize(DEV)
    do_stage1(4)
    torch.musa.synchronize(DEV)
    snap_b = snapshot()
    print("[B] manual prepare+stage1 done", flush=True)

    for (name_a, ha), (name_b, hb) in zip(snap_a, snap_b):
        diff = (ha != hb)
        ndiff = int(diff.sum())
        first = int(diff.nonzero()[0]) if ndiff else -1
        print(f"[DIFF] {name_a}: nbytes={ha.numel()} ndiff={ndiff} first_off={first}", flush=True)
        if ndiff:
            lo = max(0, first - 8)
            print(f"       A[{lo}:{first + 16}] = {ha[lo:first + 16].tolist()}", flush=True)
            print(f"       B[{lo}:{first + 16}] = {hb[lo:first + 16].tolist()}", flush=True)

    # ---- Path C: manual stage2 after manual stage1 ----
    out_b = torch.zeros((4, H), dtype=torch.bfloat16, device=DEV)
    try:
        do_stage2(4, out_b.data_ptr())
        torch.musa.synchronize(DEV)
        print("[C] manual stage2 ok", flush=True)
    except RuntimeError as e:
        print(f"[C] manual stage2 FAILED: {e}", flush=True)

    # ---- Path D: manual stage2 after .so decode (control) ----
    memset_all()
    do_prepare(x_fp8, x_sf, idx, tw)
    torch.musa.synchronize(DEV)
    do_stage1(4)
    torch.musa.synchronize(DEV)
    snap_d = snapshot()
    out_d = torch.zeros((4, H), dtype=torch.bfloat16, device=DEV)
    try:
        do_stage2(4, out_d.data_ptr())
        torch.musa.synchronize(DEV)
        print("[D] repeat of B+C ok", flush=True)
    except RuntimeError as e:
        print(f"[D] repeat FAILED: {e}", flush=True)
    for (name_a, ha), (name_d, hd) in zip(snap_a, snap_d):
        print(f"[DIFF2] {name_a}: ndiff={int((ha != hd).sum())}", flush=True)

    sym.destroy()


if __name__ == "__main__":
    main()