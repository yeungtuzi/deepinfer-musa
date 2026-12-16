"""Unit test for the fused fp8 wv ein sum (R14-A2): GEMV accumulator vs an fp32 reference and
the full wrapper output. Covers T=1 (decode BS=1) and T=4 (decode BS=4). Single GPU.

Reference: dequant the activation with the packed per-32 ue8m0 context scale and the weight with
the per-32x32 fp32 block scale, then einsum in fp32. The fused GEMV must match it (cos); the
wrapper re-quantizes to fp8 via the production ``transpose01_cast_fp8_ue8m0_musa``.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

if not hasattr(torch, "musa") or not torch.musa.is_available():
    pytest.skip("MUSA device required", allow_module_level=True)

from deepinfer.musa_ops.kernels import wv_fused_einsum_musa as wfe  # noqa: E402

G, D, R = 8, 1024, 4096
SFD, SFR = D // 32, R // 32  # 32, 128
CSFJ = R // 32 // 4  # 32 packed int32 per (t, g)


def _make_inputs(T: int, *, seed: int, device: torch.device):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # weight: fp8 e4m3 [G, D, R] + per-32x32 fp32 block scale (ue8m0 codes -> 2^k)
    wq = (torch.randn(G, D, R, generator=gen) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn).to(device)
    wcode = torch.randint(111, 128, (G, SFD, SFR), generator=gen, dtype=torch.int64).to(device)
    wsf = torch.exp2((wcode - 127).to(torch.float32))  # [G, SFD, SFR] fp32
    # activation: fp8 e4m3 [T, G, R] + packed per-32 context scale (4 ue8m0 codes per int32)
    aq = (torch.randn(T, G, R, generator=gen) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn).to(device)
    acode = torch.randint(111, 128, (T, G, R // 32), generator=gen, dtype=torch.int64).to(device)
    b = acode.reshape(T, G, CSFJ, 4)
    csf = (b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)).to(torch.int32).to(device)
    return wq, wsf, aq, csf, acode


def _fp32_ref(wq, wsf, aq, acode):
    asf = torch.exp2((acode - 127).to(torch.float32)).repeat_interleave(32, dim=2)  # [T,G,R]
    wsf_rep = wsf.repeat_interleave(32, dim=1).repeat_interleave(32, dim=2)  # [G,D,R]
    a_deq = aq.to(torch.float32) * asf
    w_deq = wq.to(torch.float32) * wsf_rep
    return torch.einsum("tgr,gdr->tgd", a_deq, w_deq)  # [T,G,D]


@pytest.mark.parametrize("T", [1, 4])
def test_wv_gemm_acc_matches_fp32_ref(T):
    device = torch.device("musa", torch.musa.current_device())
    wq, wsf, aq, csf, acode = _make_inputs(T, seed=1234 + T, device=device)
    ref = _fp32_ref(wq, wsf, aq, acode)

    acc = wfe.wv_gemm_acc(aq, csf, wq, wsf)
    assert acc.shape == (T, G, D) and acc.dtype == torch.float32
    cos = torch.nn.functional.cosine_similarity(acc.flatten(), ref.flatten(), dim=0).item()
    rel = ((acc - ref).norm() / ref.norm()).item()
    assert cos > 0.9999, f"T={T}: cos={cos}"
    assert rel < 1e-5, f"T={T}: relL2={rel}"


@pytest.mark.parametrize("T", [1, 4])
def test_wv_fp8_einsum_fused_wrapper(T):
    device = torch.device("musa", torch.musa.current_device())
    wq, wsf, aq, csf, acode = _make_inputs(T, seed=77 + T, device=device)
    ref = _fp32_ref(wq, wsf, aq, acode)

    out_q = torch.empty((T, G, D), dtype=torch.float8_e4m3fn, device=device)
    out_sf = torch.empty((T, D * G // 32 // 4), dtype=torch.int32, device=device)
    ok = wfe.wv_fp8_einsum_fused(aq, csf, wq, wsf, out_q, out_sf)
    assert ok, "transpose01_cast reuse failed"
    assert out_q.shape == (T, G, D) and out_q.dtype == torch.float8_e4m3fn
    assert torch.isfinite(out_q.to(torch.float32)).all()

    # reconstruct: dequant out_q by unpacking out_sf (scale index = g*32 + d//32, little-endian)
    sfi = out_sf.to(torch.int64)  # [T, 64]
    codes = torch.stack([sfi & 0xFF, (sfi >> 8) & 0xFF, (sfi >> 16) & 0xFF, (sfi >> 24) & 0xFF],
                        dim=-1).reshape(T, G, SFD)  # [T, G, 32]
    scale = torch.exp2((codes - 127).to(torch.float32)).repeat_interleave(32, dim=2)  # [T,G,D]
    out_deq = out_q.to(torch.float32) * scale
    cos = torch.nn.functional.cosine_similarity(out_deq.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999, f"T={T}: wrapper cos={cos}"


# ---- A2.3 pure-fp8 tensor-core folded path ----
@pytest.mark.parametrize("T", [1, 4])
def test_wv_tc_folded_matches_fp32_ref(T):
    device = torch.device("musa", torch.musa.current_device())
    wq, wsf, aq, csf, acode = _make_inputs(T, seed=321 + T, device=device)
    ref = _fp32_ref(wq, wsf, aq, acode)

    wf = wfe.fold_wv_weight(wq, wsf)
    af = wfe.fold_context_a(aq, csf)
    assert wf.shape == wq.shape and wf.dtype == torch.float8_e4m3fn
    assert af.shape == aq.shape and af.dtype == torch.float8_e4m3fn

    out_q = torch.empty((T, G, D), dtype=torch.float8_e4m3fn, device=device)
    out_sf = torch.empty((T, D * G // 32 // 4), dtype=torch.int32, device=device)
    ok = wfe.wv_fp8_einsum_tc_folded(aq, csf, wf, out_q, out_sf)
    assert ok, "transpose01_cast reuse failed"

    sfi = out_sf.to(torch.int64)
    codes = torch.stack([sfi & 0xFF, (sfi >> 8) & 0xFF, (sfi >> 16) & 0xFF, (sfi >> 24) & 0xFF],
                        dim=-1).reshape(T, G, SFD)
    scale = torch.exp2((codes - 127).to(torch.float32)).repeat_interleave(32, dim=2)
    out_deq = out_q.to(torch.float32) * scale
    cos = torch.nn.functional.cosine_similarity(out_deq.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999, f"T={T}: tc-folded cos={cos}"
