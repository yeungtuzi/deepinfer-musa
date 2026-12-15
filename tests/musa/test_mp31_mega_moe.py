"""Unit & MUSA Graph test for native MP31 MXFP4 SWAR112 MegaMoE on a single GPU (num_ranks=1)."""
from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn.functional as F

if not hasattr(torch, "musa") or not torch.musa.is_available():
    pytest.skip("MUSA device required", allow_module_level=True)

from deepinfer.musa_ops.kernels import mp31_gemm_musa, mp31_mega_moe_musa  # noqa: E402


_FP4_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _make_mxfp4_weight(E: int, N: int, K: int, *, seed: int, device: torch.device, tma_col_sf: bool = True):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    nib_lo = torch.randint(0, 16, (E, N, K // 2), generator=gen, dtype=torch.int64)
    nib_hi = torch.randint(0, 16, (E, N, K // 2), generator=gen, dtype=torch.int64)
    packed = ((nib_hi << 4) | nib_lo).to(torch.uint8).to(device)
    sf_u8 = torch.randint(110, 128, (E, N, K // 32), generator=gen, dtype=torch.int64).to(torch.uint8)
    sf_i32_rm = sf_u8.view(torch.int32).contiguous()  # [E, N, K // 128]
    if tma_col_sf:
        sf_i32 = sf_i32_rm.transpose(-1, -2).contiguous().transpose(-1, -2).to(device)
    else:
        sf_i32 = sf_i32_rm.to(device)

    lut = torch.tensor(_FP4_LUT, dtype=torch.float32)
    nib_all = torch.stack([nib_lo, nib_hi], dim=-1).reshape(E, N, K)
    vals = lut[nib_all]
    scales = torch.pow(2.0, sf_u8.to(torch.float32) - 127.0).unsqueeze(-1).expand(E, N, K // 32, 32).reshape(E, N, K)
    ref_w = (vals * scales).to(device)
    return packed, sf_i32, ref_w


def _quant_act_gk32(x_bf16: torch.Tensor):
    T, H = x_bf16.shape
    blk = x_bf16.float().reshape(T, H // 32, 32)
    amax = blk.abs().amax(dim=-1).clamp_min(1e-6)
    raw_sf = amax / 448.0
    exp_u8 = torch.ceil(torch.log2(raw_sf)).clamp(-126, 127).to(torch.int32) + 127
    pow2 = torch.pow(2.0, exp_u8.to(torch.float32) - 127.0)
    q = (blk / pow2.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(T, H)
    sf_i32 = exp_u8.to(torch.uint8).view(torch.int32).contiguous()
    deq = (q.float().reshape(T, H // 32, 32) * pow2.unsqueeze(-1)).reshape(T, H)
    return q.contiguous(), sf_i32, deq


def _ref_moe(x_deq: torch.Tensor, l1_ref: torch.Tensor, l2_ref: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor, clamp_val: float | None):
    T, H = x_deq.shape
    I = l2_ref.shape[-1]
    out = torch.zeros((T, H), dtype=torch.float32, device=x_deq.device)
    for t in range(T):
        for s in range(topk_idx.shape[1]):
            e = int(topk_idx[t, s].item())
            if e < 0:
                continue
            gu = x_deq[t] @ l1_ref[e].t()
            gate, up = gu[:I], gu[I:]
            if clamp_val is not None:
                gate = gate.clamp(max=clamp_val)
                up = up.clamp(min=-clamp_val, max=clamp_val)
            act = F.silu(gate) * up
            dn = act @ l2_ref[e].t()
            out[t] += topk_w[t, s] * dn
    return out


@pytest.mark.parametrize("T", [1, 4, 8, 32])
def test_mp31_mega_moe_single_gpu_accuracy(T: int):
    assert mp31_mega_moe_musa.is_available()
    dev = torch.device("musa:0")
    E, H, I, K_top = 48, 5120, 2304, 6
    sym = mp31_mega_moe_musa.MusaMegaMoESymmBuffer(
        None, E, 128, K_top, H, I, device=dev
    )
    try:
        l1_q, l1_sf, l1_ref = _make_mxfp4_weight(E, I * 2, H, seed=101 + T, device=dev)
        l2_q, l2_sf, l2_ref = _make_mxfp4_weight(E, H, I, seed=202 + T, device=dev)
        gen = torch.Generator(device="cpu").manual_seed(303 + T)
        # Include large activations so SwiGLU clamp=10.0 is exercised
        x_bf16 = (torch.randn((T, H), generator=gen, dtype=torch.float32) * 1.5).to(torch.bfloat16).to(dev)
        x_fp8, x_sf, x_deq = _quant_act_gk32(x_bf16)
        topk_idx = torch.randint(0, E, (T, K_top), generator=gen, dtype=torch.int64).to(dev)
        if T >= 2:
            topk_idx[-1, -1] = -1  # exercise masked invalid expert slot
        topk_w = (torch.rand((T, K_top), generator=gen, dtype=torch.float32) * 0.5 + 0.1).to(dev)

        sym.x[:T].copy_(x_fp8)
        sym.x_sf[:T].copy_(x_sf)
        sym.topk_idx[:T].copy_(topk_idx)
        sym.topk_weights[:T].copy_(topk_w)

        out = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        ok = mp31_mega_moe_musa.mxfp4_mega_moe_decode(
            out, l1_q, l1_sf, l2_q, l2_sf, sym, activation_clamp=10.0
        )
        assert ok
        torch.musa.synchronize()

        ref = _ref_moe(x_deq, l1_ref, l2_ref, topk_idx, topk_w, clamp_val=10.0)
        out_f = out.float()
        assert torch.isfinite(out_f).all()
        cos = float(F.cosine_similarity(out_f.reshape(-1), ref.reshape(-1), dim=0).item())
        assert cos >= 0.999, f"T={T}: cos={cos:.6f}"
    finally:
        sym.destroy()


def test_mp31_mega_moe_single_gpu_graph_capture_and_replay():
    dev = torch.device("musa:0")
    E, H, I, K_top, T = 48, 5120, 2304, 6, 4
    sym = mp31_mega_moe_musa.MusaMegaMoESymmBuffer(
        None, E, 128, K_top, H, I, device=dev
    )
    try:
        l1_q, l1_sf, _ = _make_mxfp4_weight(E, I * 2, H, seed=501, device=dev)
        l2_q, l2_sf, _ = _make_mxfp4_weight(E, H, I, seed=602, device=dev)
        gen = torch.Generator(device="cpu").manual_seed(703)
        x_bf16 = torch.randn((T, H), generator=gen, dtype=torch.bfloat16).to(dev)
        x_fp8, x_sf, _ = _quant_act_gk32(x_bf16)
        topk_idx = torch.randint(0, E, (T, K_top), generator=gen, dtype=torch.int64).to(dev)
        topk_w = torch.rand((T, K_top), generator=gen, dtype=torch.float32).to(dev)

        sym.x[:T].copy_(x_fp8)
        sym.x_sf[:T].copy_(x_sf)
        sym.topk_idx[:T].copy_(topk_idx)
        sym.topk_weights[:T].copy_(topk_w)

        out_eager = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        out_graph = torch.empty((T, H), dtype=torch.bfloat16, device=dev)

        # Warmup (populates SWAR112 cache before capture)
        assert mp31_mega_moe_musa.mxfp4_mega_moe_decode(
            out_eager, l1_q, l1_sf, l2_q, l2_sf, sym, activation_clamp=10.0
        )
        torch.musa.synchronize()

        from deepinfer.musa_ops import torch_cuda_bridge

        torch_cuda_bridge.install()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            assert mp31_mega_moe_musa.mxfp4_mega_moe_decode(
                out_graph, l1_q, l1_sf, l2_q, l2_sf, sym, activation_clamp=10.0
            )
        torch.musa.synchronize()

        for _ in range(10):
            out_graph.zero_()
            g.replay()
        torch.musa.synchronize()
        assert torch.allclose(out_graph, out_eager, atol=0.0, rtol=0.0)
    finally:
        sym.destroy()
