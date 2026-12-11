"""Numerical & latency verification for HostEngramBuffer + engram_loader (T9b)."""
from __future__ import annotations
import logging, os, statistics, time
from pathlib import Path
import pytest, torch, torch.nn.functional as F

torch_musa = pytest.importorskip("torch_musa")
from deepinfer.musa_ops.engram_loader import DEFAULT_MODEL_DIR, load_engram_shards
from deepinfer.musa_ops.shims.engram_buffer import HostEngramBuffer, register, unpack_ue8m0_sf

def _make_synth(rows: int = 4096, hidden: int = 256, layers: int = 2, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    ws, sfs = [], []
    for _ in range(layers):
        raw = torch.randn((rows, hidden), generator=g, dtype=torch.float32).clamp(-240, 240).to(torch.float8_e4m3fn)
        exp = torch.randint(123, 131, (rows, hidden // 32), generator=g, dtype=torch.uint8)
        ws.append(raw)
        sfs.append(exp.view(torch.int32))
    return ws, sfs

def _dequant(w: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    s = unpack_ue8m0_sf(sf.cpu()).repeat_interleave(32, dim=-1)
    return w.cpu().to(torch.float32) * s

def test_register_and_api_contract():
    reg = {}
    assert register(reg) is HostEngramBuffer and reg["deep_ep.EngramBuffer"] is HostEngramBuffer
    gb, hb = HostEngramBuffer.get_storage_size_hint(None, [4096, 4096], 256, 128, 24, torch.float8_e4m3fn, 2)
    assert gb == 128 * 24 * 264 and hb == 8192 * 264
    assert HostEngramBuffer.get_theoretical_config(None, 2, 128, 24) == (1, 1, False)
    ws, sfs = _make_synth(rows=64)
    buf = HostEngramBuffer(device="musa:0")
    buf.set_config([64, 64], 256, 16, 4, torch.float8_e4m3fn, 2)
    buf.write(ws, sfs)
    assert buf._warned_tma is False
    hooks = buf.fetch(torch.zeros((2, 4), dtype=torch.int32, device="musa:0"), use_tma_aligned_col_major_sf=True)
    assert len(hooks) == 2 and all(callable(hk) for hk in hooks)
    assert buf._warned_tma is True
    buf.destroy()

def test_gather_correctness_two_inputs_and_sentinel():
    ws, sfs = _make_synth(rows=4096)
    buf = HostEngramBuffer(device="musa:0")
    buf.set_config([4096, 4096], 256, 64, 64, torch.float8_e4m3fn, 2)
    buf.write(ws, sfs)
    assert all(w.device.type == "cpu" and w.is_pinned() for w in buf._weights)
    g = torch.Generator().manual_seed(7)
    h1 = torch.randint(0, 4096, (2, 64), generator=g, dtype=torch.int32).to("musa:0")
    h2 = torch.randint(0, 4096, (2, 64), generator=g, dtype=torch.int32).to("musa:0")
    outs, min_cos = [], 1.0
    for h in (h1, h2):
        hooks = buf.fetch(h, use_tma_aligned_col_major_sf=True)
        layer_outs = [hk() for hk in hooks]
        torch.musa.synchronize()
        for lid, (ew, esf) in enumerate(layer_outs):
            idx = h[lid].cpu().long()
            rw, rsf = ws[lid].view(torch.uint8)[idx].view(torch.float8_e4m3fn), sfs[lid][idx]
            assert ew.device.type == "musa" and esf.device.type == "musa"
            assert torch.equal(ew.cpu().view(torch.uint8), rw.view(torch.uint8))
            assert torch.equal(esf.cpu(), rsf)
            cos = F.cosine_similarity(_dequant(ew, esf).flatten(), _dequant(rw, rsf).flatten(), dim=0).item()
            assert cos >= 0.99999, f"cos={cos}"; min_cos = min(min_cos, cos)
        outs.append(layer_outs[0][0].cpu().view(torch.uint8))
    assert not torch.equal(outs[0], outs[1]), "Two distinct inputs must produce distinct outputs"
    print(f"\n[CORRECTNESS] bitwise_fp8=True bitwise_sf=True min_cos={min_cos:.8f}")
    h3 = torch.randint(0, 4096, (2, 4, 24), generator=g, dtype=torch.int32)
    h3[:, 2, :] = -1
    w3, sf3 = buf.fetch(h3.to("musa:0"))[0]()
    torch.musa.synchronize()
    assert w3.shape == (4, 24 * 256) and sf3.shape == (4, 24 * 2) and sf3.dtype == torch.int32
    assert torch.all(w3[2].cpu().view(torch.uint8) == 0)
    assert torch.equal(w3[0].cpu().view(torch.uint8), ws[0].view(torch.uint8)[h3[0, 0].long()].reshape(-1))
    buf.destroy()
    bw = [torch.randn((256, 256), dtype=torch.bfloat16) for _ in range(2)]
    b_buf = HostEngramBuffer(device="musa:0")
    b_buf.write(bw, None)
    bh = torch.randint(0, 256, (2, 16), dtype=torch.int32, device="musa:0")
    bo = b_buf.fetch(bh)[1]()
    torch.musa.synchronize()
    assert torch.equal(bo.cpu(), bw[1][bh[1].cpu().long()])
    b_buf.destroy()

def test_gather_latency_k_rows():
    ws, sfs = _make_synth(rows=4096)
    buf = HostEngramBuffer(device="musa:0")
    buf.set_config([4096, 4096], 256, 64, 64, torch.float8_e4m3fn, 2)
    buf.write(ws, sfs)
    rng = torch.Generator().manual_seed(99)
    iters = 100
    print("\nK | hook_med(us) | hook_p95(us) | fetch+hook_med(us) | PRB14(us)")
    for k in (8, 16, 32, 64):
        ha = torch.randint(0, 4096, (2, k), generator=rng, dtype=torch.int32).to("musa:0")
        hb = torch.randint(0, 4096, (2, k), generator=rng, dtype=torch.int32).to("musa:0")
        wa, sfa = buf.fetch(ha)[0](); wb, sfb = buf.fetch(hb)[0](); torch.musa.synchronize()
        assert torch.equal(wa.cpu().view(torch.uint8), ws[0].view(torch.uint8)[ha[0].cpu().long()])
        assert not torch.equal(wa.cpu().view(torch.uint8), wb.cpu().view(torch.uint8))
        pool = [torch.randint(0, 4096, (2, k), generator=rng, dtype=torch.int32).to("musa:0") for _ in range(iters)]
        hooks_pre = [buf.fetch(p)[0] for p in pool]
        for w in range(20):
            hooks_pre[w](); torch.musa.synchronize()
        t_hook, t_full = [], []
        for it in range(iters):
            t0 = time.perf_counter_ns(); hooks_pre[it](); torch.musa.synchronize()
            t_hook.append((time.perf_counter_ns() - t0) / 1e3)
        for it in range(iters):
            t0 = time.perf_counter_ns(); buf.fetch(pool[it])[0](); torch.musa.synchronize()
            t_full.append((time.perf_counter_ns() - t0) / 1e3)
        med_h, p95_h = statistics.median(t_hook), sorted(t_hook)[int(0.95 * iters)]
        med_f = statistics.median(t_full)
        print(f"K={k:2d} | {med_h:12.2f} | {p95_h:12.2f} | {med_f:18.2f} | 27.0-32.5")
        assert med_h < 500.0, f"hook median too slow: {med_h} us"
    buf.destroy()

def test_loader_dry_run():
    if not Path(DEFAULT_MODEL_DIR).exists():
        pytest.skip("Model directory not mounted")
    res = load_engram_shards(DEFAULT_MODEL_DIR, layers=(1, 14), world_size=8, rank=0, dry_run=True)
    assert res["layers"] == [1, 14] and 188.0 < res["full_gib"] < 190.5 and 23.0 < res["shard_gib"] < 24.5
