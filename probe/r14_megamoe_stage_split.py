"""R14-D3: single-GPU (world=1, E=48) MP31 MXFP4 MegaMoE offline microbenchmark.

For each T in {1, 2, 4, 8, 16, 32, 64, 128} measures:
  * total wall time of `mp31_mega_moe_musa.mxfp4_mega_moe_decode`
    (prepare_inputs + stage1 + stage2, Python-call granularity)
  * `mp31_mega_moe_prepare_inputs` kernel alone (same ctypes ABI as the wrapper)
  * effective HBM bandwidth = distinct_active_experts * 16.875 MiB / t

Stage1/stage2 split via `__device_stub__` symbols was attempted twice (R14-D3a/b)
and aborted: stage2 launched through the stub faults with `misaligned address`
whenever it follows a manual stage1 (stage2-alone after the .so decode passes);
root cause not isolated within the 30-min budget. The sweep therefore reports
the full-call timing only.

Also prints the statically computed kStage1SmemBytes / kStage2SmemBytes
(formulas mirrored from deepinfer/musa_ops/csrc/mp31_mega_moe.mu).

Read-only probe: modifies nothing under deepinfer/ or tests/.
Run inside container deepinfer-musa:
  source /h/deepinfer-musa/scripts/env_musa.sh
  MUSA_VISIBLE_DEVICES=0 /h/deepinfer-musa/.venv/bin/python probe/r14_megamoe_stage_split.py
"""
from __future__ import annotations

import ctypes
import os
import sys
import time

import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from deepinfer.musa_ops.kernels import mp31_mega_moe_musa as m3  # noqa: E402

E, H, I, TOPK = 48, 5120, 2304, 6
CLAMP_VAL = 10.0
TS = [1, 2, 4, 8, 16, 32, 64, 128]
ITERS = {1: 300, 2: 300, 4: 300, 8: 200, 16: 200, 32: 150, 64: 100, 128: 60}

# ---- constants mirrored from mp31_mega_moe.mu / mp31_mxfp4_swar112_smem.hpp ----
K_STAGE1_BLOCK_M, K_STAGE1_BLOCK_N, K_STAGE1_BLOCK_K = 32, 256, 128
K_STAGE1_NUM_STAGES = 3
K_STAGE1_NUM_DISPATCH_THREADS = 128
K_STAGE1_NUM_COMPUTE_THREADS = 768
K_STAGE2_NUM_THREADS = 896
K_SMEM_ALIGN = 4096
K_LUT_NUM_ENTRIES = 4864  # mp31_mxfp4_swar112_smem.hpp: 19*256 uint16 = 9728 B
K_DECODE_MAX_TOKENS_PER_RANK = 128
SMEM_LIMIT = 196608


def _align(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def smem_and_pool(num_experts: int, num_ranks: int):
    """Return (stage1_smem, stage2_smem, pool_tokens, padded_sf_tokens)."""
    epr = num_experts // num_ranks
    expert_cnt = _align(num_experts * 4, K_SMEM_ALIGN)
    pull = _align(H, K_SMEM_ALIGN) * (K_STAGE1_NUM_DISPATCH_THREADS // 32)
    compute = (
        K_STAGE1_NUM_STAGES * K_STAGE1_BLOCK_M * K_STAGE1_BLOCK_K
        + K_STAGE1_NUM_STAGES * K_STAGE1_BLOCK_N * K_STAGE1_BLOCK_K
        + 256
        + 2 * 16384
        + K_LUT_NUM_ENTRIES * 2
    )
    s1 = expert_cnt + pull + compute + 2048
    s2 = (
        K_STAGE1_NUM_STAGES * K_STAGE1_BLOCK_M * K_STAGE1_BLOCK_K
        + K_STAGE1_NUM_STAGES * K_STAGE1_BLOCK_N * K_STAGE1_BLOCK_K
        + K_STAGE1_BLOCK_M * K_STAGE1_BLOCK_N * 2
        + 256
        + 2 * 16384
        + K_LUT_NUM_ENTRIES * 2
        + 4096
    )
    recv = num_ranks * K_DECODE_MAX_TOKENS_PER_RANK
    max_ept = min(TOPK, epr)
    pool = _align(recv * max_ept + epr * (K_STAGE1_BLOCK_M - 1), K_STAGE1_BLOCK_M)
    padded_sf = (pool // K_STAGE1_BLOCK_M) * _align(K_STAGE1_BLOCK_M, 128)
    return s1, s2, pool, padded_sf


# ---- weight/act helpers (copied from tests/musa/test_mp31_mega_moe.py) ----

def make_mxfp4_weight(e: int, n: int, k: int, seed: int, device: torch.device):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    nib_lo = torch.randint(0, 16, (e, n, k // 2), generator=gen, dtype=torch.int64)
    nib_hi = torch.randint(0, 16, (e, n, k // 2), generator=gen, dtype=torch.int64)
    packed = ((nib_hi << 4) | nib_lo).to(torch.uint8).to(device).contiguous()
    sf_u8 = torch.randint(110, 128, (e, n, k // 32), generator=gen, dtype=torch.int64).to(torch.uint8)
    sf_i32 = sf_u8.view(torch.int32).contiguous()
    # TMA col-major layout, identical to the unit test
    sf_i32 = sf_i32.transpose(-1, -2).contiguous().transpose(-1, -2).to(device)
    return packed, sf_i32


def quant_act_gk32(x_bf16: torch.Tensor):
    t, h = x_bf16.shape
    blk = x_bf16.float().reshape(t, h // 32, 32)
    amax = blk.abs().amax(dim=-1).clamp_min(1e-6)
    raw_sf = amax / 448.0
    exp_u8 = torch.ceil(torch.log2(raw_sf)).clamp(-126, 127).to(torch.int32) + 127
    pow2 = torch.pow(2.0, exp_u8.to(torch.float32) - 127.0)
    q = (blk / pow2.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(t, h)
    sf_i32 = exp_u8.to(torch.uint8).view(torch.int32).contiguous()
    return q.contiguous(), sf_i32


def time_us(fn, iters: int, warmup: int, dev: torch.device) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize(dev)
    return (time.perf_counter() - t0) * 1e6 / iters


def main() -> None:
    dev = torch.device("musa:0")
    torch.musa.set_device(0)
    try:
        dev_name = torch.musa.get_device_name(0)
    except Exception:
        dev_name = torch.musa.get_device_properties(0).name
    print(f"torch={torch.__version__} device={dev_name}", flush=True)

    s1_smem, s2_smem, pool, padded_sf = smem_and_pool(E, 1)
    print(
        f"[SMEM] stage1={s1_smem} B (limit {SMEM_LIMIT}, headroom {SMEM_LIMIT - s1_smem}); "
        f"stage2={s2_smem} B (headroom {SMEM_LIMIT - s2_smem}); "
        f"pool_tokens={pool} padded_sf={padded_sf}",
        flush=True,
    )

    sym = m3.MusaMegaMoESymmBuffer(None, E, 128, TOPK, H, I, device=dev)
    l1_q, l1_sf = make_mxfp4_weight(E, I * 2, H, seed=101, device=dev)
    l2_q, l2_sf = make_mxfp4_weight(E, H, I, seed=202, device=dev)
    lib = m3._load_lib()
    stream_ptr = m3._stream_ptr(dev)

    def do_prepare(x_fp8, x_sf, idx, tw):
        rc = lib.mp31_mega_moe_prepare_inputs(
            x_fp8.data_ptr(), x_sf.data_ptr(), int(x_sf.stride(0)), int(x_sf.stride(1)), 1,
            idx.data_ptr(), tw.data_ptr(),
            sym.ipc_x_ptr, sym.ipc_x_sf_ptr, sym.ipc_topk_idx_ptr, sym.ipc_topk_w_ptr,
            x_fp8.shape[0], H, TOPK, float(m3._DECODE_SWAR112_INV_SCALE), stream_ptr,
        )
        assert rc == 0, rc

    EXPERT_BYTES = 16.875 * 1024 * 1024  # packed MXFP4 weights per expert (l1+l2)

    # one-time determinism check: two full decode calls bitwise equal
    gen = torch.Generator(device="cpu").manual_seed(999)
    x_bf = torch.randn((4, H), generator=gen, dtype=torch.float32).to(torch.bfloat16).to(dev)
    x_fp8, x_sf = quant_act_gk32(x_bf)
    idx = torch.randint(0, E, (4, TOPK), generator=gen, dtype=torch.int64).to(dev)
    tw = (torch.rand((4, TOPK), generator=gen, dtype=torch.float32) * 0.5 + 0.1).to(dev)
    sym.x[:4].copy_(x_fp8); sym.x_sf[:4].copy_(x_sf)
    sym.topk_idx[:4].copy_(idx); sym.topk_weights[:4].copy_(tw)
    out1 = torch.empty((4, H), dtype=torch.bfloat16, device=dev)
    out2 = torch.empty((4, H), dtype=torch.bfloat16, device=dev)
    assert m3.mxfp4_mega_moe_decode(out1, l1_q, l1_sf, l2_q, l2_sf, sym, activation_clamp=CLAMP_VAL)
    torch.musa.synchronize(dev)
    assert m3.mxfp4_mega_moe_decode(out2, l1_q, l1_sf, l2_q, l2_sf, sym, activation_clamp=CLAMP_VAL)
    torch.musa.synchronize(dev)
    print(f"[SANITY] decode deterministic (bitwise): {bool(torch.equal(out1, out2))}", flush=True)

    rows = []
    for t_n in TS:
        gen = torch.Generator(device="cpu").manual_seed(303 + t_n)
        x_bf = (torch.randn((t_n, H), generator=gen, dtype=torch.float32) * 1.5).to(torch.bfloat16).to(dev)
        x_fp8, x_sf = quant_act_gk32(x_bf)
        idx_cpu = torch.randint(0, E, (t_n, TOPK), generator=gen, dtype=torch.int64)
        if t_n >= 2:
            idx_cpu[-1, -1] = -1
        n_distinct = int(torch.unique(idx_cpu[idx_cpu >= 0]).numel())
        idx = idx_cpu.to(dev)
        tw = (torch.rand((t_n, TOPK), generator=gen, dtype=torch.float32) * 0.5 + 0.1).to(dev)
        sym.x[:t_n].copy_(x_fp8); sym.x_sf[:t_n].copy_(x_sf)
        sym.topk_idx[:t_n].copy_(idx); sym.topk_weights[:t_n].copy_(tw)
        out = torch.empty((t_n, H), dtype=torch.bfloat16, device=dev)
        it = ITERS[t_n]

        assert m3.mxfp4_mega_moe_decode(out, l1_q, l1_sf, l2_q, l2_sf, sym, activation_clamp=CLAMP_VAL)
        torch.musa.synchronize(dev)

        t_total = time_us(
            lambda: m3.mxfp4_mega_moe_decode(out, l1_q, l1_sf, l2_q, l2_sf, sym, activation_clamp=CLAMP_VAL),
            it, 10, dev)
        t_prep = time_us(lambda: do_prepare(x_fp8, x_sf, idx, tw), it, 10, dev)
        bw_gbs = n_distinct * EXPERT_BYTES / (t_total * 1e-6) / 1e9
        rows.append((t_n, n_distinct, t_total, t_total / t_n, t_prep, bw_gbs))
        print(f"T={t_n:3d} done (n_distinct={n_distinct}, total={t_total:.1f} us)", flush=True)

    print("\n| T | n_distinct | total_us | us/tok | prep_us | kernel_us | eff_GB/s |")
    print("|---|---|---|---|---|---|---|")
    for (t_n, nd, tt, tpk, tp, bw) in rows:
        print(f"| {t_n} | {nd} | {tt:.1f} | {tpk:.2f} | {tp:.1f} | {tt - tp:.1f} | {bw:.1f} |")

    sym.destroy()


if __name__ == "__main__":
    main()