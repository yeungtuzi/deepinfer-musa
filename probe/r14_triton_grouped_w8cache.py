"""A/B: SWAR grouped with/without cached w8 (all-experts dequant fp8), same process."""
import os, sys, time, statistics, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deepinfer.musa_ops.kernels import mxfp4_grouped_triton_musa as mg
DEV = torch.device("musa", 0); torch.musa.set_device(0)

def bench(fn, reps=10, iters=5):
    for _ in range(2): fn()
    torch.musa.synchronize(); ts=[]
    for _ in range(iters):
        t0=time.perf_counter()
        for _ in range(reps): fn()
        torch.musa.synchronize(); ts.append((time.perf_counter()-t0)*1e3/reps)
    return statistics.median(ts)

M, N, K, E = 1024, 5120, 5120, 48
A = (torch.randn(M, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
asf = torch.full((M, K//32), 120, dtype=torch.int32, device=DEV)
bq3 = torch.randint(0, 256, (E, N, K//2), dtype=torch.uint8, device=DEV)
bsf3 = torch.full((E, N, K//128), 0x78787878, dtype=torch.int32, device=DEV)
m_indices = torch.cumsum(torch.full((E,), M // E, dtype=torch.int32, device=DEV), 0).to(torch.int32)
d = torch.zeros((M, N), dtype=torch.bfloat16, device=DEV)
for mode in ("0", "1"):
    os.environ["DEEPINFER_MUSA_SWAR_W8_CACHE"] = mode
    ok = mg.m_grouped_fp8_mxfp4_swar_tc_graph_musa(A, asf, bq3, bsf3, m_indices, d)
    print(f"W8_CACHE={mode} ok={ok} time={bench(lambda: mg.m_grouped_fp8_mxfp4_swar_tc_graph_musa(A, asf, bq3, bsf3, m_indices, d)):.4f} ms cache={len(mg._W8_CACHE)}")
