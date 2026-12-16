import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deepinfer.musa_ops.kernels import fp8_gemm_tilelang_musa as tlge
DEV = torch.device("musa", 0); torch.musa.set_device(0)
# mimic e2e scale: per_token_cast with use_packed_ue8m0=True, use_tma_aligned_col_major_sf=True
from deepinfer.musa_ops.shims import tile_kernels_shim as tks
import inspect
try:
    from deepinfer.model_executor.layers.linear import get_fp8_cast_params
    print("params:", get_fp8_cast_params())
except Exception as e:
    print("no params:", e)
# build a scale with col-major strided layout: [M, K//128] with stride (1, M) (TMA aligned)
M, K = 16384, 5120
mrow = K // 128  # 40
x = torch.randint(0, 1 << 30, (M, mrow), dtype=torch.int32, device=DEV)
print("row-major stride", x.stride(), "contig", x.is_contiguous())
xm = x.t().contiguous().t()  # col-major
print("col-major stride", xm.stride(), "contig", xm.is_contiguous())
