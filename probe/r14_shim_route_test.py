import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deepinfer.musa_ops.shims import deep_gemm_shim as dg
from deepinfer.musa_ops.kernels import fp8_gemm_tilelang_musa as tlge
DEV = torch.device("musa", 0); torch.musa.set_device(0)

# instrumented: check what fp8_gemm_tilelang sees
orig = tlge.fp8_gemm_nt_tilelang
def wrapped(a, b, d, c=None):
    r = orig(a, b, d, c)
    print(f"  tlge called: a={a[0].shape if isinstance(a,tuple) else a.shape} b={b[0].shape if isinstance(b,tuple) else b.shape} d={tuple(d.shape)} c={None if c is None else c.dtype} -> {r}")
    return r
tlge.fp8_gemm_nt_tilelang = wrapped

for (M, N, K) in ((256, 1024, 2304), (256, 5120, 5120), (16, 1024, 4096)):
    torch.manual_seed(0)
    aq = (torch.randn(M, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    bq = (torch.randn(N, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    ac = torch.randint(112, 128, (M, K//32), dtype=torch.int64, device=DEV)
    bc = torch.randint(112, 128, (N, K//32), dtype=torch.int64, device=DEV)
    pk = lambda c: (lambda r: (r[...,0]|(r[...,1]<<8)|(r[...,2]<<16)|(r[...,3]<<24)).to(torch.int32))(c.reshape(c.shape[0],-1,4))
    asf, bsf = pk(ac), pk(bc)
    d = torch.zeros((M, N), dtype=torch.bfloat16, device=DEV)
    print(f"M={M} N={N} K={K}:")
    dg.fp8_fp4_gemm_nt((aq, asf), (bq, bsf), d, None, recipe=(1,1,32))
    torch.musa.synchronize()
    asf_f = torch.exp2((ac-127).to(torch.float32)).repeat_interleave(32, 1)
    bsf_f = torch.exp2((bc-127).to(torch.float32)).repeat_interleave(32, 1)
    ref = (aq.float()*asf_f) @ (bq.float()*bsf_f).t()
    cos = torch.nn.functional.cosine_similarity(d.float().flatten(), ref.flatten(), 0).item()
    print(f"  cos={cos:.5f}")
