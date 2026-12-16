import os, sys, traceback, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deepinfer.musa_ops.kernels import fp8_gemm_tilelang_musa as tlge
DEV = torch.device("musa", 0); torch.musa.set_device(0)

def mk(M, N, K):
    torch.manual_seed(0)
    aq = (torch.randn(M, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    bq = (torch.randn(N, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    ac = torch.randint(112, 128, (M, K//32), dtype=torch.int64, device=DEV)
    bc = torch.randint(112, 128, (N, K//32), dtype=torch.int64, device=DEV)
    pk = lambda c: (lambda r: (r[...,0]|(r[...,1]<<8)|(r[...,2]<<16)|(r[...,3]<<24)).to(torch.int32))(c.reshape(c.shape[0],-1,4))
    return aq, pk(ac), bq, pk(bc)

for (M,N,K) in ((16,512,512),(272,512,1024),(1024,1024,4096)):
    aq, asf, bq, bsf = mk(M, N, K)
    d = torch.zeros((M, N), dtype=torch.bfloat16, device=DEV)
    try:
        matmul = tlge._load_tilelang()
        af = tlge.fold_sf_to_fp8(aq, asf); bf = tlge.fold_sf_to_fp8(bq, bsf)
        kern = matmul.compile(M=M, N=N, K=K, **tlge._GEMM_CFG)
        out = kern(af, bf)
        torch.musa.synchronize()
        print(f"M={M} N={N} K={K}: out {tuple(out.shape)} {out.dtype} finite={torch.isfinite(out.float()).all().item()}")
    except Exception as e:
        print(f"M={M} N={N} K={K}: EXC {type(e).__name__}: {str(e)[:300]}")
