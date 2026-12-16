import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deepinfer.musa_ops.kernels import fp8_gemm_tilelang_musa as tlge
DEV = torch.device("musa", 0); torch.musa.set_device(0)
for (M,N,K) in ((256, 1024, 2304), (256, 1280, 5120), (256, 4096, 1280)):
    torch.manual_seed(0)
    aq = (torch.randn(M, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    bq = (torch.randn(N, K, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    ac = torch.randint(112, 128, (M, K//32), dtype=torch.int64, device=DEV)
    bc = torch.randint(112, 128, (N, K//32), dtype=torch.int64, device=DEV)
    pk = lambda c: (lambda r: (r[...,0]|(r[...,1]<<8)|(r[...,2]<<16)|(r[...,3]<<24)).to(torch.int32))(c.reshape(c.shape[0],-1,4))
    asf, bsf = pk(ac), pk(bc)
    try:
        matmul = tlge._load_tilelang()
        cfg = dict(tlge._GEMM_CFG); cfg["block_M"] = min(cfg["block_M"], M)
        af = tlge.fold_sf_to_fp8(aq, asf, block_k=32 if K % 512 else 512) if K % 32 == 0 else None
        bf = tlge.fold_sf_to_fp8(bq, bsf, block_k=32 if K % 512 else 512)
        kern = matmul.compile(M=M, N=N, K=K, **cfg)
        out = kern(af, bf); torch.musa.synchronize()
        asf_f = torch.exp2((ac-127).to(torch.float32)).repeat_interleave(32,1)
        bsf_f = torch.exp2((bc-127).to(torch.float32)).repeat_interleave(32,1)
        ref = (aq.float()*asf_f) @ (bq.float()*bsf_f).t()
        cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), 0).item()
        print(f"M={M} N={N} K={K}: ok cos={cos:.5f}")
    except Exception as e:
        print(f"M={M} N={N} K={K}: EXC {type(e).__name__}: {str(e)[:200]}")
