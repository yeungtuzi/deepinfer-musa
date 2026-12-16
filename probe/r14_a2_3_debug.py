import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from deepinfer.musa_ops.kernels import wv_fused_einsum_musa as wfe
DEV = torch.device("musa", 0); torch.musa.set_device(0)
G, D, R = 8, 1024, 4096
torch.manual_seed(0)
T = 4
wq = (torch.randn(G, D, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
wsf = torch.exp2((torch.randint(112, 128, (G, D//32, R//32), dtype=torch.int32, device=DEV) - 127).to(torch.float32))
aq = (torch.randn(T, G, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
acode = torch.randint(112, 128, (T, G, R // 32), dtype=torch.int64, device=DEV)
b = acode.reshape(T, G, 128//4, 4)
csf = (b[...,0] | (b[...,1]<<8) | (b[...,2]<<16) | (b[...,3]<<24)).to(torch.int32)

af = wfe.fold_context_a(aq, csf)
# reference fold
asf = torch.exp2((acode - 127).to(torch.float32)).repeat_interleave(32, dim=2)
af_ref = (aq.to(torch.float32) * asf).to(torch.float8_e4m3fn)
print("fold_a cos:", torch.nn.functional.cosine_similarity(af.to(torch.float32).flatten(), af_ref.to(torch.float32).flatten(), 0).item())
print("af token means:", af.to(torch.float32).reshape(T, -1).abs().mean(1))

# now manual gemm using wfe's kernel via wv_fp8_einsum_tc_folded, compare per-token
wf = wfe.fold_wv_weight(wq, wsf)
out_q = torch.empty((T, G, D), dtype=torch.float8_e4m3fn, device=DEV)
out_sf = torch.empty((T, D*G//32//4), dtype=torch.int32, device=DEV)
wfe.wv_fp8_einsum_tc_folded(aq, csf, wf, out_q, out_sf)
# per-token cos vs each token's ref
w_deq = wq.to(torch.float32) * wsf.repeat_interleave(32,1).repeat_interleave(32,2)
ref_all = torch.einsum("tgr,gdr->tgd", aq.to(torch.float32)*asf, w_deq)
sfi = out_sf.to(torch.int64)
codes = torch.stack([sfi&0xFF, (sfi>>8)&0xFF, (sfi>>16)&0xFF, (sfi>>24)&0xFF], -1).reshape(T,G,D//32)
scale = torch.exp2((codes-127).to(torch.float32)).repeat_interleave(32, 2)
out_all = out_q.to(torch.float32)*scale
for t in range(T):
    c = torch.nn.functional.cosine_similarity(out_all[t].flatten(), ref_all[t].flatten(), 0).item()
    print(f"token {t} cos:", c)
# token 0 vs ref token others (shift?)
for t in range(T):
    c0 = torch.nn.functional.cosine_similarity(out_all[0].flatten(), ref_all[t].flatten(), 0).item()
    print(f"out0 vs ref{t}:", round(c0,4))
