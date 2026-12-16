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
wf = wfe.fold_wv_weight(wq, wsf)
af = wfe.fold_context_a(aq, csf)
# run gemm kernel directly
acc = wfe._buf(("tc_acc", G, T, D), (G, T, D), torch.float32, DEV, zero=False)
grid = (G, (T + 63)//64, D // 64)
wfe._wv_tc_gemm_kernel[grid](af, wf, acc, T_=T, G_=G, D_=D, R_=R, BLOCK_M_=64, BLOCK_N_=64, BLOCK_K_=128, num_warps=4)
torch.musa.synchronize()
w_deq = wq.to(torch.float32) * wsf.repeat_interleave(32,1).repeat_interleave(32,2)
asf = torch.exp2((acode - 127).to(torch.float32)).repeat_interleave(32, 2)
ref = torch.einsum("tgr,gdr->gtd", aq.to(torch.float32)*asf, w_deq)  # [G,T,D]
for t in range(T):
    c = torch.nn.functional.cosine_similarity(acc[:,t].flatten(), ref[:,t].flatten(), 0).item()
    print(f"t={t} acc cos:", c)
print("acc shape", acc.shape)
# check acc tokens identical?
for t in range(1, T):
    print(f"acc[t={t}] vs acc[0] cos:", torch.nn.functional.cosine_similarity(acc[:,t].flatten(), acc[:,0].flatten(), 0).item())
