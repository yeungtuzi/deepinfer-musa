import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, triton
import triton.language as tl
from deepinfer.musa_ops.kernels import wv_fused_einsum_musa as wfe
DEV = torch.device("musa", 0); torch.musa.set_device(0)
G, D, R = 8, 1024, 4096
torch.manual_seed(0)

@triton.jit
def _dot_kern(a_ptr, b_ptr, c_ptr, TFS: tl.constexpr, D_: tl.constexpr, R_: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    g = tl.program_id(0); pm = tl.program_id(1); pn = tl.program_id(2)
    om = pm*BM + tl.arange(0, BM); on = pn*BN + tl.arange(0, BN); ok = tl.arange(0, BK)
    mm = om < TFS
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, R_ // BK):
        kk = kb*BK + ok
        a = tl.load(a_ptr + g*TFS*R_ + om[:,None]*R_ + kk[None,:], mask=mm[:,None], other=0.0)
        b = tl.load(b_ptr + g*D_*R_ + on[:,None]*R_ + kk[None,:])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(c_ptr + g*TFS*D_ + om[:,None]*D_ + on[None,:], acc, mask=mm[:,None])

def run(T, fold):
    wq = (torch.randn(G, D, R, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    wsf = torch.exp2((torch.randint(112,128,(G,D//32,R//32),dtype=torch.int32,device=DEV)-127).to(torch.float32))
    aq = (torch.randn(T,G,R,device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    acode = torch.randint(112,128,(T,G,R//32),dtype=torch.int64,device=DEV)
    b = acode.reshape(T,G,32,4)
    csf = (b[...,0]|(b[...,1]<<8)|(b[...,2]<<16)|(b[...,3]<<24)).to(torch.int32)
    a_in, w_in = (wfe.fold_context_a(aq, csf), wfe.fold_wv_weight(wq, wsf)) if fold else (aq, wq)
    out = torch.zeros((G,T,D), dtype=torch.float32, device=DEV)
    grid = (G, triton.cdiv(T,64), D//64)
    _dot_kern[grid](a_in, w_in, out, T, D_=D, R_=R, BM=64, BN=64, BK=128, num_warps=4)
    torch.musa.synchronize()
    # ref: exact fp32 dequant un-folded
    asf = torch.exp2((acode-127).to(torch.float32)).repeat_interleave(32, 2)
    w_deq = wq.to(torch.float32)*wsf.repeat_interleave(32,1).repeat_interleave(32,2)
    ref = torch.einsum("tgr,gdr->gtd", aq.to(torch.float32)*asf, w_deq)
    c = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), 0).item()
    print(f"T={T} fold={fold}: cos={c:.4f}")

run(4, False); run(4, True)
