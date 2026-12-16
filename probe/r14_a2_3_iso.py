import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, triton
import triton.language as tl
DEV = torch.device("musa", 0); torch.musa.set_device(0)
G, D, R = 8, 1024, 4096
torch.manual_seed(0)

@triton.jit
def _dot_kern(a_ptr, b_ptr, c_ptr, TFS: tl.constexpr, D_: tl.constexpr, R_: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MASK: tl.constexpr):
    g = tl.program_id(0); pm = tl.program_id(1); pn = tl.program_id(2)
    om = pm*BM + tl.arange(0, BM); on = pn*BN + tl.arange(0, BN); ok = tl.arange(0, BK)
    if MASK:
        mm = om < TFS
    else:
        mm = om < BM   # padded rows are actually valid (T padded to BM)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, R_ // BK):
        kk = kb*BK + ok
        a = tl.load(a_ptr + g*TFS*R_ + om[:,None]*R_ + kk[None,:], mask=mm[:,None], other=0.0)
        b = tl.load(b_ptr + g*D_*R_ + on[:,None]*R_ + kk[None,:])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(c_ptr + g*TFS*D_ + om[:,None]*D_ + on[None,:], acc, mask=mm[:,None])

def run(T, MASK, pad=False):
    TP = 64 if pad else T
    aq = (torch.randn(G, TP, R, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    bq = (torch.randn(G, D, R, device=DEV)*0.5).clamp(-3,3).to(torch.float8_e4m3fn)
    out = torch.zeros((G, TP, D), dtype=torch.float32, device=DEV)
    grid = (G, triton.cdiv(TP, 64), D//64)
    _dot_kern[grid](aq, bq, out, TP, D_=D, R_=R, BM=64, BN=64, BK=128, MASK=MASK, num_warps=4)
    torch.musa.synchronize()
    # ref on first T rows (orig aq may be padded with non-zero -> use TP)
    ref = torch.einsum("gtr,gdr->gtd", aq.to(torch.float32), bq.to(torch.float32))
    if pad:
        c = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), 0).item()
    else:
        c = torch.nn.functional.cosine_similarity(out[:, :T].flatten(), ref[:, :T].flatten(), 0).item()
    print(f"T={T} MASK={MASK} pad={pad}: cos={c:.4f}")

run(1, True); run(4, True); run(4, False, pad=True)
