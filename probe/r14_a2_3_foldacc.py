"""R14-A2.3 pure-fp8 check: fold the per-32 ue8m0 scale into the fp8 operand itself
(a_folded = fp8(a * asf)), then a single fp8 tl.dot. Measure the accuracy loss vs the
exact fp32 accumulation of scaled fp8, for realistic scale distributions. This is the
'accept possible precision loss, compute entirely in fp8 domain' route."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

DEV = torch.device("musa", 0)
torch.musa.set_device(0)
G, D, R = 8, 1024, 4096


def dec(q):
    return q.to(torch.float32)


def main():
    torch.manual_seed(0)
    for tag, sd in (("narrow code[120,128]", 2), ("mid code[112,128]", 2), ("wide code[104,128]", 2)):
        lo = int(tag.split("[")[1].split(",")[0])
        hi = int(tag.split(",")[1].split("]")[0])
        for T in (1, 16, 128):
            wq = (torch.randn(G, D, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
            wsf = torch.exp2((torch.randint(lo, hi, (G, D // 32, R // 32), dtype=torch.int32, device=DEV) - 127).to(torch.float32))
            aq = (torch.randn(G, T, R, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
            asf = torch.exp2((torch.randint(lo, hi, (G, T, R // 32), dtype=torch.int32, device=DEV) - 127).to(torch.float32))

            # exact: scale in fp32, accumulate fp32
            a_deq = aq.to(torch.float32) * asf.repeat_interleave(32, dim=2)
            w_deq = wq.to(torch.float32) * wsf.repeat_interleave(32, 1).repeat_interleave(32, 2)
            exact = torch.einsum("gtr,gdr->gtd", a_deq, w_deq)

            # pure-fp8: fold scale into fp8 operand, then fp32 accumulate (what tl.dot gives)
            a_fp8 = (aq.to(torch.float32) * asf.repeat_interleave(32, dim=2)).to(torch.float8_e4m3fn)
            w_fp8 = (wq.to(torch.float32) * wsf.repeat_interleave(32, 1).repeat_interleave(32, 2)).to(torch.float8_e4m3fn)
            approx = torch.einsum("gtr,gdr->gtd", a_fp8.to(torch.float32), w_fp8.to(torch.float32))

            cos = torch.nn.functional.cosine_similarity(approx.flatten(), exact.flatten(), dim=0).item()
            rel = ((approx - exact).norm() / exact.norm()).item()
            # check if either folded operand saturated (abs > 448 clipped)
            sat_a = (a_deq.abs() > 448).float().mean().item()
            sat_w = (w_deq.abs() > 448).float().mean().item()
            print(f"{tag:<26} T={T:>3}: cos={cos:.5f} relL2={rel:.3e} satA={sat_a:.3f} satW={sat_w:.3f}")


if __name__ == "__main__":
    main()
