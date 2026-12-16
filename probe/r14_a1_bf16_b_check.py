"""R14-A1: verify fp8_einsum with bf16 b (pre-dequantized wv) is numerically equal and faster."""
import os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

def bench(fn, warmup=5, iters=25):
    for _ in range(warmup): fn()
    torch.musa.synchronize()
    ts=[]
    for _ in range(iters):
        t0=time.perf_counter(); fn(); torch.musa.synchronize(); ts.append((time.perf_counter()-t0)*1e3)
    return round(statistics.median(ts),4)

def main():
    dev = torch.device("musa",0)
    T, gh, r, d = 1, 8, 4096, 1024
    from deepinfer.musa_ops.shims import deep_gemm_shim as dgs
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mg
    torch.manual_seed(0)
    aq = torch.randn(T,gh,r,device=dev).clamp(-3,3).to(torch.float8_e4m3fn)
    asf = torch.randint(111,128,(T,gh,r//128),dtype=torch.int32,device=dev)
    bq = torch.randn(gh,d,r,device=dev).clamp(-3,3).to(torch.float8_e4m3fn)
    bsf = torch.randint(111,128,(gh,d//32,r//32),dtype=torch.uint8,device=dev)
    oq = torch.empty(T,gh,d,dtype=torch.float8_e4m3fn,device=dev)
    osf = torch.empty_strided((T,(gh*d)//128),(1,dgs.get_tma_aligned_size(T,4)),dtype=torch.int32,device=dev)
    oq2 = torch.empty_like(oq); osf2 = torch.empty_like(osf)
    # baseline fp8 path
    dgs.fp8_einsum("bhr,hdr->bhd",(aq,asf),(bq,bsf),(oq,osf),recipe=(1,1,32))
    torch.musa.synchronize()
    # bf16 b path
    bb = dgs._dequant((bq,bsf),1,32,torch.bfloat16)
    dgs.fp8_einsum("bhr,hdr->bhd",(aq,asf),bb,(oq2,osf2),recipe=(1,1,32))
    torch.musa.synchronize()
    same_q = bool((oq.view(torch.uint8)==oq2.view(torch.uint8)).all().item())
    same_s = bool((osf==osf2).all().item())
    print("bitwise same:", same_q, same_s)
    t_fp8 = bench(lambda: dgs.fp8_einsum("bhr,hdr->bhd",(aq,asf),(bq,bsf),(oq,osf),recipe=(1,1,32)))
    t_bf16 = bench(lambda: dgs.fp8_einsum("bhr,hdr->bhd",(aq,asf),bb,(oq2,osf2),recipe=(1,1,32)))
    print("fp8 b path ms:", t_fp8, " bf16 b path ms:", t_bf16, " saved/layer:", round(t_fp8-t_bf16,4))
    # cross-check against reference fp32
    ab = dgs._dequant((aq,asf),1,32,torch.float32); bbf = dgs._dequant((bq,bsf),1,32,torch.float32)
    ref = torch.einsum("bhr,hdr->bhd", ab, bbf)
    got = dgs._dequant((oq,osf),1,32,torch.float32)
    print("cos", float(torch.nn.functional.cosine_similarity(got.reshape(-1), ref.reshape(-1), dim=0)))
if __name__=="__main__": main()
