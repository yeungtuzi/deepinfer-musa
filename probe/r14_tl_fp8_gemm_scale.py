"""A-path probe: fold per-32 ue8m0 scales into fp8 operands, then tilelang fp8 GEMM (TME+WS).
Shape: A [M,K] fp8 + packed int32 sf [M, K//128]; B [N,K] fp8 + sf [N, K//128]; out bf16.
Compare against fp32 reference."""
import os, sys, time
import torch, tilelang
import tilelang.language as T
print("TILELANG", tilelang.__version__)
DEV = "musa:0"; torch.musa.set_device(0)


def unpack_scale(sf_i32, rows, cols):
    """sf [rows, cols//32//4] int32 -> fp32 [rows, cols//32] ue8m0 scales."""
    sfi = sf_i32.to(torch.int64)
    c = torch.stack([sfi & 0xFF, (sfi >> 8) & 0xFF, (sfi >> 16) & 0xFF, (sfi >> 24) & 0xFF], dim=-1)
    return torch.exp2((c.reshape(rows, cols // 32) - 127).to(torch.float32))


def fold(q, sf_i32):
    rows, cols = q.shape
    s = unpack_scale(sf_i32, rows, cols).repeat_interleave(32, dim=1)  # [rows, cols]
    return (q.to(torch.float32) * s).to(torch.float8_e4m3fn)


@tilelang.jit(target="musa",
              pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False})
def matmul(A, B, block_M, block_N, block_K, num_stages, threads):
    M, N, K = T.const("M N K")
    A: T.Tensor((M, K), "float8_e4m3fn")
    B: T.Tensor((N, K), "float8_e4m3fn")
    C = T.empty((M, N), "bfloat16")
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
        T.use_swizzle(panel_size=4, order="column")
        A_shared = T.alloc_shared((block_M, block_K), "float8_e4m3fn")
        B_shared = T.alloc_shared((block_N, block_K), "float8_e4m3fn")
        C_local = T.alloc_fragment((block_M, block_N), "float32")
        T.clear(C_local)
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
            T.copy(A[by * block_M, k * block_K], A_shared, prefer_instruction="tma")
            T.copy(B[bx * block_N, k * block_K], B_shared, prefer_instruction="tma")
            T.gemm(A_shared, B_shared, C_local, transpose_B=True, policy=T.GemmWarpPolicy.Square)
        T.copy(C_local, C[by * block_M, bx * block_N])
    return C


for (M, N, K) in ((1024, 5120, 5120), (4096, 5120, 5120), (8192, 5120, 5120)):
    k = matmul.compile(M=M, N=N, K=K, block_M=256, block_N=256, block_K=128,
                       num_stages=3, threads=512)
    torch.manual_seed(0)
    aq = (torch.randn(M, K, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
    bq = (torch.randn(N, K, device=DEV) * 0.5).clamp(-3, 3).to(torch.float8_e4m3fn)
    acode = torch.randint(112, 128, (M, K // 32), dtype=torch.int64, device=DEV)
    bcode = torch.randint(112, 128, (N, K // 32), dtype=torch.int64, device=DEV)
    def pack(c):
        r = c.reshape(c.shape[0], -1, 4)
        return (r[..., 0] | (r[..., 1] << 8) | (r[..., 2] << 16) | (r[..., 3] << 24)).to(torch.int32)
    asf, bsf = pack(acode), pack(bcode)
    af, bf = fold(aq, asf), fold(bq, bsf)
    out = k(af, bf); torch.musa.synchronize()
    # fp32 ref (exact): dequant a & b by scale then matmul
    asf_f = torch.exp2((acode - 127).to(torch.float32)).repeat_interleave(32, 1)
    bsf_f = torch.exp2((bcode - 127).to(torch.float32)).repeat_interleave(32, 1)
    ref = (aq.to(torch.float32) * asf_f) @ (bq.to(torch.float32) * bsf_f).t()
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), 0).item()
    rel = ((out.float() - ref).norm() / ref.norm()).item()
    for _ in range(3): k(af, bf)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(20): k(af, bf)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) * 1e3 / 20
    # also time the fold itself
    t0 = time.perf_counter()
    for _ in range(20): fold(aq, asf); fold(bq, bsf)
    torch.musa.synchronize()
    foldms = (time.perf_counter() - t0) * 1e3 / 20
    print(f"M={M} N={N} K={K}: gemm {ms:.4f} ms {2*M*N*K/(ms*1e-3)/1e12:.1f} TF  fold={foldms:.4f} ms  cos={cos:.6f} relL2={rel:.3e}")
