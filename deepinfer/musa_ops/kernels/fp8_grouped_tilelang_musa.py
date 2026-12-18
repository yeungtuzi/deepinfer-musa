"""MUSA tilelang grouped FP8 GEMM (per-expert rows via psum) for large-aq_rows MoE prefill.

Preconditions (caller prepares):
* ``a8``   : fp8 e4m3 [M_pad, K], block-128 scale already folded in (``fold_bsc_into_fp8``);
* ``w8``   : fp8 e4m3 [E, N, K] dequantized MXFP4 weights (SWAR112, w_inv folded in a8);
* ``ps``   : int32 [E] prefix sums (row end per expert; row start = ps[e-1]);
* ``d``    : bf16 [M, N] output (M = real aq_rows, M_pad >= M, M_pad % 1024 == 0).

Kernel: 128x128x128 tiles, 3 stages, 256 threads, TMA loads (tilelang-musa 0.1.16),
masked store at each expert's tail (per-expert rows are not multiples of BM).
Measured: M=18432/E=48/N=K=5120 -> 3.52 ms (cos 1.0 vs bf16 reference), vs 7.45 ms general path.
"""

import os

import torch
import triton
import triton.language as tl

_K = None
_CACHE: dict[tuple, object] = {}


def _load():
    global _K
    if _K is not None:
        return _K
    import tilelang
    import tilelang.language as T

    @tilelang.jit(target="musa", pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False})
    def grouped(N, K, E, BM, BN, BK, stages, threads):
        M = T.symbolic("M")
        MP = T.symbolic("MP")

        @T.prim_func
        def main(A: T.Tensor((MP, K), "float8_e4m3fn"), W: T.Tensor((E, N, K), "float8_e4m3fn"),
                 PS: T.Tensor((E,), "int32"), C: T.Tensor((M, N), "bfloat16")):
            with T.Kernel(T.ceildiv(N, BN), E, threads=threads) as (bx, by):
                T.use_swizzle(panel_size=4, order="column")
                start = T.if_then_else(by == 0, 0, PS[by - 1])
                end = PS[by]
                A_shared = T.alloc_shared((BM, BK), "float8_e4m3fn")
                W_shared = T.alloc_shared((BN, BK), "float8_e4m3fn")
                C_local = T.alloc_fragment((BM, BN), "float32")
                for mi in T.serial(T.ceildiv(end - start, BM)):
                    m = start + mi * BM
                    T.clear(C_local)
                    for k in T.Pipelined(K // BK, num_stages=stages):
                        T.copy(A[m, k * BK], A_shared, prefer_instruction="tma")
                        T.copy(W[by, bx * BN, k * BK], W_shared, prefer_instruction="tma")
                        T.gemm(A_shared, W_shared, C_local, transpose_B=True, policy=T.GemmWarpPolicy.Square)
                    for i, j in T.Parallel(BM, BN):
                        if m + i < end:
                            C[m + i, bx * BN + j] = C_local[i, j]
        return main

    _K = grouped
    return grouped


def fp8_grouped_tilelang(a8: torch.Tensor, w8: torch.Tensor, ps: torch.Tensor, d: torch.Tensor,
                         E: int, N: int, K: int, bm: int = 256, bn: int = 128) -> bool:
    M = int(d.shape[0])
    if M <= 0 or int(a8.shape[0]) < M or int(a8.shape[1]) != K or K % 128 != 0 or N % bn != 0:
        return False
    if a8.dtype != torch.float8_e4m3fn or w8.dtype != torch.float8_e4m3fn or d.dtype != torch.bfloat16:
        return False
    if a8.device.type != "musa" or ps.dtype != torch.int32 or int(ps.shape[0]) != E:
        return False
    key = (N, K, E, bm, bn)
    kern = _CACHE.get(key)
    if kern is None:
        try:
            kern = _load().compile(N=N, K=K, E=E, BM=bm, BN=bn, BK=128, stages=3, threads=256)
        except Exception as exc:
            if os.environ.get("DEEPINFER_MUSA_TILELANG_GROUPED_STATS") == "1":
                print(f"[TL_GRP_FAIL] compile {key}: {type(exc).__name__}: {exc}", flush=True)
            return False
        _CACHE[key] = kern
    kern(a8, w8, ps, d)
    return True


@triton.jit
def _fold_bsc_kernel(a_ptr, sc_ptr, out_ptr, M, scale, K: tl.constexpr, BLOCK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    if pid_m >= M:
        return
    ok = pid_k * BLOCK + tl.arange(0, BLOCK)
    km = ok < K
    a = tl.load(a_ptr + pid_m * K + ok, mask=km, other=0.0)
    sc = tl.load(sc_ptr + pid_m * (K // 128) + ok // 128, mask=km, other=0.0)
    v = a.to(tl.float32) * sc * scale
    tl.store(out_ptr + pid_m * K + ok, v.to(tl.float8e4nv), mask=km)


def fold_bsc_into_fp8(a8: torch.Tensor, bsc: torch.Tensor, M: int, K: int, out: torch.Tensor | None = None,
                      scale: float = 1.0) -> torch.Tensor:
    """Fold the per-(row, 128-k-block) float scale into the fp8 activation (new fp8 tensor)."""
    if out is None:
        out = torch.empty((a8.shape[0], K), dtype=torch.float8_e4m3fn, device=a8.device)
    _fold_bsc_kernel[(M, (K + 511) // 512)](a8, bsc, out, M, scale, K=K, BLOCK=512, num_warps=4)
    return out


@triton.jit
def _rescale_fold_kernel(aq_ptr, asf_ptr, out_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    """a8f = fp8(aq * 2^(code-127) * 2^-9 * 2^16) = aq * 2^(code-120) for each gk32 ue8m0 code."""
    row = tl.program_id(0)
    bk = tl.program_id(1)
    offs = bk * BLOCK + tl.arange(0, BLOCK)
    km = offs < K
    a = tl.load(aq_ptr + row * K + offs, mask=km, other=0.0)
    w = tl.load(asf_ptr + row * (K // 128) + (offs // 128), mask=km, other=0)
    sub = (offs // 32) % 4
    code = (w >> (sub * 8)) & 0xFF
    sc = tl.math.exp2(code.to(tl.float32) - 120.0)
    tl.store(out_ptr + row * K + offs, (a.to(tl.float32) * sc).to(tl.float8e4nv), mask=km)


def rescale_fold_gk32_to_fp8(aq: torch.Tensor, a_sf: torch.Tensor, M: int, K: int,
                              shift: int = 16, out: torch.Tensor | None = None) -> torch.Tensor:
    """One-pass rescale (gk32 ue8m0) + fold into fp8 (replaces C rescale + fold_bsc_into_fp8).

    a8f = aq * 2^(code-127) * 2^-9 * 2^shift ; with shift=16 this is aq * 2^(code-120).
    Caller must rescale the matmul result by 2^-shift. Fast path: one 1024-k program per (row, chunk).
    """
    if out is None:
        out = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=aq.device)
    assert shift == 16, "kernel hard-codes shift=16 (exp2(code-120))"
    # e2e a_sf can be TMA-aligned column-major (stride=(1, rows)); the kernel assumes contiguous rows.
    if not a_sf.is_contiguous():
        a_sf = a_sf.contiguous()
    if not aq.is_contiguous():
        aq = aq.contiguous()
    _rescale_fold_kernel[(M, (K + 1023) // 1024)](aq, a_sf, out, K=K, BLOCK=1024, num_warps=4)
    return out
