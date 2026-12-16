"""MUSA tilelang-MUSA fp8 GEMM (M>8) for the ``deep_gemm.fp8_fp4_gemm_nt`` shortcut path.

The MUSA deep_gemm shim previously dequantized both fp8 operands to bf16 and ran a bf16
matmul for M>8 (so "fp8 GEMM" at prefill was really bf16). This module runs a real fp8
tensor-core GEMM on the TME/SQMMA path of tilelang-musa v0.1.16:

* per-32 ue8m0 scales are folded into the fp8 operands (``fold_sf_to_fp8``; accuracy
  ``probe/r14_a2_3_foldacc.py``: cos >= 0.99999, relL2 ~3e-3, no saturation);
* ``T.copy(..., prefer_instruction="tma")`` + warp specialization (pass
  ``TL_DISABLE_WARP_SPECIALIZED: False``) -> MUtensorDescriptor (TME) + producer/consumer
  warps + ``sqmma_ss``; measured 541-580 TF at M=8192/N=5120/K=5120
  (``probe/r14_tl_016_official.py`` / ``probe/r14_tl_fp8_gemm_scale.py``);
* output is bf16 (``C = T.empty((M, N), "bfloat16")``), matching the shim's ``d``.

Requires the tilelang-musa package (``tilelang`` import resolves to the MUSA build). Any
caller falls back to the old bf16 path when this returns False.
"""

import os

import torch
import triton
import triton.language as tl

_GEMM_CFG = dict(block_M=256, block_N=256, block_K=128, num_stages=3, threads=512)

_TL_MATMUL = None
_KERNEL_CACHE: dict[tuple, object] = {}
_M_HIST: dict[tuple[int, int, int], int] = {}
_DYN_SHAPES: dict[str, tuple] = {}
_FAIL_HIST: dict[str, int] = {}
# Folded-weight cache: fold_sf_to_fp8(bq, bsf) is weight-stationary (same fp8 weight + scale
# across all calls while it stays resident), so fold it once instead of every GEMM call.
# Keyed by (data_ptr, shape, scale data_ptr, scale shape); bounded to avoid stale growth.
_BFOLD_CACHE: dict[tuple, torch.Tensor] = {}
_BFOLD_MAX = 512


def _bfold(bq: torch.Tensor, bsf: torch.Tensor) -> torch.Tensor:
    key = (bq.data_ptr(), tuple(bq.shape), bsf.data_ptr(), tuple(bsf.shape))
    out = _BFOLD_CACHE.get(key)
    if out is not None:
        return out
    rg = int(bq.shape[0]) // int(bsf.shape[0])
    out = fold_sf_to_fp8(bq, bsf, block_k=512 if int(bq.shape[1]) % 512 == 0 else 32, rows_group=rg)
    if len(_BFOLD_CACHE) >= _BFOLD_MAX:
        _BFOLD_CACHE.clear()
    _BFOLD_CACHE[key] = out
    return out


def _load_tilelang():
    global _TL_MATMUL
    if _TL_MATMUL is not None:
        return _TL_MATMUL
    import tilelang
    import tilelang.language as T

    @tilelang.jit(
        target="musa",
        out_idx=[-1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False},
    )
    def matmul(M, N, K, block_M, block_N, block_K, num_stages, threads):
        @T.prim_func
        def main(A: T.Tensor((M, K), "float8_e4m3fn"), B: T.Tensor((N, K), "float8_e4m3fn"),
                 C: T.Tensor((M, N), "bfloat16")):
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

        return main

    _TL_MATMUL = matmul
    return matmul


@triton.jit
def _e4m3_dec(x):
    u = x.to(tl.int32)
    e = (u >> 3) & 15
    mant = u & 7
    mag = tl.where(
        e == 0,
        mant.to(tl.float32) * 0.001953125,
        (((e + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True),
    )
    return mag * tl.where((u & 0x80) != 0, -1.0, 1.0)


@triton.jit
def _fold2d_kernel(a_ptr, sf_ptr, af_ptr, K: tl.constexpr, SFJ: tl.constexpr, BLOCK_K: tl.constexpr,
                   RG: tl.constexpr):
    row = tl.program_id(0)
    kb = tl.program_id(1)
    ok = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + row * K + ok)
    j = ok // 128
    sub = (ok // 32) % 4
    c = tl.load(sf_ptr + (row // RG) * SFJ + j).to(tl.uint32, bitcast=True)
    code = tl.where(
        sub == 0, c & 0xFF,
        tl.where(sub == 1, (c >> 8) & 0xFF,
                 tl.where(sub == 2, (c >> 16) & 0xFF, (c >> 24) & 0xFF)),
    )
    s = tl.math.exp2(code.to(tl.float32) - 127.0)
    tl.store(af_ptr + row * K + ok, (_e4m3_dec(a) * s).to(tl.float8e4nv))


_AF_BUF: dict[tuple, torch.Tensor] = {}


def fold_sf_to_fp8(q: torch.Tensor, sf: torch.Tensor, block_k: int = 512, rows_group: int = 1,
                   reuse: bool = False) -> torch.Tensor:
    """Fold a packed per-32 ue8m0 column scale (int32, 4 codes/word) into an fp8 copy of ``q``.

    ``q`` is ``[rows, K]`` fp8 e4m3; ``sf`` is ``[rows//rows_group, K//32//4]`` int32 (row blocks
    of ``rows_group`` rows share one scale row; 1 = per-row, 32 = the 32x32 weight block scale);
    returns fp8. Requires ``rows % rows_group == 0`` and ``K % block_k == 0``.
    """
    rows, K = int(q.shape[0]), int(q.shape[1])
    sf = sf.contiguous()  # e2e scales can be TMA-aligned col-major (stride=(1, rows))
    if reuse:
        key = (rows, K, q.device)
        out = _AF_BUF.get(key)
        if out is None:
            out = torch.empty_like(q)
            _AF_BUF[key] = out
    else:
        out = torch.empty_like(q)
    _fold2d_kernel[(rows, K // block_k)](
        q.view(torch.uint8), sf, out, K=K, SFJ=int(sf.shape[1]), BLOCK_K=block_k, RG=int(rows_group), num_warps=2
    )
    return out


def fp8_gemm_nt_tilelang(a, b, d: torch.Tensor, c: torch.Tensor | None = None) -> bool:
    """MUSA fp8 GEMM (NT: A[M,K] @ B[N,K].T) via tilelang-MUSA TME/SQMMA.

    ``a``/``b`` are ``(q, sf)`` fp8 tuples with packed int32 per-32 ue8m0 scales; ``d`` is
    bf16 ``[M,N]``; ``c`` optional fp32/bf16 accumulator. Returns False when the shapes are
    not eligible (caller falls back to the bf16 path).
    """
    _dbg = os.environ.get("DEEPINFER_MUSA_TILELANG_FP8_STATS") == "1"
    def _fail(why):
        if _dbg and _FAIL_HIST.get(why, 0) < 2:
            _FAIL_HIST[why] = _FAIL_HIST.get(why, 0) + 1
            print(f"[TL_FP8_FAIL] {why} a={type(a)} b={type(b)}", flush=True)
        return False
    if not (isinstance(a, tuple) and isinstance(b, tuple) and len(a) == 2 and len(b) == 2):
        return _fail("not tuples")
    aq, asf = a
    bq, bsf = b
    if aq.dtype != torch.float8_e4m3fn or bq.dtype != torch.float8_e4m3fn:
        return _fail(f"dtype a={aq.dtype} b={bq.dtype}")
    if aq.ndim != 2 or bq.ndim != 2 or asf.dtype != torch.int32 or bsf.dtype != torch.int32:
        return _fail(f"ndim aq={aq.ndim} bq={bq.ndim} asf={asf.dtype} bsf={bsf.dtype}")
    if aq.device.type != "musa" or d.dtype != torch.bfloat16:
        return _fail(f"dev/dtype aq={aq.device} d={d.dtype}")
    if c is not None and c.dtype not in (torch.float32, torch.bfloat16):
        return _fail(f"c dtype {c.dtype}")
    M, K = int(aq.shape[0]), int(aq.shape[1])
    N = int(bq.shape[0])
    if int(bq.shape[1]) != K:
        return _fail(f"K mismatch {bq.shape[1]} vs {K}")
    if K % 32 != 0 or K < 32:
        return _fail(f"K={K}")
    if int(asf.shape[0]) not in (M, M // 32) or int(bsf.shape[0]) not in (N, N // 32):
        return _fail(f"sf rows asf={asf.shape} M={M} bsf={bsf.shape} N={N}")
    if int(asf.shape[1]) * 4 != K // 32 or int(bsf.shape[1]) * 4 != K // 32:
        return _fail(f"sf cols asf={asf.shape} bsf={bsf.shape} K={K}")
    if not aq.is_contiguous() or not bq.is_contiguous():
        return _fail("contiguous")
    if os.environ.get("DEEPINFER_MUSA_TILELANG_FP8_STATS") == "1":
        _M_HIST[(M, N, K)] = _M_HIST.get((M, N, K), 0) + 1
        if _M_HIST.get((M, N, K)) == 1:
            import atexit

            def _dump():
                if _M_HIST:
                    print("[TL_FP8_STATS]", sorted(_M_HIST.items(), key=lambda kv: -kv[1])[:20], flush=True)

            atexit.register(_dump)
    cfg = dict(_GEMM_CFG)
    if M < 2048:
        cfg.update(block_N=128, threads=256)
    else:
        # large-M prefill sweep (probe/r14_tl_tile_tune_big.py): 256x256x64 / stages=3 / 512
        # beats 256x256x128 on all 4 prefill shapes (461-673 TF) by 1-4%.
        cfg.update(block_K=64)
    # tilelang T.copy rejects a tile larger than the source buffer on dim 0, so cap block_M
    # by M (M=16 -> block_M=16). Keep a small power-of-two floor for tiny M.
    if M < cfg["block_M"]:
        bm = 1
        while bm * 2 <= M and bm < cfg["block_M"]:
            bm *= 2
        cfg["block_M"] = bm
    try:
        matmul = _load_tilelang()
        key = (M, N, K, cfg["block_M"], cfg["block_N"], cfg["block_K"],
               cfg["num_stages"], cfg["threads"])
        kern = _KERNEL_CACHE.get(key)
        if kern is None:
            # static shapes: 390 TF at M=1024 (tile 256x128) vs 345 TF for 256x256; dynamic
            # symbols add ~0.19 ms/call fixed overhead (probe). Cache per (M,N,K,tile);
            # tilelang's on-disk cache makes repeat runs ~16 ms to compile.
            kern = matmul.compile(M=M, N=N, K=K, **cfg)
            _KERNEL_CACHE[key] = kern
        block_k = 512 if K % 512 == 0 else 32
        af = fold_sf_to_fp8(aq, asf, block_k=block_k, rows_group=M // int(asf.shape[0]), reuse=True)
        bf = _bfold(bq, bsf)
        out = kern(af, bf)
    except Exception as _e:
        if os.environ.get("DEEPINFER_MUSA_TILELANG_FP8_STATS") == "1":
            import traceback; traceback.print_exc()
        return False
    if c is not None:
        out = (out.float() + c.float()).to(torch.bfloat16)
    d.copy_(out)
    return True
