"""Probe T13k3: wall-clock cost of deep_gemm_shim.fp8_fp4_mqa_logits at T13k3 sizing.

The shim decodes on the host with numpy and copies the result back, so H2D/D2H
dominate. 5 timed full calls (median), plus 3 timing passes per copy segment:
D2H = the four input _mqa_cpu copies; H2D = output .cpu() -> empty_like -> .to
round-trip; compute = total - D2H (see the printed ARITHMETIC line).
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import deepinfer.musa_ops.shims.deep_gemm_shim as dg

T, H, D, K = 4096, 8, 128, 4096
DEV = torch.device("musa")


def build():
    def u8(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8).to(DEV)

    q = (u8(T, H, D), u8(T, H, D // 32))
    kv = (u8(K, D), u8(K, D // 32))
    w = torch.randn(T, H, dtype=torch.bfloat16).to(DEV)
    ks = torch.zeros(T, dtype=torch.int32).to(DEV)
    ke = torch.full((T,), K, dtype=torch.int32).to(DEV)
    return q, kv, w, ks, ke


def timed(fn, n):
    """Median ms of n runs; torch.musa.synchronize() closes each timed region."""
    out = []
    for _ in range(n):
        torch.musa.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        out.append((time.perf_counter() - t0) * 1e3)
    ts = sorted(out)
    return ts[len(ts) // 2]


def main():
    dg._MQA_DIM[0] = D
    q, kv, w, ks, ke = build()
    call = lambda: dg.fp8_fp4_mqa_logits(q, kv, w, ks, ke)
    for _ in range(3):                      # warm-up
        call()
    torch.musa.synchronize()
    total_ms = timed(call, 5)
    print("WARMUP done; median_ms over 5 timed calls: total_median_ms=%.3f" % total_ms)
    d2h_ms = comp_ms = out_d2h_ms = float("nan")
    try:
        d2h_ms = timed(lambda: (dg._mqa_cpu(q[0]), dg._mqa_cpu(q[1]),
                                dg._mqa_cpu(kv[0]), dg._mqa_cpu(kv[1])), 3)
        print("TRANSPORT in-D2H (4 inputs) = %.3f ms" % d2h_ms)
        out = call()                        # a bf16 output to time its own D2H
        torch.musa.synchronize()
        out_d2h_ms = timed(lambda: out.cpu(), 3)          # the real output copy (T13k7)
        print("TRANSPORT out-D2H (%s bf16) = %.3f ms" % (tuple(out.shape), out_d2h_ms))

        # informational: the host decode + score chain the call is built from
        t0 = time.perf_counter()
        t1 = time.perf_counter()
        try:
            qh = dg._mqa_q(q, D)
        except Exception as qe:
            print("SEGMENT q FAILED: %r" % (qe,))
            raise
        t2 = time.perf_counter()
        try:
            keys = dg._mqa_dec(kv[0], kv[1], K, D, True)  # T13k7: torch host tensor, not numpy
        except Exception as kde:
            print("SEGMENT k_decode FAILED: %r" % (kde,))
            raise
        t3 = time.perf_counter()
        wf = torch.from_numpy(dg._mqa_host(w).astype(np.float32).reshape(T, H))
        dg._mqa_threads(True)
        try:
            # the search path shares one key set over the rows, so its score takes [1, K, D]
            dg._mqa_score_rows(torch.from_numpy(np.ascontiguousarray(qh, dtype=np.float32)),
                               keys.unsqueeze(0).expand(T, -1, -1), wf)
        finally:
            dg._mqa_threads(False)
        t4 = time.perf_counter()
        torch.musa.synchronize()
        print("SEGMENTS q=%.1f ms k_decode=%.1f ms score=%.1f ms (threads=%d)"
              % ((t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3, dg._MQA_THREADS))
        print("HELPER host decode+score chain (informational): %.3f ms"
              % ((time.perf_counter() - t0) * 1e3))
        comp_ms = total_ms - d2h_ms
        print("ARITHMETIC compute_ms = total_median_ms - d2h_ms = %.3f - %.3f = %.3f ms;"
              " only the four input _mqa_cpu D2H copies are subtracted, so the H2D part"
              " stays inside compute; the output D2H is reported separately."
              % (total_ms, d2h_ms, comp_ms))
    except Exception as exc:
        print("FALLBACK: segment/helper timing failed (%r); reporting total/d2h only." % (exc,))
    pct_c = 100.0 * comp_ms / total_ms if comp_ms == comp_ms else float("nan")
    pct_p = 100.0 * d2h_ms / total_ms if d2h_ms == d2h_ms else float("nan")
    print("RESULT total_median_ms=%.3f d2h_ms=%.3f out_d2h_ms=%.3f compute_ms=%.3f pct_compute=%.1f"
          % (total_ms, d2h_ms, out_d2h_ms, comp_ms, pct_c))


if __name__ == "__main__":
    main()
