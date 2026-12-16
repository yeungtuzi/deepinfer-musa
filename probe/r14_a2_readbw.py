"""R14-A2 probe 1: pure read bandwidth fp8(u8) vs bf16(u16) at wv shape + large sizes,
plus a dynamic-dequant ALU variant (算力换带宽 check). Triton-MUSA 3.2.0, GPU0."""
import statistics
import torch
import triton
import triton.language as tl

DEV = torch.device("musa", 0)
torch.musa.set_device(0)


@triton.jit
def _read_sum(x_ptr, out_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(out_ptr + pid, tl.sum(x.to(tl.int32)))


@triton.jit
def _read_sum_dequant(x_ptr, out_ptr, BLOCK: tl.constexpr):
    """same loads + per-element fp8->bf16-style dequant ALU (x * scale + bias)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    v = x * 1.7 + 0.3  # scalar fp32 ALU per element
    tl.store(out_ptr + pid, tl.sum(v))


def bench(fn, iters=50):
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    ts = []
    for _ in range(iters):
        t0 = torch.musa.Event(enable_timing=False)
        import time
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def main():
    BLOCK = 8192
    sizes = {
        "wv_fp8_32MiB": 8 * 1024 * 4096,          # 32 MiB as u8
        "wv_bf16_64MiB": 8 * 1024 * 4096,          # 64 MiB as u16
        "big_512MiB_u8": 512 * 1024 * 1024,
        "big_512MiB_u16": 512 * 1024 * 1024,
    }
    print(f"triton {triton.__version__} BLOCK={BLOCK}")
    for name, n in sizes.items():
        dt = torch.uint8 if name.endswith("u8") or "fp8" in name else torch.uint16
        esz = dt.itemsize
        x = torch.randint(0, 255, (n,), dtype=dt, device=DEV)
        nblk = n // BLOCK
        out = torch.empty(nblk, dtype=torch.int32, device=DEV)
        ms_pure = bench(lambda: _read_sum[(nblk,)](x, out, BLOCK=BLOCK, num_warps=4))
        ms_dq = bench(lambda: _read_sum_dequant[(nblk,)](x, out, BLOCK=BLOCK, num_warps=4))
        gbs_pure = n * esz / (ms_pure * 1e-3) / 2**30
        gbs_dq = n * esz / (ms_dq * 1e-3) / 2**30
        print(f"{name:16s} n={n:>12,} esz={esz}  pure={ms_pure:8.4f}ms {gbs_pure:7.1f} GiB/s"
              f"  dequantALU={ms_dq:8.4f}ms {gbs_dq:7.1f} GiB/s")


if __name__ == "__main__":
    main()
