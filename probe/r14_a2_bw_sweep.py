"""R14-A2 probe 2: read bandwidth vs size, sync amortized (REPS launches per timing window).
Find the size at which fp8 streaming saturates, and whether grid-stride/ILP helps at 32 MiB."""
import statistics, time
import torch
import triton
import triton.language as tl

DEV = torch.device("musa", 0)
torch.musa.set_device(0)


@triton.jit
def _read_flat(x_ptr, out_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    x = tl.load(x_ptr + pid * BLOCK + tl.arange(0, BLOCK))
    tl.store(out_ptr + pid, tl.sum(x.to(tl.int32)))


@triton.jit
def _read_gs(x_ptr, out_ptr, ITERS: tl.constexpr, BLOCK: tl.constexpr):
    """grid-stride: each program reads ITERS chunks -> more loads in flight per program."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), tl.int32)
    for i in range(ITERS):
        acc += tl.load(x_ptr + (pid + i * nprog) * BLOCK + tl.arange(0, BLOCK)).to(tl.int32)
    tl.store(out_ptr + pid, tl.sum(acc))


def bench(fn, reps=20, iters=30):
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.musa.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3 / reps)
    return statistics.median(ts)


def main():
    MiB = 2**20
    print(f"triton {triton.__version__}; sizes in MiB (u8 elements)")
    for mib in (8, 16, 32, 64, 128, 256, 512):
        n = mib * MiB
        x = torch.randint(0, 255, (n,), dtype=torch.uint8, device=DEV)
        # flat
        BLOCK = 8192
        nblk = n // BLOCK
        out = torch.empty(nblk, dtype=torch.int32, device=DEV)
        ms_flat = bench(lambda: _read_flat[(nblk,)](x, out, BLOCK=BLOCK, num_warps=4))
        gbs_flat = n / (ms_flat * 1e-3) / 2**30
        # grid-stride: target ~1024 programs, ITERS covers n
        NPROG = 1024
        ITERS = max(1, n // (NPROG * BLOCK))
        out2 = torch.empty(NPROG, dtype=torch.int32, device=DEV)
        ms_gs = bench(lambda: _read_gs[(NPROG,)](x, out2, ITERS=ITERS, BLOCK=BLOCK, num_warps=8))
        gbs_gs = n / (ms_gs * 1e-3) / 2**30
        print(f"{mib:>4} MiB  flat={ms_flat:8.4f}ms {gbs_flat:7.1f} GiB/s"
              f"   gridstride(it={ITERS})={ms_gs:8.4f}ms {gbs_gs:7.1f} GiB/s")


if __name__ == "__main__":
    main()
