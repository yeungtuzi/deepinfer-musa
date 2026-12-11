#!/usr/bin/env python3
"""MUSA card guard (worker32093, 8x MTT S5000). Default: MUSA_VISIBLE_DEVICES
non-empty, all visible cards used <= 8 GiB, torch_musa sees >=1 device, else
exit 1. --pick: enumerate ALL cards, print free (used <= 8 GiB) indices."""
import os
import sys

THRESH_GIB = 8.0
GIB = 1024 ** 3

def _torch():
    import torch, torch_musa  # noqa: F401
    return torch

def _used_gib(torch, i):
    torch.musa.set_device(i)
    free_b, total_b = torch.musa.mem_get_info()
    return (total_b - free_b) / GIB

def pick():
    os.environ.pop("MUSA_VISIBLE_DEVICES", None)  # must precede torch init
    torch = _torch()
    n = torch.musa.device_count()
    free = [str(i) for i in range(n) if _used_gib(torch, i) <= THRESH_GIB]
    if not free:
        print("guard_gpu: all %d cards busy (>%.0f GiB)" % (n, THRESH_GIB), file=sys.stderr)
        sys.exit(1)
    print(",".join(free))

def check():
    vis = os.environ.get("MUSA_VISIBLE_DEVICES", "").strip()
    if not vis:
        print("guard_gpu: MUSA_VISIBLE_DEVICES empty; source scripts/env_musa.sh first", file=sys.stderr)
        sys.exit(1)
    torch = _torch()
    n = torch.musa.device_count()
    if n < 1:
        print("guard_gpu: torch_musa sees 0 devices", file=sys.stderr)
        sys.exit(1)
    bad = []
    for i in range(n):
        u = _used_gib(torch, i)
        if u > THRESH_GIB:
            bad.append("%d(%.1fGiB)" % (i, u))
    if bad:
        print("guard_gpu: busy in MUSA_VISIBLE_DEVICES: %s" % ", ".join(bad), file=sys.stderr)
        sys.exit(1)
    print("guard_gpu: OK, %d card(s) visible, all <= %.0f GiB used" % (n, THRESH_GIB))

def main():
    (pick if "--pick" in sys.argv[1:] else check)()

if __name__ == "__main__":
    main()
