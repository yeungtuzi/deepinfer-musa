"""T13d: read per-card used memory with all 8 cards visible.

Run *inside* the container with all 8 cards visible, so no rank process is needed (an earlier read
used `env_musa.sh`, which narrows MUSA_VISIBLE_DEVICES to the cards holding <8 GiB and therefore
reports 6 of 8). Prints one line per card; `used` is the number to watch after a cleanup.
"""
from __future__ import annotations

import os
import sys

os.environ["MUSA_VISIBLE_DEVICES"] = os.environ.get("T13D_ALL_CARDS", "0,1,2,3,4,5,6,7")

import torch  # noqa: E402
import torch_musa  # noqa: E402,F401

GIB = 2**30
count = torch.musa.device_count()
worst = 0.0
for i in range(count):
    free, total = torch.musa.mem_get_info(i)
    used = (total - free) / GIB
    worst = max(worst, used)
    print(f"musa:{i} used={used:.2f} GiB free={free / GIB:.2f} total={total / GIB:.1f}")
print(f"T13D_SUMMARY cards={count} max_used_gib={worst:.2f} over_1gib={int(worst >= 1.0)}")
sys.exit(0)
