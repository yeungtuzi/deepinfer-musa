"""T14C probe: sweep the operand pair to find when ``a == b`` (dense compare) loses positions.

``probe/t14c_cat.py`` shows the full op expression is exact for one layout; ``probe/t14c_op2.py`` shows it
collapses for real layouts. So the compare itself needs a sweep: for each of several value pairs the device
``a == b`` is compared with the host answer over the WHOLE vector (not the first element).

Run: ``MUSA_VISIBLE_DEVICES=0 MUSA_LAUNCH_BLOCKING=1 python probe/t14c_scan.py``
"""
import torch

torch.musa.set_device(0)
D = "musa"
n = 8

PAIRS = [
    ("identical", [0, 1, 1, 2, 2, 3, 3, 4], [0, 1, 1, 2, 2, 3, 3, 4]),
    ("cross", [0, 1, 1, 2, 2, 3, 3, 4], [0, 0, 2, 2, 4, 4, 6, 6]),
    ("cross2", [0, 1, 1, 2, 2, 3, 3, 4], [0, 0, 1, 1, 2, 2, 3, 3]),
    ("partner0", [0, 0, 1, 1, 2, 2, 3, 3], [0, 0, 0, 0, 0, 0, 0, 0]),
    ("cumcum", [0, 0, 1, 1, 2, 2, 3, 3], [0, 0, 1, 1, 2, 2, 3, 3]),
    ("zeros", [0] * n, [0] * n),
    ("rand", [3, 1, 4, 1, 5, 9, 2, 6], [3, 1, 4, 1, 5, 9, 2, 7]),
]
for tag, la, lb in PAIRS:
    a = torch.tensor(la, dtype=torch.int64, device=D)
    b = torch.tensor(lb, dtype=torch.int64, device=D)
    got = (a == b).long().cpu().tolist()
    want = [1 if la[i] == lb[i] else 0 for i in range(n)]
    print(f"{tag:10s} eq={got} want={want} {'PASS' if got == want else 'FAIL'}")

print("\nsame pairs, but comparing a *sliced* first operand of length 8 taken from a length-9 tensor")
for tag, la, lb in PAIRS[:4]:
    big = torch.tensor([0] + la, dtype=torch.int64, device=D)  # prefix inserted, take [1:]
    b = torch.tensor(lb, dtype=torch.int64, device=D)
    got = (big[1:] == b).long().cpu().tolist()
    want = [1 if la[i] == lb[i] else 0 for i in range(n)]
    print(f"{tag:10s} eq={got} want={want} {'PASS' if got == want else 'FAIL'}")

print("\ncontrol: same pairs on CPU")
for tag, la, lb in PAIRS:
    a = torch.tensor(la, dtype=torch.int64)
    b = torch.tensor(lb, dtype=torch.int64)
    print(f"{tag:10s} eq={(a == b).long().tolist()}")
