"""T14C probe: which composition of an exact cumsum makes the tail wrong?  One factor per case.

`probe/t14c_stage.py` fold case: ``prefix = cat([0], b.cumsum(0)); (prefix[:-1] - 0) == 0`` gives
``[1,1,0,0,0,0,0,0]`` where ``[1,0,0,...]`` is right. This file adds one factor at a time:

 F0 plain compare of the cumsum tail with the host-known values
 F1 same, via ``slice`` of a *contiguous* prefix (no cat)
 F2 via ``cat([0], cumsum)`` then read the tail
 F3 F2 but compare with ``==`` instead of ``- 0``
 F4 F2 but with the slice materialised by ``.clone()`` before the compare
 F5 the same three stored tensors, read back in a *second* statement (no chained expression)

Each row prints the device result and the host answer for the identical input.

Run: ``MUSA_VISIBLE_DEVICES=0 MUSA_LAUNCH_BLOCKING=1 python probe/t14c_cat.py``
"""
import torch

torch.musa.set_device(0)
D = "musa"

d = [0, 1, 0, 1, 0, 1, 0, 1]
hpre = [0]
for v in d:
    hpre.append(hpre[-1] + v)
want_tail = [1 if hpre[i] == 0 else 0 for i in range(8)]  # partner == 0 everywhere
print(f"input={d}\nhost prefix={hpre} want tail==0 -> {want_tail}\n")

b = torch.tensor(d, dtype=torch.int64, device=D)
cum = b.cumsum(0)
print(f"F0 cumsum                = {cum.cpu().tolist()}")
print(f"F0 (cum - 0)==0          = {((cum - torch.zeros_like(cum)) == 0).long().cpu().tolist()}")

zero = torch.zeros(1, dtype=torch.int64, device=D)
pre = torch.cat([zero, cum])
print(f"F2 prefix (cat)          = {pre.cpu().tolist()}")
print(f"F2 prefix[:-1]           = {pre[:-1].cpu().tolist()}")
partner = torch.zeros(8, dtype=torch.int64, device=D)
print(f"F2 (pre[:-1] - partner)==0 = {((pre[:-1] - partner) == 0).long().cpu().tolist()}  want={want_tail}")
print(f"F3 pre[:-1] == partner     = {(pre[:-1] == partner).long().cpu().tolist()}  want={want_tail}")
print(f"F4 pre[:-1].clone() == partner = {(pre[:-1].clone() == partner).long().cpu().tolist()}  want={want_tail}")

# F5: same values via host round trip — the composition a host implementation performs
hp = pre.cpu().tolist()
print(f"F5 host(prefix[-1:]) == partner -> {[1 if hp[i] == 0 else 0 for i in range(8)]}")

# F6: is it the *reading* of a slice-of-cat, i.e. do the two differ in storage?
print(f"F6 pre[:-1].contiguous() data_ptr same as pre: "
      f"{pre[:-1].contiguous().data_ptr() == pre.data_ptr()}  is_contiguous={pre[:-1].is_contiguous()}")
