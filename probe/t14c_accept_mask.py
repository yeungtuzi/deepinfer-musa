"""T14C probe: why ``get_accept_result_tl``'s two bool outputs cannot be produced on the device.

Symptom under review (`docs/acceptance/REVIEW_20261214.md` row 1): ``accept_out`` / ``is_final_out`` carry
wrong values, the unit test only asserted shape/dtype.  Before choosing a fix, separate the two candidate
causes on this build:

A. **bool -> bool in-place write**  ``bool_out.view(-1).copy_(int_buf)`` / ``bool_out.copy_(int_buf)``
   -- does a bool destination receive the int pattern, or its first element repeated (T13Y §3 defect 4)?
B. **element-wise ``&`` on long bool operands** (review's "masked tail fold") -- T13Y §3 defect 3.
C. **prefix-scan form** (``prefix[:-1] == partner`` on an int64 cumsum) -- the form currently in ``spec_ops``.
D. host scalar write into a bool buffer (``bool_out[i] = 0/1``), the candidate fix's primitive.

Run: ``MUSA_VISIBLE_DEVICES=0 MUSA_LAUNCH_BLOCKING=1 python probe/t14c_accept_mask.py``
Prints one line per case: ``NAME expected=<list> got=<list> verdict=PASS|FAIL``.
"""

import torch

torch.musa.set_device(0)
n = 16
pattern = torch.tensor([1, 0, 0, 1] * (n // 4), dtype=torch.int32, device="musa")
want = pattern.cpu().tolist()
print(f"target int pattern          = {want}")


def report(name: str, got) -> None:
    print(f"{name:34s} got={got} verdict={'PASS' if got == want else 'FAIL'}")


# A1: ``_write`` helper form (flat view copy_ from an int32 buffer into a bool buffer)
out = torch.zeros(n, dtype=torch.bool, device="musa")
out.reshape(-1).copy_(pattern.to(torch.bool))
torch.musa.synchronize()
report("A1 bool.view.copy_(int32)", out.cpu().tolist())

# A2: plain copy_ from int32 into bool
out2 = torch.zeros(n, dtype=torch.bool, device="musa")
out2.copy_(pattern.to(torch.bool))
torch.musa.synchronize()
report("A2 bool.copy_(int32)", out2.cpu().tolist())

# A3: bool -> int32 -> bool round trip through a fresh contiguous buffer
mid = (pattern != 0).to(torch.int32).contiguous()
out3 = torch.zeros(n, dtype=torch.bool, device="musa")
out3.copy_(mid.to(torch.bool))
torch.musa.synchronize()
report("A3 bool.copy_(int32!=0)", out3.cpu().tolist())

# B: element-wise ``&`` on two long bool operands whose values differ per element
a = torch.tensor([1, 1, 0, 0] * (n // 4), dtype=torch.int32, device="musa").to(torch.bool)
b = torch.tensor([1, 0, 1, 0] * (n // 4), dtype=torch.int32, device="musa").to(torch.bool)
and_want = (pattern.cpu() & torch.tensor([1, 0, 1, 0] * (n // 4))).tolist()
got = (a & b).cpu().long().tolist()
print(f"B  bool a & b (long)       got={got} want={and_want} "
      f"verdict={'PASS' if got == and_want else 'FAIL'}")

# C: the int prefix-scan / embedding form used by spec_ops (the mask itself must come out exact)
blocked = pattern.clone()
prefix = torch.cat([torch.zeros(1, dtype=torch.int64, device="musa"), blocked.cumsum(0)])
ftp = torch.tensor([0, 0, 0, 0], dtype=torch.int64, device="musa")
row_to_req = torch.tensor([0, 1, 2, 3] * (n // 4), dtype=torch.int32, device="musa")
partner = torch.nn.functional.embedding(row_to_req.long(), ftp.unsqueeze(1)).flatten().long()
alive = (prefix[:-1] == partner).long()
report("C int prefix-scan alive", alive.cpu().tolist())

# D: host scalar writes into a bool buffer (candidate fix primitive), written from here (top-level frame)
out4 = torch.zeros(n, dtype=torch.bool, device="musa")
for i, v in enumerate(want):
    out4[i] = v
torch.musa.synchronize()
report("D host scalar write to bool", out4.cpu().tolist())

# E: same as D but inside a factory closure (shape of the real ``*_tl`` call)
def factory():
    def _run(dst):
        for i, v in enumerate(want):
            dst[i] = v
    return _run


out5 = torch.zeros(n, dtype=torch.bool, device="musa")
factory()(out5)
torch.musa.synchronize()
report("E closure scalar write to bool", out5.cpu().tolist())
