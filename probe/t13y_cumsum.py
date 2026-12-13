"""T13Y: int32 cumsum on this MUSA build (sampler.py:246 prefix scan)."""
import torch
D = "musa"
for n in (8, 48, 128):
    blocked = torch.zeros(n, dtype=torch.int32, device=D)
    for i in (0, 2, 7):
        blocked[i] = 1
    got = blocked.cumsum(0, dtype=torch.int32)
    want = torch.zeros(n, dtype=torch.int32)
    acc = 0
    for i, v in enumerate(blocked.cpu().tolist()):
        acc += v
        want[i] = acc
    print(f"n={n} equal={bool(torch.equal(got.cpu(), want))} got={got.tolist()[:12]} want={want.tolist()[:12]}")
print("int64 cumsum 8:", torch.tensor([1,0,1,0,0,1,0,1], device=D).cumsum(0).tolist())
print("bool cumsum 8:", torch.tensor([True,False,True,False,False,True,False,True], device=D).cumsum(0).tolist())
