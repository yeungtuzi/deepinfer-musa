"""T14C probe: input-dependent, in-place-dependent cumsum on this MUSA build (two distinct inputs).

Same expression, two inputs: ``[1,0,0,1,1,0,0,1]`` gives the exact prefix ``[1,1,1,2,3,3,3,4]`` while
``[0,1,0,1,...]`` gives ``[1,1,2,2,...]`` — the same code, so the accumulator, not the code, decides.
Each measurement is read twice (immediately and after ``synchronize()``) and the in-place variant is
measured separately (``out.cumsum_`` returned a stale ``[0,0,0,0,0,0,0,0]`` in ``probe/t14c_cumsum2.py``).

Run: ``MUSA_VISIBLE_DEVICES=0 MUSA_LAUNCH_BLOCKING=1 python probe/t14c_cumsum3.py``
"""
import torch

torch.musa.set_device(0)
D = "musa"


def host(d):
    pre = []
    acc = 0
    for v in d:
        acc += int(v)
        pre.append(acc)
    return pre


def once(tag, data, reuse_rounds=3):
    t = torch.tensor(data, dtype=torch.int64, device=D)
    out = t.cumsum(0)
    a = out.cpu().tolist()
    torch.musa.synchronize()
    b = out.cpu().tolist()
    print(f"{tag}  input={data}\n      host={host(data)}\n      cumsum(0)={a}  after sync={b}  "
          f"{'PASS' if a == host(data) == b else 'FAIL'}")
    for r in range(reuse_rounds):  # same buffer, same op, repeated
        again = t.cumsum(0).cpu().tolist()
        print(f"      repeat#{r}={again} {'PASS' if again == host(data) else 'FAIL'}")


once("A", [0, 1, 0, 1, 0, 1, 0, 1])
once("B", [1, 0, 0, 1, 1, 0, 0, 1])
once("C", [0, 1, 1, 0, 0, 1, 1, 0])

# in-place variant
print("\nin-place out.cumsum_()")
for tag, data in (("A", [0, 1, 0, 1, 0, 1, 0, 1]), ("B", [1, 0, 0, 1, 1, 0, 0, 1])):
    t = torch.tensor(data, dtype=torch.int64, device=D)
    out = torch.empty_like(t)
    out.copy_(t)
    out.cumsum_(0)
    print(f"  {tag} input={data} inplace={out.cpu().tolist()} host={host(data)}")

# and the dtype variant used by sampler.py:246
print("\nint32 cumsum")
for tag, data in (("A", [0, 1, 0, 1, 0, 1, 0, 1]), ("B", [1, 0, 0, 1, 1, 0, 0, 1])):
    t = torch.tensor(data, dtype=torch.int32, device=D)
    print(f"  {tag} int32={t.cumsum(0).cpu().tolist()} host={host(data)}")
