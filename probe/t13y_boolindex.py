"""T13Y probe: boolean-mask indexing on this MUSA build vs the index positions it should select."""
import torch

D = "musa"
for n in (8, 32, 64, 128):
    for kind in ("pattern", "dense", "single", "none"):
        if kind == "pattern":
            m = torch.tensor([True, False, True, True] * (n // 4), device=D)
        elif kind == "dense":
            m = torch.ones(n, dtype=torch.bool, device=D)
        elif kind == "single":
            m = torch.zeros(n, dtype=torch.bool, device=D)
            m[n // 2] = True
        else:
            m = torch.zeros(n, dtype=torch.bool, device=D)
        want = [i for i, v in enumerate(m.cpu().tolist()) if v]
        t = torch.arange(n, dtype=torch.int32, device=D)
        got_list = t[m.tolist()].tolist()
        got_dev = t[m].tolist()
        z = torch.zeros(n, dtype=torch.int32, device=D)
        z[m] = 9
        got_set = [i for i, v in enumerate(z.tolist()) if v == 9]
        print(f"n={n:3d} {kind:7s} want={want[:6]} getitem(list)={got_list[:6]} getitem(dev)={got_dev[:6]} setitem={got_set[:6]}")
