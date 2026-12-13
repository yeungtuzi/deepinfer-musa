"""T13Y: two rows writing the same destination — does in-place assignment keep one value or garbage?"""
import sys, time

import torch

sys.path.insert(0, "/h/deepinfer-musa")
D = "musa"
N, k = 64, 16
x = torch.arange(N * k, dtype=torch.float32, device=D).reshape(N, k) % 7 + 1.0
dst = torch.zeros((N, k), device=D)
idx = torch.tensor([0] * 8 + list(range(1, 12)), device=D, dtype=torch.int64)
dst[idx] = x[:19]
a, b = dst[0].tolist(), x[:8].tolist()
print("dup rows kept a single source row:", all(a[j] in [r[j] for r in b] for j in range(k)), "row0:", a[:4], "sources:", [r[:4] for r in b][:3])
t0 = time.perf_counter()
for _ in range(10):
    torch.zeros((25856, 4096), device=D).scatter_(1, torch.zeros((256, 1), device=D, dtype=torch.int64), torch.ones((256, 1), device=D))
torch.musa.synchronize()
print("dense scatter 256x4096: %.1f ms/iter" % ((time.perf_counter() - t0) * 100))
