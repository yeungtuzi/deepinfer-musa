"""T13Y: does a view+in-place-op on the same storage return the op result or the original bytes?"""
import torch
D = "musa"
a = torch.zeros(8, dtype=torch.bool, device=D)
b = ~a
print("~zeros     :", b.tolist())
c = ~torch.zeros(8, dtype=torch.bool, device=D)
print("~zeros tmp :", c.tolist())
v = torch.ones(8, dtype=torch.bool, device=D)
w = v & torch.zeros(8, dtype=torch.bool, device=D)
print("ones & zeros:", w.tolist())
i32 = torch.ones(8, dtype=torch.int32, device=D)
print("minus_ view:", (-i32).tolist(), "i32 after:", i32.tolist())
