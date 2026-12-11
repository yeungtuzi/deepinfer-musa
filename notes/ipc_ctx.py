import torch, torch_musa
t = torch.full((4096,), 3.0, device="musa:0")
st = t.untyped_storage()
info = st._share_musa_()
torch.musa.set_device(info[0])
cls = type(st)
try:
    s2 = cls._new_shared_musa(*info)
    t2 = torch.empty(0, dtype=torch.float32, device="musa:0").set_(s2)
    print("OK nbytes", s2.nbytes(), "verify", bool(torch.all(t2 == 3.0).item()))
except Exception as e:
    print("ERR", str(e).splitlines()[0])
