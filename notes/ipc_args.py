import torch, torch_musa
t = torch.full((4096,), 3.0, device="musa:0")
st = t.untyped_storage()
info = st._share_musa_()
print("info", [type(x).__name__ for x in info], info[:5])
cls = type(st)
for name, args in (("all", info), ("first4", info[:4]), ("first2", info[:2]), ("first5", info[:5])):
    try:
        s2 = cls._new_shared_musa(*args)
        print(name, "OK nbytes", s2.nbytes())
    except Exception as e:
        print(name, "ERR", str(e).splitlines()[0])
