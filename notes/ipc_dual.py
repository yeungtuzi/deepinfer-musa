import sys, torch, torch_musa, base64, pickle, faulthandler
faulthandler.enable()
role = sys.argv[1]
t = torch.full((4096,), 3.0, device="musa:0")
if role == "producer":
    info = t.untyped_storage()._share_musa_()
    print("PROD info_len", len(info), flush=True)
    print(base64.b64encode(pickle.dumps(info)).decode(), flush=True)
else:
    b64 = sys.stdin.readline().strip()
    if not b64:
        print("CONS no input", flush=True); sys.exit(3)
    info = pickle.loads(base64.b64decode(b64))
    print("CONS info_len", len(info), flush=True)
    st = type(t.untyped_storage())._new_shared_musa(*info)
    print("CONS storage ok", flush=True)
    t2 = torch.empty(0, dtype=torch.float32, device="musa:0").set_(st)
    print("CONS verify", bool(torch.all(t2 == 3.0).item()), flush=True)
