import sys
role = sys.argv[1]
if role == "prod":
    import torch, torch_musa, ctypes
    rt = ctypes.CDLL("/usr/local/musa/lib/libmusart.so")
    class H(ctypes.Structure): _fields_ = [("r", ctypes.c_char * 64)]
    rt.musaIpcGetMemHandle.argtypes = [ctypes.POINTER(H), ctypes.c_void_p]
    t = torch.full((4096,), 3.0, device="musa:0")
    h = H(); print("prod get", rt.musaIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(t.data_ptr())), flush=True)
    print(bytes(h.r).hex(), flush=True); sys.stdin.readline()
else:
    import ctypes, torch, torch_musa
    rt = ctypes.CDLL("/usr/local/musa/lib/libmusart.so")
    class H(ctypes.Structure): _fields_ = [("r", ctypes.c_char * 64)]
    rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]
    line = sys.stdin.readline().strip()
    h = H(); h.r = bytes.fromhex(line)
    o = ctypes.c_void_p()
    print("cons open rc", rt.musaIpcOpenMemHandle(ctypes.byref(o), h, 0), flush=True)
