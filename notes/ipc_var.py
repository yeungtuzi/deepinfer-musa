import ctypes, torch, torch_musa, sys
mode = sys.argv[1]
rt = ctypes.CDLL("/usr/local/musa/lib/libmusart.so")
class H(ctypes.Structure): _fields_ = [("r", ctypes.c_char * 64)]
rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]
rt.musaIpcGetEventHandle = getattr(rt, "musaIpcGetEventHandle", None)
t = torch.full((4096,), 3.0, device="musa:0")
if mode == "noopen":
    print("kernel ok:", bool(torch.all((t+1)==4.0).item()))
elif mode == "get_open":
    h = H()
    print("get", rt.musaIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(t.data_ptr())))
    o = ctypes.c_void_p()
    print("open", rt.musaIpcOpenMemHandle(ctypes.byref(o), h, 0))
elif mode == "open_after_kernel":
    o = ctypes.c_void_p()
    h = H(); rt.musaIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(t.data_ptr()))
    r = rt.musaIpcOpenMemHandle(ctypes.byref(o), h, 0)
    sys.stdout.write("open " + str(r) + chr(10)); sys.stdout.flush()
