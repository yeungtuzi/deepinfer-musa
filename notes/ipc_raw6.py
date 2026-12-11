import ctypes, torch, torch_musa
rt = ctypes.CDLL("/usr/local/musa/lib/libmusart.so")
class H(ctypes.Structure): _fields_ = [("r", ctypes.c_char * 64)]
rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]
rt.musaIpcGetMemHandle.argtypes = [ctypes.POINTER(H), ctypes.c_void_p]
t = torch.full((4096,), 3.0, device="musa:0")
h = H()
print("get rc", rt.musaIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(t.data_ptr())))
o = ctypes.c_void_p()
print("open rc", rt.musaIpcOpenMemHandle(ctypes.byref(o), h, 0))
u = torch.full((4096,), 7.0, device="musa:0")
print("kernel after open rc-ok test:", bool(torch.all((u+1)==8.0).item()))
