import ctypes, torch, torch_musa
rt = ctypes.CDLL("/usr/local/musa/lib/libmusart.so")
class H(ctypes.Structure): _fields_ = [("r", ctypes.c_char * 64)]
rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]
t = torch.full((4096,), 3.0, device="musa:0")
info = t.untyped_storage()._share_musa_()
h = H(); h.r = info[1][:64]
o = ctypes.c_void_p()
print("open(torch handle) rc", rt.musaIpcOpenMemHandle(ctypes.byref(o), h, 0), o.value)
hp = H(); ctypes.memmove(ctypes.byref(hp), info[6][:64], 64)
o2 = ctypes.c_void_p()
print("open(info[6] peer event) rc", rt.musaIpcOpenMemHandle(ctypes.byref(o2), hp, 0), o2.value)
