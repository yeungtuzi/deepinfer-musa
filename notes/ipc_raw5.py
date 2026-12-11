import ctypes, torch, torch_musa
rt = ctypes.CDLL("/usr/local/musa/lib/libmusart.so")
class H(ctypes.Structure): _fields_ = [("r", ctypes.c_char * 64)]
rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]
def try_open(t, tag):
    info = t.untyped_storage()._share_musa_()
    h = H(); ctypes.memmove(ctypes.byref(h), info[1][:64], 64)
    o = ctypes.c_void_p()
    print(tag, "addr", hex(t.data_ptr()), "open rc", rt.musaIpcOpenMemHandle(ctypes.byref(o), h, 0), flush=True)
    return True
try_open(torch.full((4096,), 3.0, device="musa:0"), "small")
