import ctypes, torch, torch_musa
rt = ctypes.CDLL("/usr/local/musa/lib/libmusart.so")
class H(ctypes.Structure): _fields_ = [("r", ctypes.c_char * 64)]
rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]
rt.musaIpcGetMemHandle.argtypes = [ctypes.POINTER(H), ctypes.c_void_p]
rt.musaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
rt.musaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
torch.zeros(8, device="musa:0")  # init context
p = ctypes.c_void_p()
print("malloc", rt.musaMalloc(ctypes.byref(p), 65536), hex(p.value))
print("memset", rt.musaMemset(p, 3, 65536))
h = H()
print("get", rt.musaIpcGetMemHandle(ctypes.byref(h), p))
o = ctypes.c_void_p()
print("open", rt.musaIpcOpenMemHandle(ctypes.byref(o), h, 0))
