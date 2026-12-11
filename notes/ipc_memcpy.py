import ctypes, torch, torch_musa
rt = ctypes.CDLL("/usr/local/musa/lib/libmusart.so")
class H(ctypes.Structure): _fields_ = [("r", ctypes.c_char * 64)]
rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]
rt.musaIpcGetMemHandle.argtypes = [ctypes.POINTER(H), ctypes.c_void_p]
t = torch.full((4096,), 3.0, device="musa:0")
u = torch.zeros(4096, device="musa:0")
print("torch D2D:", bool(torch.all(torch.cat([u]) == 0).item()))
rt.musaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
print("musaMemcpy D2D rc", rt.musaMemcpy(ctypes.c_void_p(u.data_ptr()), ctypes.c_void_p(t.data_ptr()), 4096*4, 3))
h = H(); rt.musaIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(t.data_ptr()))
o = ctypes.c_void_p()
r = rt.musaIpcOpenMemHandle(ctypes.byref(o), h, 0)
print("open rc", r)
print("torch after:", bool(torch.all(torch.cat([u]) == 3).item()))
print("musaMemcpy after rc", rt.musaMemcpy(ctypes.c_void_p(u.data_ptr()), ctypes.c_void_p(t.data_ptr()), 4096*4, 3))
