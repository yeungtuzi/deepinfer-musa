import ctypes, torch, torch_musa
rt = ctypes.CDLL(chr(47)+chr(117)+chr(115)+chr(114)+chr(47)+chr(108)+chr(111)+chr(99)+chr(97)+chr(108)+chr(47)+chr(109)+chr(117)+chr(115)+chr(97)+chr(47)+chr(108)+chr(105)+chr(98)+chr(47)+chr(108)+chr(105)+chr(98)+chr(109)+chr(117)+chr(115)+chr(97)+chr(114)+chr(116)+chr(46)+chr(115)+chr(111))
class H(ctypes.Structure): _fields_ = [(chr(114), ctypes.c_char * 64)]
rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]
t = torch.full((4096,), 3.0, device=chr(109)+chr(117)+chr(115)+chr(97)+:0)
info = t.untyped_storage()._share_musa_()
h = H(); ctypes.memmove(ctypes.byref(h), info[1][:64], 64)
o = ctypes.c_void_p()
print(chr(65), rt.musaIpcOpenMemHandle(ctypes.byref(o), h, 0))
