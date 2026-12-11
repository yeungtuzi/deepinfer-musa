#!/usr/bin/env python3
"""T3 probe A — PRB-03 (mcc C++20 + ABI), PRB-04 (torch.cuda symbol
coverage), PRB-05 (IPC / HostRegister). Run inside container deepinfer-musa
after `source scripts/env_musa.sh`. Producer side doubles as launcher for the
IPC consumer subprocess (--ipc-consume)."""
import ctypes
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, ".build")
ROOT = "/h/deepinfer-musa"


def sec(title):
    print(f"\n=== {title} ===", flush=True)


def prb03():
    sec("PRB-03 mcc C++20 + ABI")
    ver = subprocess.run(["mcc", "--version"], capture_output=True, text=True)
    print("mcc --version:", (ver.stdout + ver.stderr).strip().splitlines()[0])
    import pybind11
    import sysconfig
    inc_pp = pybind11.get_include()
    inc_py = sysconfig.get_paths()["include"]
    cpp = r"""
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <span>
#include <vector>
namespace py = pybind11;
template <typename T> concept Addable = requires(T a, T b) { a + b; };
template <Addable T> T span_sum(std::span<const T> s) {
  T t{}; for (auto v : s) t += v; return t;
}
#define PRB_STR2(x) #x
#define PRB_STR(x) PRB_STR2(x)
PYBIND11_MODULE(probe_abi, m) {
#ifdef __GLIBCXX_USE_CXX11_ABI
  m.attr("cxx11_abi") = 1;
#else
  m.attr("cxx11_abi") = 0;
#endif
#ifdef _GLIBCXX_USE_CXX11_ABI
  m.attr("abi_macro") = PRB_STR(_GLIBCXX_USE_CXX11_ABI);
#else
  m.attr("abi_macro") = "undef";
#endif
  m.def("span_sum", [](std::vector<int64_t> v) { return span_sum(std::span<const int64_t>(v)); });
}
"""
    os.makedirs(BUILD, exist_ok=True)
    src = os.path.join(BUILD, "probe_abi.cpp")
    so = os.path.join(BUILD, "probe_abi.so")
    with open(src, "w") as f:
        f.write(cpp)
    cmd = ["mcc", "-std=c++20", "-D_GLIBCXX_USE_CXX11_ABI=1", "-O1", "-shared",
           "-fPIC", f"-I{inc_pp}", f"-I{inc_py}", src, "-o", so]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("compile rc:", r.returncode)
    if r.returncode != 0:
        print(r.stderr[-800:])
        return
    ldd = subprocess.run(["ldd", so], capture_output=True, text=True)
    std = [l.strip() for l in ldd.stdout.splitlines() if "stdc++" in l or "c++" in l]
    print("std lib:", std)
    sys.path.insert(0, BUILD)
    import probe_abi
    print("import ok; cxx11_abi =", probe_abi.cxx11_abi,
          "; abi_macro =", probe_abi.abi_macro,
          "; span_sum([1..5]) =", probe_abi.span_sum([1, 2, 3, 4, 5]))


def prb04():
    sec("PRB-04 torch.cuda symbol coverage")
    import torch
    import torch_musa  # patches torch.cuda
    syms = sorted({
        line.split("torch.cuda.")[1]
        for line in subprocess.run(
            ["grep", "-rhoE", r"torch\.cuda\.[A-Za-z_][A-Za-z0-9_]*",
             f"{ROOT}/deepinfer", f"{ROOT}/deep_cluster", f"{ROOT}/csrc",
             f"{ROOT}/examples", f"{ROOT}/setup.py"],
            capture_output=True, text=True).stdout.splitlines()
    })
    print(f"upstream tree: {len(syms)} unique torch.cuda.* symbols")
    gaps = []
    for s in syms:
        on_cuda = hasattr(torch.cuda, s)
        on_musa = hasattr(torch.musa, s)
        if not on_cuda and not on_musa:
            gaps.append(s)
        print(f"  {s:32s} torch.cuda={on_cuda!s:5s} torch.musa={on_musa!s:5s}")
    print("GAPS (neither side):", gaps or "none")
    print("device_count:", torch.musa.device_count())


def _ipc_consume(b64):
    """Consumer half of the dual-process IPC test: rebuild the producer's
    device tensor via torch_musa storage IPC and verify contents."""
    import base64
    import pickle
    import torch
    import torch_musa
    info = pickle.loads(base64.b64decode(b64))
    print("consumer: share info len =", len(info), "device =", info[0],
          "nbytes =", info[2])
    # raw runtime path (record): musaIpcOpenMemHandle on the wrapped handle
    rt = ctypes.CDLL("/usr/local/musa/lib/libmusart.so")

    class H(ctypes.Structure):
        _fields_ = [("r", ctypes.c_char * 64)]

    rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H,
                                        ctypes.c_uint]
    h = H()
    ctypes.memmove(h, info[1][:64], 64)
    opened = ctypes.c_void_p()
    rc_raw = rt.musaIpcOpenMemHandle(ctypes.byref(opened), h, ctypes.c_uint(0))
    print("consumer: raw musaIpcOpenMemHandle rc =", rc_raw,
          "(1 = MUSA_ERROR_INVALID_VALUE)")
    # torch storage path
    st = torch.musa.UntypedStorage._new_shared_musa(*info)
    t2 = torch.empty(0, dtype=torch.float32, device="musa:0").set_(st)
    ok = bool(torch.all(t2 == 3.0).item())
    print("consumer: torch storage IPC verify(all==3.0):", ok)
    print("CONSUMER_OK" if ok else "CONSUMER_FAIL")


def prb05():
    sec("PRB-05 IPC / HostRegister")
    rt = ctypes.CDLL("/usr/local/musa/lib/libmusart.so")
    for name in ("musaHostRegister", "musaIpcGetMemHandle", "musaIpcOpenMemHandle",
                 "musaMemcpy", "musaMalloc"):
        print(f"  libmusart.{name}: {'found' if hasattr(rt, name) else 'MISSING'}")
    hdr = subprocess.run(["grep", "-n", "-E",
                          r"MUSARTAPI musa(IpcGetMemHandle|IpcOpenMemHandle|HostRegister)\(",
                          "/usr/local/musa/include/musa_runtime_api.h"],
                         capture_output=True, text=True)
    print("header decls:", hdr.stdout.strip() or "(none matched)")
    import torch
    t = torch.full((4096,), 3.0, dtype=torch.float32, device="musa:0")
    h = (ctypes.c_ubyte * 64)()
    rc = rt.musaIpcGetMemHandle(h, ctypes.c_void_p(t.data_ptr()))
    print(f"  musaIpcGetMemHandle rc={rc}")
    hp = torch.empty(1024, dtype=torch.float32)  # host buffer
    rc2 = rt.musaHostRegister(ctypes.c_void_p(hp.data_ptr()),
                              ctypes.c_size_t(hp.numel() * 4), ctypes.c_uint(0))
    print(f"  musaHostRegister(pageable host buf) rc={rc2}")
    if rc == 0:
        import base64
        import pickle
        # producer-side torch handle for the dual-process test
        info = t.untyped_storage()._share_musa_()
        b64 = base64.b64encode(pickle.dumps(info)).decode()
        r = subprocess.run([sys.executable, "-u", os.path.abspath(__file__),
                            "--ipc-consume", b64],
                           capture_output=True, text=True, timeout=80)
        print(r.stdout.strip())
        if r.returncode != 0:
            print("consumer stderr:", r.stderr[-600:])


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--ipc-consume":
        _ipc_consume(sys.argv[2])
        sys.exit(0)
    prb03()
    prb04()
    prb05()
