# T4 dependency acceptance: per-dependency import table + torch 2.9.1 shim behaviour.
# Usage (container): source scripts/env_musa.sh && PYTHONPATH=. python3 scripts/probes/t4_dep_check.py
# Recorded output: docs/musa/T4_DEPS_LOG.md
import importlib, sys, traceback

ROWS = [
    ("einops", "einops"), ("posix_ipc", "posix_ipc"), ("pyzmq", "zmq"),
    ("orjson", "orjson"), ("xgrammar", "xgrammar"), ("tilelang", "tilelang"),
    ("tile-kernels", "tile_kernels"), ("numpy", "numpy"), ("torch", "torch"),
    ("torch_musa", "torch_musa"), ("typing_extensions", "typing_extensions"),
]
print(f"python {sys.version.split()[0]}")
ok = 0
for name, mod in ROWS:
    try:
        m = importlib.import_module(mod)
        v = getattr(m, "__version__", "-")
        print(f"{name:<18} ok    {mod:<18} {v}")
        ok += 1
    except Exception as e:  # noqa: BLE001
        print(f"{name:<18} FAIL  {mod:<18} {type(e).__name__}: {str(e).splitlines()[0][:110]}")
print(f"deps: {ok}/{len(ROWS)} ok")

print("\n--- shim: deepinfer.musa_ops.py_torch_compat ---")
from deepinfer.musa_ops import py_torch_compat as c

print("typing_compat:", c.typing_compat.Self is not None, hasattr(c.typing_compat, "override"))
pt = c.pytree()
print("pytree:", pt.pytree.__name__, "| torch.utils.pytree set:", hasattr(sys.modules["torch"].utils, "pytree"))
import torch
a = torch.randn(4, 4, device="musa", dtype=torch.bfloat16)
b = torch.randn(4, 4, device="musa", dtype=torch.bfloat16)
sa, sb = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn)
try:
    out = c.scaled_mm(sa, sb, torch.ones(1, device="musa", dtype=torch.float32),
                      torch.ones(1, device="musa", dtype=torch.float32))
    print("scaled_mm:", tuple(out.shape), out.dtype, "sum=", float(out.float().sum()))
except Exception as e:  # noqa: BLE001
    print("scaled_mm: raised", type(e).__name__, str(e).splitlines()[0][:120])
print("npu stub:", c.npu_stub().is_available(), c.npu_stub().Stream().cuda_stream)
try:
    c.npu_stub().set_device(0)
except RuntimeError as e:
    print("npu stub set_device -> RuntimeError (expected):", str(e)[:70])
print("xgrammar_installed:", c.XGRAMMAR_INSTALLED)
if not c.XGRAMMAR_INSTALLED:
    st = c.xgrammar_stub()
    print("stub import ok, attr access:", end=" ")
    try:
        st.CompiledGrammar
    except ImportError as e:
        print("ImportError (expected):", str(e)[:80])
print("install():", {k: (v if not hasattr(v, "__dict__") else "obj") for k, v in c.install().items()})
print("\n--- torch.musa smoke ---")
s = torch.randn(4, device="musa").sum()
print("torch.randn(4, device='musa').sum() =", float(s))
