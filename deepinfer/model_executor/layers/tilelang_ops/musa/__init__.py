"""MUSA pure-PyTorch fallback backend for ``tilelang_ops``.

Loaded dynamically by ``deepinfer.model_executor.layers.tilelang_ops.ops`` via
``pkgutil.iter_modules`` when ``PLATFORM.tilelang_ops_backend == "musa"``.
Never imports ``tilelang`` (PRB-16: no MUSA target; ``target="cuda"`` SIGABRTs).
"""

BACKEND_NAME = "musa"
