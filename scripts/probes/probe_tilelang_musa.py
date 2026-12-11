#!/usr/bin/env python3
"""PRB-16 — does tilelang 0.1.15 natively support a MUSA target? (read-only probe)

Container deepinfer-musa (worker32093):
    source /h/deepinfer-musa/scripts/env_musa.sh && ulimit -c 0
    python3 scripts/probes/probe_tilelang_musa.py               # full report
    python3 scripts/probes/probe_tilelang_musa.py --probe NAME  # single child probe

Probes: det:<t> = determine_target(t), t in musa|dict-musa|cuda|hip|ascend|metal|
llvm|auto (dict-musa = {"kind": "musa"}); kinds = tvm Target.list_kinds();
var:<v> = compile elementwise(4096) + matmul 64x64x64 fp16 under target variant
v (cuda|musa|dict-musa|env-musa|env-cuda|llvm|auto; env-* set
TILELANG_DEFAULT_TARGET before import, jit target=None), run on torch.musa
tensors, cross-check torch. The cuda path can SIGABRT (libstub_cudart), so each
probe runs as a child; the parent records rc + stderr tail on non-zero rc.

No ``from __future__ import annotations`` here on purpose: tilelang 0.1.15
evaluates prim_func signatures eagerly and rejects lazy forward references
("Forward references must evaluate to types. Got buffer.").
"""
import os
import pathlib
import re
import shutil
import subprocess
import sys

DETS = ["musa", "dict-musa", "cuda", "hip", "ascend", "metal", "llvm", "auto"]
VARS = ["cuda", "musa", "dict-musa", "env-musa", "env-cuda", "llvm", "auto"]


def _target_arg(name: str):
    return {"cuda": "cuda", "musa": "musa", "dict-musa": {"kind": "musa"},
            "llvm": "llvm"}.get(name)  # env-* / auto -> None (env/default path)


def probe_det(name: str) -> None:
    t = {"dict-musa": {"kind": "musa"}}.get(name, name)
    import tilelang
    from tilelang.backend.target import determine_target
    from tilelang.contrib import nvcc
    print(f"CUDA_HOME={nvcc.CUDA_HOME!r}", flush=True)
    if name == "cuda":
        print("ENTER determine_target('cuda')", flush=True)
    try:
        r = determine_target(t)
        print(f"RESULT det:{name} OK {type(r).__name__} {str(r)[:110]}", flush=True)
    except BaseException as e:
        print(f"RESULT det:{name} FAIL {type(e).__name__}: {str(e)[:150]}", flush=True)


def probe_kinds() -> None:
    import tilelang  # noqa: F401  (vendored tvm lands on sys.modules)
    from tvm.target import Target
    print(f"RESULT kinds {Target.list_kinds()}", flush=True)


def _kernels(target, alloc_out: bool):
    import tilelang
    from tilelang import language as T

    @tilelang.jit(out_idx=[2] if alloc_out else None, target=target)
    def mm(M: int, N: int, K: int, bM: int, bN: int, bK: int):
        @T.prim_func
        def main(A: T.Tensor((M, K), T.float16), B: T.Tensor((K, N), T.float16),
                 C: T.Tensor((M, N), T.float32)):
            with T.Kernel(T.ceildiv(N, bN), T.ceildiv(M, bM), threads=128) as (bx, by):
                As = T.alloc_shared((bM, bK), T.float16)
                Bs = T.alloc_shared((bK, bN), T.float16)
                Cl = T.alloc_fragment((bM, bN), T.float32)
                T.clear(Cl)
                for ko in T.Pipelined(T.ceildiv(K, bK), num_stages=2):
                    T.copy(A[by * bM, ko * bK], As)
                    T.copy(B[ko * bK, bx * bN], Bs)
                    T.gemm(As, Bs, Cl)
                T.copy(Cl, C[by * bM, bx * bN])
        return main

    @tilelang.jit(out_idx=[1] if alloc_out else None, target=target)
    def ew(n: int):
        @T.prim_func
        def main(A: T.Tensor((n,), T.float16), B: T.Tensor((n,), T.float16)):
            with T.Kernel(T.ceildiv(n, 128), threads=128) as bx, T.Parallel(128) as tx:
                i = bx * 128 + tx
                if i < n:
                    B[i] = A[i] * 2.0
        return main

    return mm, ew


def _err(e: BaseException) -> str:
    s = str(e).strip().splitlines()
    return f"{type(e).__name__}: {(s[0] if s else '')[:140]}"


def probe_var(name: str) -> None:
    if name == "env-musa":
        os.environ["TILELANG_DEFAULT_TARGET"] = "musa"
    elif name == "env-cuda":
        os.environ["TILELANG_DEFAULT_TARGET"] = "cuda"
    target = _target_arg(name)
    import torch
    import tilelang
    dev = "musa" if torch.musa.is_available() else "cpu"
    print(f"tilelang={tilelang.__version__} torch={torch.__version__} dev={dev}", flush=True)

    def _arange(n, mod, scale=1.0):
        return ((torch.arange(n, device=dev, dtype=torch.float32) % mod)
                * scale / mod).to(torch.float16)

    for alloc in (True, False):
        tag = "alloc" if alloc else "explicit"
        try:
            mm, ew = _kernels(target, alloc)
        except BaseException as e:
            print(f"RESULT var:{name}/{tag} STAGE=factories FAIL {_err(e)}", flush=True)
            continue
        k_mm = k_ew = None
        try:
            k_mm = mm(64, 64, 64, 64, 64, 32)
            print(f"STAGE {tag}/mm-compile OK artifact={type(k_mm).__module__}"
                  f".{type(k_mm).__name__}", flush=True)
            try:
                src = [l.strip()[:76] for l in k_mm.get_kernel_source().splitlines()
                       if l.strip()][:5]
                print(f"STAGE {tag}/mm-source: {' | '.join(src)}", flush=True)
            except BaseException as e:
                print(f"STAGE {tag}/mm-source FAIL {_err(e)}", flush=True)
        except BaseException as e:
            print(f"RESULT var:{name}/{tag} STAGE=mm-compile FAIL {_err(e)}", flush=True)
        try:
            k_ew = ew(4096)
            print(f"STAGE {tag}/ew-compile OK artifact={type(k_ew).__module__}"
                  f".{type(k_ew).__name__}", flush=True)
        except BaseException as e:
            print(f"RESULT var:{name}/{tag} STAGE=ew-compile FAIL {_err(e)}", flush=True)
        if k_mm is not None:
            try:
                for s, (mod1, mod2) in ((1, (17, 23)), (2, (31, 13))):
                    A = _arange(64 * 64, mod1)
                    B = _arange(64 * 64, mod2)
                    ref = A.float() @ B.float()
                    C = k_mm(A, B) if alloc else None
                    if not alloc:
                        C = torch.empty(64, 64, device=dev, dtype=torch.float32)
                        k_mm(A, B, C)
                    d = (C.float() - ref).abs().max().item()
                    cos = torch.nn.functional.cosine_similarity(
                        C.float().flatten(), ref.flatten(), dim=0).item()
                    print(f"RUN {tag}/mm set{s} out={C.device} maxdiff={d:.3e}"
                          f" cos={cos:.6f}", flush=True)
            except BaseException as e:
                print(f"RESULT var:{name}/{tag} STAGE=mm-run FAIL {_err(e)}", flush=True)
        if k_ew is not None:
            try:
                a = _arange(4096, 251)
                if alloc:
                    b = k_ew(a)
                else:
                    b = torch.empty(4096, device=dev, dtype=torch.float16)
                    k_ew(a, b)
                ref = a * 2.0
                d = (b.float() - ref.float()).abs().max().item()
                print(f"RUN {tag}/ew out={b.device} maxdiff={d:.3e}"
                      f" bitwise={bool(torch.equal(b, ref))}", flush=True)
            except BaseException as e:
                print(f"RESULT var:{name}/{tag} STAGE=ew-run FAIL {_err(e)}", flush=True)
    print(f"DONE var:{name}", flush=True)


def _run_child(probe: str, timeout: int = 300):
    cmd = [sys.executable, pathlib.Path(__file__).resolve(), "--probe", probe]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def main_full() -> None:
    print("=" * 72)
    print("PRB-16 tilelang MUSA target probe (read-only)")
    import torch
    import tilelang
    print(f"tilelang {tilelang.__version__} @ {tilelang.__file__}")
    print(f"torch {torch.__version__}; cuda_avail={torch.cuda.is_available()}"
          f" musa_avail={torch.musa.is_available()}"
          f" musa_count={torch.musa.device_count()}")
    try:
        p = torch.musa.get_device_properties(0)
        print(f"musa dev0: {p.name} {p.total_memory / 2**30:.1f} GiB")
    except BaseException as e:
        print(f"musa dev0 FAIL {_err(e)}")
    print(f"nvcc on PATH: {shutil.which('nvcc')}; MUSA_HOME={__import__('os').environ.get('MUSA_HOME')}")
    try:
        from tilelang.backend import target as tt
        print("detectors:", sorted(tt._TARGET_DETECTORS))
        print("normalizers:", sorted(tt._TARGET_NORMALIZERS))
    except BaseException as e:
        print(f"registry FAIL {_err(e)}")
    try:
        from tilelang.env import env as _env
        print(f"env.get_default_target(): {_env.get_default_target()!r}")
    except BaseException as e:
        print(f"env default FAIL {_err(e)}")
    pkg = pathlib.Path(tilelang.__file__).parent
    pat = re.compile(r"musa|mtgpu|mp_31", re.I)
    n_files = n_hit_files = n_lines = 0
    for f in sorted(pkg.rglob("*.py")):
        if "__pycache__" in f.parts:
            continue
        n_files += 1
        hits = sum(1 for l in f.read_text(errors="ignore").splitlines() if pat.search(l))
        if hits:
            n_hit_files += 1
            n_lines += hits
    print(f"static scan: {n_files} .py files; musa|mtgpu|mp_31 in {n_hit_files} files"
          f" ({n_lines} lines)")
    print("backend-ish dirs:", sorted(d.name for d in pkg.iterdir()
                                     if d.is_dir() and not d.name.startswith(("_", "."))))
    print("=" * 72)
    for p in [f"det:{d}" for d in DETS] + ["kinds"] + [f"var:{v}" for v in VARS]:
        print(f"\n--- {p} ---", flush=True)
        try:
            cp = _run_child(p)
        except subprocess.TimeoutExpired:
            print("  CHILD TIMEOUT")
            continue
        for line in cp.stdout.splitlines():
            print("  " + line[:200], flush=True)
        if cp.returncode != 0:
            tail = [l for l in cp.stderr.splitlines() if l.strip()][-2:]
            print(f"  [child rc={cp.returncode}] " + " | ".join(t[:150] for t in tail),
                  flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--probe":
        _p = sys.argv[2]
        if _p == "kinds":
            probe_kinds()
        elif _p.startswith("det:"):
            probe_det(_p[4:])
        elif _p.startswith("var:"):
            probe_var(_p[4:])
        else:
            print(f"unknown probe {_p}")
    else:
        main_full()
