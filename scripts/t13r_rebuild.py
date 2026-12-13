"""T13R: incremental rebuild of deepinfer._C (two changed TUs + one mcc link).

`scripts/build.sh build` recompiles every TU (MusaBuildExt.run sets self.force = True),
which is ~40 min for a two-file change. Extending the translation unit list changes the
numeric object index an existing .o was built under, so build_ext must not be called
directly. Instead this script imports setup.py (needs DEEPINFER_ACCELERATOR=musa, which
build.sh / env_musa.sh set) and replays the exact compile and link argv that
MusaBuildExt.build_extensions would issue, for the TUs named on the command line.

Usage (inside container deepinfer-musa, repo root):
    DEEPINFER_ACCELERATOR=musa python3 scripts/t13r_rebuild.py [--full] [SRC ...]
    --full   delegate to scripts/build.sh build (full toolchain path)
    SRC...   sources to recompile (default: the two T13R files)
"""
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
BUILD_BASE = "build/musa-x86_64"


def load_extension():
    """Import setup.py for its extension spec, minus the trailing setuptools.setup() call.

    setup.py has no __main__ guard; trivially neutralising that call keeps the import free
    of side effects (egg_info rewrites deepinfer.egg-info/).
    """
    import types

    import setuptools

    saved = (sys.argv, setuptools.setup)
    sys.argv = ["setup.py"]
    setuptools.setup = lambda *a, **k: None
    try:
        os.chdir(REPO)  # setup.py resolves source paths relative to the repository root
        if REPO not in sys.path:
            sys.path.insert(0, REPO)  # setup.py imports deep_cluster.hardware
        mod = types.ModuleType("deepinfer_setup")
        mod.__file__ = os.path.join(REPO, "setup.py")
        with open(mod.__file__) as f:
            exec(compile(f.read(), mod.__file__, "exec"), mod.__dict__)
    finally:
        sys.argv, setuptools.setup = saved
    return mod


def main(argv):
    if "--full" in argv:
        sys.exit(subprocess.call(["bash", "scripts/build.sh", "build"]))
    targets = [a for a in argv if not a.startswith("--")]
    if not targets:
        targets = [
            "csrc/engine/prepare_sample.cpp",
            "csrc/engine/input_metadata/prepare_tensor_input_base.cpp",
            "csrc/engine/input_metadata/block_load_plan.cpp",
        ]
    mod = load_extension()
    ext = mod.deepinfer_extension
    compiler = os.environ.get("MUSA_MCC", "mcc")
    build_temp = os.path.join(BUILD_BASE, "temp.linux-x86_64-cpython-310")
    ext_path = os.path.join(BUILD_BASE, "lib.linux-x86_64-cpython-310", "deepinfer",
                            "_C.cpython-310-x86_64-linux-gnu.so")
    objects, t_cc, t_fix = [], 0.0, []
    for idx, src in enumerate(ext.sources):
        obj = os.path.join(build_temp, "obj", "%02d_%s.o" % (idx, os.path.basename(src).rsplit(".", 1)[0]))
        objects.append(obj)
        if src not in targets:
            continue
        if not os.path.exists(obj):
            # A previous run of this script failed before writing the object; rebuilding it
            # here is identical to what build_ext would do.
            print("[t13r] object %s absent, compiling it too" % os.path.basename(obj), flush=True)
            t_fix.append(src)
        cmd = [compiler, "-c", src, "-o", obj]
        cmd += ext.extra_compile_args.get("cxx", [])
        cmd += ["-I" + d for d in ext.include_dirs]
        cmd += ["-D%s=%s" % (n, v) for n, v in ext.define_macros]
        print("[t13r] mcc " + " ".join(cmd), flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd)
        t_cc += time.time() - t0
        if rc != 0:
            sys.exit(rc)
        print("[t13r]   -> %s %d B" % (obj, os.path.getsize(obj)), flush=True)
    missing = [o for o in objects if not os.path.exists(o)]
    if missing:
        sys.stderr.write("[t13r] %d objects missing, e.g. %s; run --full\n" % (len(missing), missing[0]))
        sys.exit(1)
    link = [compiler, "-o", ext_path, *objects, *mod.MUSA_LINK_FLAGS]
    link += ["-L" + d for d in ext.library_dirs]
    link += ["-l" + lib for lib in ext.libraries]
    print("[t13r] link objects=%d" % len(objects), flush=True)
    t0 = time.time()
    rc = subprocess.call(link)
    t_link = time.time() - t0
    if rc != 0:
        sys.exit(rc)
    so_dst = os.path.join("deepinfer", "_so", "musa-x86_64")
    os.makedirs(so_dst, exist_ok=True)
    for so in os.listdir(os.path.join(BUILD_BASE, "lib.linux-x86_64-cpython-310", "deepinfer")):
        if so.endswith(".so"):
            src = os.path.join(BUILD_BASE, "lib.linux-x86_64-cpython-310", "deepinfer", so)
            dst = os.path.join(so_dst, so)
            if os.path.lexists(dst):
                os.unlink(dst)
            os.symlink(os.path.relpath(os.path.abspath(src), os.path.abspath(so_dst)), dst)
    print("[t13r] recompiled=%s compile=%.1fs link=%.1fs total=%.1fs so=%d B mtime=%s" % (
        ",".join(os.path.basename(t) for t in targets), t_cc, t_link, t_cc + t_link,
        os.path.getsize(ext_path), time.strftime("%F %T", time.localtime(os.path.getmtime(ext_path)))), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
