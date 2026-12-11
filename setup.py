# SPDX-License-Identifier: Apache-2.0
# Derived from vLLM; modified by DeepSeek.

import os
import sysconfig
from typing import Any

import setuptools
import torch
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension
from setuptools.command.build_ext import build_ext as _setuptools_build_ext

from deep_cluster.hardware import accelerator_kind

IS_NPU = accelerator_kind() == "ascend"
# MUSA (MTT S5000): torch.utils.cpp_extension cannot drive this toolchain (PRB-03:
# the device compiler is `mcc`, clang-based, not nvcc), so this backend compiles with
# a direct mcc invocation from a custom build_ext (MusaExtension below).
IS_MUSA = accelerator_kind() == "musa"

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# Extension configuration shared by the CUDA and NPU backends.
COMMON_COMPILE_FLAGS = ["-O2", "-std=c++20", "-Wno-deprecated-declarations"]
ABI_FLAG = "-D_GLIBCXX_USE_CXX11_ABI=1"
assert torch._C._GLIBCXX_USE_CXX11_ABI, "must use CXX11 ABI"

CXX_FLAGS = ["-g1", *COMMON_COMPILE_FLAGS, ABI_FLAG]
COMMON_SOURCES = [
    "csrc/pybind.cpp",
    "csrc/engine/pybind.cpp",
    "csrc/engine/pybind_sequence.cpp",
    "csrc/engine/pybind_scheduler.cpp",
    "csrc/engine/pybind_output.cpp",
    "csrc/engine/zos.cpp",
    "csrc/engine/input_metadata/block_load_plan.cpp",
    "csrc/engine/input_metadata/prepare_tensor_input_base.cpp",
    "csrc/engine/input_metadata/prepare_tensor_input_v4.cpp",
    "csrc/engine/prepare_sample.cpp",
    "csrc/graph_timer/pybind.cpp",
]
COMMON_LIBRARIES = ["pthread"]
INCLUDE_DIRS = [os.path.abspath("csrc")]

if IS_NPU:
    from torch_npu.utils.cpp_extension import NpuExtension  # pyright: ignore[reportMissingImports]

    deepinfer_extension = NpuExtension(
        name="deepinfer._C",
        sources=[
            *COMMON_SOURCES,
            "csrc/asc_utils.cpp",
            "csrc/graph_timer/graph_timer_asc.cpp",
        ],
        extra_compile_args={
            "cxx": [*CXX_FLAGS, "-fopenmp", "-fvisibility=hidden", "-DWITH_NPU"],
        },
        libraries=COMMON_LIBRARIES,
        include_dirs=INCLUDE_DIRS,
    )
elif IS_MUSA:
    # MUSA backend. Toolchain facts (PRB-03, docs/musa/PROBE_REPORT.md): mcc 5.1.0
    # (clang 14) compiles C++20 with -stdlib=libstdc++ (GCC 11, ABI=1) so its C++
    # mangling matches libtorch_cpu (T7a); pybind11 lives in site-packages and must be
    # passed explicitly with -I.
    MUSA_HOME = os.environ.get("MUSA_HOME") or "/usr/local/musa"
    MUSA_LIB_DIR = os.path.join(MUSA_HOME, "lib")

    def _pybind11_include() -> str:
        import pybind11

        return pybind11.get_include()

    def _torch_include_dirs() -> list[str]:
        # torch/extension.h pulls in python headers on its own; only include_paths() is reused.
        from torch.utils.cpp_extension import include_paths

        return list(include_paths())

    MUSA_STDLIB_FLAGS = ["-stdlib=libstdc++"]

    MUSA_SOURCES = [
        *COMMON_SOURCES,
        "csrc/musa/musa_utils.cpp",
        "csrc/musa/graph_timer_musa.cpp",
    ]
    # Link set validated in T6/T7a: libmusart/libmusa_python (MUSA runtime + Python bindings)
    # and torch_cpu/torch/torch_python; libstdc++ is linked automatically by mcc -stdlib=libstdc++.
    MUSA_LIBRARIES = ["musart", "musa_python", "torch_cpu", "torch", "torch_python"]

    _torch_lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")

    def _musa_python_dir() -> str:
        import torch_musa

        return os.path.join(os.path.dirname(torch_musa.__file__), "lib")

    # realpath: the extension directory sits under deepinfer/_so/, so relative rpaths
    # would be resolved from the wrong base directory.
    def _real_dir(path: str) -> str:
        """Absolute, symlink-free directory (rpaths are resolved from the .so location)."""
        return os.path.realpath(path)

    MUSA_LIBRARY_DIRS = [_real_dir(_torch_lib_dir), _real_dir(_musa_python_dir()), _real_dir(MUSA_LIB_DIR)]

    def _torch_musa_include_dirs() -> list[str]:
        # torch_musa ships its C++ headers inside the wheel (share/generated_cuda_compatible
        # carries the c10/musa + torch_musa headers, csrc carries torch_musa/csrc/core).
        import torch_musa

        root = os.path.dirname(torch_musa.__file__)
        candidates = [
            os.path.dirname(root),
            os.path.join(root, "share", "generated_cuda_compatible", "include"),
            os.path.join(root, "share", "generated_cuda_compatible"),
        ]
        return [_real_dir(p) for p in candidates if os.path.isdir(p)]

    MUSA_LINK_FLAGS = [
        *MUSA_STDLIB_FLAGS,
        "-shared",
        "-fPIC",
        "-fopenmp",
        "-Wl,-rpath," + _real_dir(MUSA_LIB_DIR),
        "-Wl,-rpath," + _real_dir(_torch_lib_dir),
        "-Wl,-rpath," + _real_dir(_musa_python_dir()),
    ]

    deepinfer_extension = setuptools.Extension(
        name="deepinfer._C",
        sources=MUSA_SOURCES,
        extra_compile_args={
            "cxx": [
                *[f for f in CXX_FLAGS if f != "-g1"],
                *MUSA_STDLIB_FLAGS,
                "-DFMT_HEADER_ONLY",
                "-fPIC",
                "-fvisibility=hidden",
                "-fopenmp",
                "-I" + _pybind11_include(),
                "-I" + sysconfig.get_paths()["include"],
            ],
        },
        libraries=MUSA_LIBRARIES,
        library_dirs=MUSA_LIBRARY_DIRS,
        include_dirs=[
            *INCLUDE_DIRS,
            *_torch_include_dirs(),
            *_torch_musa_include_dirs(),
            os.path.join(MUSA_HOME, "include"),
        ],
        language="c++",
        define_macros=[("TORCH_EXTENSION_NAME", "_C")],
    )

    class MusaBuildExt(_setuptools_build_ext):
        """Compile every source with mcc and link once into deepinfer/_C.cpython-*.so."""

        def run(self) -> None:  # noqa: D102
            self.force = True  # always relink with mcc; its up-to-date check is not used
            super().run()

        def build_extensions(self) -> None:  # noqa: D102
            import subprocess

            failures: list[str] = []
            compiler = os.environ.get("MUSA_MCC", "mcc")
            for ext in self.extensions:
                ext_path = self.get_ext_fullpath(ext.name)
                objects: list[str] = []
                for idx, src in enumerate(ext.sources):
                    obj = os.path.join(self.build_temp, "obj", "%02d_%s.o" % (idx, os.path.basename(src).rsplit(".", 1)[0]))
                    os.makedirs(os.path.dirname(obj), exist_ok=True)
                    cmd = [compiler, "-c", src, "-o", obj]
                    cmd += ext.extra_compile_args.get("cxx", [])
                    cmd += ["-I" + d for d in ext.include_dirs]
                    cmd += ["-D%s=%s" % (name, value) for name, value in ext.define_macros]
                    self.announce("mcc " + " ".join(cmd), level=2)
                    with open(obj + ".cmd", "w") as f:
                        f.write(" ".join(cmd) + "\n")
                    rc = subprocess.call(cmd)
                    if rc != 0:
                        failures.append(src)
                        continue
                    objects.append(obj)
                if failures:
                    raise setuptools.errors.PlatformError("mcc failed on: " + ", ".join(failures))
                os.makedirs(os.path.dirname(ext_path), exist_ok=True)
                link = [compiler, "-o", ext_path, *objects, *MUSA_LINK_FLAGS]
                link += ["-L" + d for d in ext.library_dirs]
                link += ["-l" + lib for lib in ext.libraries]
                self.announce("linking " + " ".join(link), level=2)
                if subprocess.call(link) != 0:
                    raise setuptools.errors.PlatformError("mcc link failed: " + ext_path)
else:
    conda_prefix = os.environ.get("CONDA_PREFIX") or os.environ.get("VIRTUAL_ENV")
    if not conda_prefix:
        raise RuntimeError("Neither CONDA_PREFIX nor VIRTUAL_ENV is set; a conda env or virtualenv is required to build.")

    deepinfer_extension = CUDAExtension(
        name="deepinfer._C",
        sources=[
            *COMMON_SOURCES,
            "csrc/cuda_utils.cpp",
            "csrc/graph_timer/graph_timer_cuda.cpp",
        ],
        extra_compile_args={
            "cxx": [*CXX_FLAGS, "-fvisibility=hidden"],
        },
        libraries=[*COMMON_LIBRARIES, "cuda"],
        library_dirs=[os.path.join(CUDA_HOME, "lib64", "stubs")],  # for libcuda.so
        include_dirs=INCLUDE_DIRS,
    )


def get_path(*filepath: str) -> str:
    return os.path.join(ROOT_DIR, *filepath)


def get_requirements() -> list[str]:
    """Get Python package dependencies from requirements.txt (comments and blank lines stripped)."""
    with open(get_path("requirements.txt")) as f:
        lines = (line.split("#", 1)[0].strip() for line in f)
        return [line for line in lines if line]


setuptools.setup(
    packages=setuptools.find_packages(include=("deepinfer", "deepinfer.*", "deep_cluster", "deep_cluster.*")),
    install_requires=get_requirements(),
    ext_modules=[deepinfer_extension],
    cmdclass={"build_ext": MusaBuildExt if IS_MUSA else BuildExtension},
)
