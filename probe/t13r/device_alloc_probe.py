"""T13R probe: does the default device seen by an extension depend on the arithmetic around
torch::empty? (Answer for this build: no -- every case below yields cpu; the T13R failure came
from cuda_utils.hpp get_default_device(), which answers kCUDA unless WITH_NPU is defined.)

Background (evidence: docs/musa/T13R_PINNED.md): prepare_sampler_inputs allocates a host CPU
tensor and the ATen call inside it still fails with "PyTorch is not linked with support for
cuda devices", i.e. the allocation device resolves to PrivateUse1. The same source builds and
runs on CUDA. This probe narrows down which construct, executed in an extension *before* a
torch::empty, reproduces that.

Each case: run the construct, then torch::empty({1}) with no device, and report the device.
Reference cases: PyTorch-native ops (torch.tensor / pin_memory) always give "cpu" here.
"""
import os

os.environ["CXX"] = "mcc"  # single toolchain; the constructs under test are plain C++

import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <cmath>
#include <cstring>
#include <cstdint>

static std::string dev_name(double v) {
    auto t = torch::empty({1}, torch::TensorOptions(torch::kInt32));
    return t.device().str();
}

static py::dict case_ratio(double a, double b) { py::dict d; d["dev"] = dev_name(a / b); return d; }
static py::dict case_div_int(double a, double b) { py::dict d; d["dev"] = dev_name(static_cast<double>(static_cast<int>(a / b))); return d; }
static py::dict case_mod(double a, double b) { py::dict d; d["dev"] = dev_name(std::fmod(a, b)); return d; }
static py::dict case_fdiv(double a, double b) { py::dict d; d["dev"] = dev_name(std::floor(a / b)); return d; }
static py::dict case_static(double a, double b) { static const double q = a / b; py::dict d; d["dev"] = dev_name(q); return d; }
static py::dict case_zero() { py::dict d; d["dev"] = dev_name(0.0); return d; }
static py::dict case_cast0() { py::dict d; d["dev"] = dev_name(static_cast<double>(0)); return d; }
static py::dict case_size() { py::dict d; d["dev"] = dev_name(static_cast<double>(std::size_t{0})); return d; }
"""

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CASES = ["case_zero", "case_cast0", "case_size", "case_ratio", "case_div_int", "case_mod", "case_fdiv", "case_static"]
build = os.path.join(ROOT, "build", "t13r_devcase")
os.makedirs(build, exist_ok=True)
mod = load_inline(name="t13r_devcase", cpp_sources=SRC, functions=CASES,
                  extra_cflags=["-O2", "-std=c++17", "-stdlib=libstdc++"], build_directory=build, verbose=False)

bad = []
for name in CASES:
    fn = getattr(mod, name)
    got = dict(fn()) if name in ("case_zero", "case_cast0", "case_size") else dict(fn(4.0, 3.0))
    dev = got.get("dev")
    flag = "PASS" if dev == "cpu" else "FAIL"
    if dev != "cpu":
        bad.append((name, dev))
    print(f"{flag} {name}: empty() device={dev}")
print("DEVCASE OK" if not bad else "DEVCASE FAIL: " + ", ".join(f"{n}->{d}" for n, d in bad))
raise SystemExit(0 if not bad else 1)
