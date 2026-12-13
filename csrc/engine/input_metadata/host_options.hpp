#pragma once

// Host ("pinned") allocation options, platform aware.
//
// The CUDA path asks the caching allocator for pinned host memory so that the per-step
// sampling metadata (selected indices, temperatures/top_p/top_k, MTP bookkeeping) can be
// H2D-copied asynchronously. On MUSA the `_C` extension is linked against a torch build
// without CUDA support, so `TensorOptions::pinned_memory(true)` throws
//   RuntimeError: PyTorch is not linked with support for cuda devices
// at allocation time. The MUSA platform pins host ranges through `musaHostRegister`
// instead (PlatformMusa.pin_host_memory / utils::host_register), which is a separate,
// explicit step.
//
// This round only stops the crash: on MUSA the tensors are plain pageable host memory.
// TODO(T13R): register them explicitly via musaHostRegister after allocation where the
// EPLB / sampling H2D path actually needs the pin (see docs/musa/T13R_PINNED.md).

#include <torch/extension.h>

#include <cstdlib>
#include <cstring>

namespace deepinfer::hostopts {

// MUSA counterpart of cuda_utils.hpp get_default_device(), which answers torch::kCUDA unless
// WITH_NPU is defined. prepare_sample.cpp copies every sampling buffer to it; on this torch
// build a CUDA-typed target is rejected, so the MUSA translation units use this one instead.
// Only MUSA builds include this header; CUDA/Ascend keep cuda_utils.hpp.
inline torch::Device get_default_device() { return torch::kPrivateUse1; }

inline bool musa_accelerator() {
    const char *a = std::getenv("DEEPINFER_ACCELERATOR");
    return a != nullptr && std::strcmp(a, "musa") == 0;
}

inline torch::TensorOptions host_pinned(torch::ScalarType dtype) {
    auto opts = torch::TensorOptions(dtype);
    if (musa_accelerator()) {
        return opts; // no CUDA in this torch build: pageable host memory
    }
    return opts.pinned_memory(true);
}

// H2D copy with an explicit dtype and device. tensor.to(device) in the extension yields a tensor
// whose scalar type reads back as undefined on this build (sampler then fails with
// "expected scalar type Int but found UNKNOWN_SCALAR"), so the dtype is carried over by hand.
inline torch::Tensor host_to_device(const torch::Tensor &t) {
    auto moved = torch::empty(t.sizes(), t.options().device(get_default_device()));
    moved.copy_(t, /*non_blocking=*/true);
    return moved;
}

} // namespace deepinfer::hostopts
