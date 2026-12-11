#pragma once

#include <cstdint>
#include <optional>
#include <utility>

#include <musa_runtime_api.h>
#include <torch/extension.h>

namespace py = pybind11;

namespace deepinfer::cuda::utils {

std::optional<torch::Tensor> alloc_tensor(ssize_t size);
std::optional<torch::Tensor> import_ipc_tensor(py::bytes data);
py::bytes export_ipc_tensor(size_t ptr, ssize_t nbytes);
void pymodule_init(pybind11::module &m);

void cuda_copy_async(void *dst, void *src, size_t size, uint64_t stream);
uint64_t get_current_stream();

bool host_register(size_t ptr, size_t nbytes, unsigned int flags = 0);
bool host_unregister(size_t ptr);
int host_register_last_error();

inline torch::Device get_default_device() { return torch::kPrivateUse1; }

template <typename Deleter>
inline torch::Tensor make_from_blob(void *ptr, at::IntArrayRef sizes, Deleter deleter, const at::TensorOptions &options) {
    if (options.device().is_privateuseone() && !options.device().has_index()) {
        int dev = 0;
        (void)musaGetDevice(&dev);
        auto resolved = options.device(torch::Device(torch::kPrivateUse1, static_cast<c10::DeviceIndex>(dev)));
        return torch::from_blob(ptr, sizes, std::move(deleter), resolved);
    }
    return torch::from_blob(ptr, sizes, std::move(deleter), options);
}

} // namespace deepinfer::cuda::utils

using deepinfer::cuda::utils::get_default_device;
