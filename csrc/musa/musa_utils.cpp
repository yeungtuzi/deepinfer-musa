#include "musa_utils.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include <musa_runtime_api.h>
#include "torch_musa/csrc/core/MUSAStream.h"

namespace deepinfer::cuda::utils {

static thread_local int g_last_host_reg_err = 0;

static size_t round_up_page_size(size_t sz) {
    const size_t page_size = 4096;
    return (sz + page_size - 1) / page_size * page_size;
}

static size_t host_reg_max_bytes() {
    const char *env = std::getenv("DEEPINFER_MUSA_HOST_REG_MAX_BYTES");
    if (env && *env) {
        char *end = nullptr;
        unsigned long long v = std::strtoull(env, &end, 10);
        if (end != env && *end == '\0' && v > 0) {
            return static_cast<size_t>(v);
        }
    }
    return size_t{4ULL} << 30;
}

static void direct_musa_free(void *ptr) {
    if (!ptr) {
        return;
    }
    musaError_t rc = musaFree(ptr);
    if (rc != musaSuccess) {
        std::fprintf(stderr, "[musa_utils] musaFree(%p) failed: %s (rc=%d)\n", ptr, musaGetErrorString(rc), static_cast<int>(rc));
        (void)musaGetLastError();
    }
}

std::optional<torch::Tensor> alloc_tensor(ssize_t size) {
    if (size <= 0) {
        std::fprintf(stderr, "[musa_utils] alloc_tensor invalid size: %zd\n", size);
        return std::nullopt;
    }
    void *ptr = nullptr;
    musaError_t rc = musaMalloc(&ptr, round_up_page_size(static_cast<size_t>(size)));
    if (rc == musaSuccess && ptr != nullptr) {
        return {make_from_blob(
            ptr, {static_cast<int64_t>(size)}, direct_musa_free, at::TensorOptions().device(torch::kPrivateUse1).dtype(torch::kByte))};
    }
    std::fprintf(stderr, "[musa_utils] musaMalloc(size=%zd) failed: %s (rc=%d)\n", size, musaGetErrorString(rc), static_cast<int>(rc));
    (void)musaGetLastError();
    return std::nullopt;
}

std::optional<torch::Tensor> import_ipc_tensor(py::bytes /*data*/) {
    // Upstream caller: deepinfer/utils.py:47-70 (CudaIPCWrapper, only used by EPLB tests).
    // Never call musaIpcOpenMemHandle (returns rc=1 and corrupts device context).
    throw std::runtime_error(
        "MUSA IPC is unavailable (musaIpcOpenMemHandle returns rc=1 and corrupts device context); use POSIX shm + pinned H2D instead");
}

py::bytes export_ipc_tensor(size_t /*ptr*/, ssize_t /*nbytes*/) {
    // Upstream caller: deepinfer/utils.py:47-70 (CudaIPCWrapper, only used by EPLB tests).
    // Never call musaIpcGetMemHandle; MUSA IPC is disabled by design.
    throw std::runtime_error(
        "MUSA IPC is unavailable (musaIpcOpenMemHandle returns rc=1 and corrupts device context); use POSIX shm + pinned H2D instead");
}

void cuda_copy_async(void *dst, void *src, size_t size, uint64_t stream) {
    musaError_t rc = musaMemcpyAsync(dst, src, size, musaMemcpyDefault, reinterpret_cast<musaStream_t>(stream));
    TORCH_CHECK(rc == musaSuccess, "musaMemcpyAsync failed: ", musaGetErrorString(rc), " (rc=", static_cast<int>(rc), ")");
}

uint64_t get_current_stream() { return reinterpret_cast<uint64_t>(c10::musa::getCurrentMUSAStream().stream()); }

bool host_register(size_t ptr, size_t nbytes, unsigned int flags) {
    const size_t max_bytes = host_reg_max_bytes();
    if (ptr == 0 || nbytes == 0 || nbytes > max_bytes) {
        g_last_host_reg_err = static_cast<int>(musaErrorInvalidValue);
        std::fprintf(
            stderr, "[musa_utils] host_register rejected ptr=0x%zx nbytes=%zu (limit=%zu)\n", ptr, nbytes, max_bytes);
        return false;
    }
    musaError_t rc = musaHostRegister(reinterpret_cast<void *>(ptr), nbytes, flags);
    g_last_host_reg_err = static_cast<int>(rc);
    if (rc == musaSuccess) {
        return true;
    }
    (void)musaGetLastError();
    if (rc == musaErrorHostMemoryAlreadyRegistered) {
        return true;
    }
    std::fprintf(stderr, "[musa_utils] musaHostRegister(ptr=0x%zx, nbytes=%zu, flags=%u) failed: %s (rc=%d)\n",
        ptr, nbytes, flags, musaGetErrorString(rc), static_cast<int>(rc));
    return false;
}

bool host_unregister(size_t ptr) {
    if (ptr == 0) {
        g_last_host_reg_err = static_cast<int>(musaErrorInvalidValue);
        return false;
    }
    musaError_t rc = musaHostUnregister(reinterpret_cast<void *>(ptr));
    g_last_host_reg_err = static_cast<int>(rc);
    if (rc == musaSuccess) {
        return true;
    }
    (void)musaGetLastError();
    if (rc == musaErrorHostMemoryNotRegistered) {
        return true;
    }
    std::fprintf(stderr, "[musa_utils] musaHostUnregister(ptr=0x%zx) failed: %s (rc=%d)\n",
        ptr, musaGetErrorString(rc), static_cast<int>(rc));
    return false;
}

int host_register_last_error() { return g_last_host_reg_err; }

void pymodule_init(pybind11::module &m) {
    m.def("alloc_tensor", &deepinfer::cuda::utils::alloc_tensor,
         "Allocate a 1D byte tensor on MUSA via musaMalloc, bypassing torch caching allocator.", py::arg("size"))
        .def("export_ipc_tensor", &deepinfer::cuda::utils::export_ipc_tensor,
            "Disabled on MUSA (throws RuntimeError; use POSIX shm + pinned H2D).", py::arg("ptr"), py::arg("nbytes"))
        .def("import_ipc_tensor", &deepinfer::cuda::utils::import_ipc_tensor,
            "Disabled on MUSA (throws RuntimeError; use POSIX shm + pinned H2D).", py::arg("data"))
        .def("host_register", &deepinfer::cuda::utils::host_register,
            "Register host memory via musaHostRegister; returns False on error/threshold breach.",
            py::arg("ptr"), py::arg("nbytes"), py::arg("flags") = 0)
        .def("host_unregister", &deepinfer::cuda::utils::host_unregister,
            "Unregister host memory via musaHostUnregister; returns False on error.", py::arg("ptr"))
        .def("host_register_last_error", &deepinfer::cuda::utils::host_register_last_error,
            "Return last musaError_t code from host_register/host_unregister.");
}

} // namespace deepinfer::cuda::utils
