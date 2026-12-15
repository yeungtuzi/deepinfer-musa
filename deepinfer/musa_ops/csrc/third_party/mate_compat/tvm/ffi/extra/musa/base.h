#pragma once

// Minimal zero-dependency shim replacing TVM FFI headers required by vendored MATE headers.
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>

#include <musa.h>
#include <musa_runtime.h>

namespace deepinfer_mate_compat {
struct ThrowStream {
  std::ostringstream oss;
  [[noreturn]] ~ThrowStream() noexcept(false) { throw std::runtime_error(oss.str()); }
  template <typename T>
  ThrowStream& operator<<(const T& val) {
    oss << val;
    return *this;
  }
};
struct CheckStream {
  bool ok;
  std::ostringstream oss;
  explicit CheckStream(bool ok_, const char* expr) : ok(ok_) {
    if (!ok) oss << "MATE check failed (" << expr << "): ";
  }
  ~CheckStream() noexcept(false) {
    if (!ok) throw std::runtime_error(oss.str());
  }
  template <typename T>
  CheckStream& operator<<(const T& val) {
    if (!ok) oss << val;
    return *this;
  }
};
}  // namespace deepinfer_mate_compat

#define TVM_FFI_THROW(ErrType) ::deepinfer_mate_compat::ThrowStream()
#define TVM_FFI_ICHECK(cond) ::deepinfer_mate_compat::CheckStream(static_cast<bool>(cond), #cond)
#define TVM_FFI_ICHECK_EQ(a, b) TVM_FFI_ICHECK((a) == (b))
#define TVM_FFI_ICHECK_NE(a, b) TVM_FFI_ICHECK((a) != (b))
#define TVM_FFI_ICHECK_GT(a, b) TVM_FFI_ICHECK((a) > (b))
#define TVM_FFI_ICHECK_GE(a, b) TVM_FFI_ICHECK((a) >= (b))
#define TVM_FFI_ICHECK_LT(a, b) TVM_FFI_ICHECK((a) < (b))
#define TVM_FFI_ICHECK_LE(a, b) TVM_FFI_ICHECK((a) <= (b))

#define TVM_FFI_CHECK_MUSA_ERROR(err)                                                      \
  do {                                                                                     \
    musaError_t __e = (err);                                                               \
    if (__e != musaSuccess) {                                                              \
      throw std::runtime_error(std::string("MUSA error: ") + musaGetErrorString(__e));     \
    }                                                                                      \
  } while (0)
