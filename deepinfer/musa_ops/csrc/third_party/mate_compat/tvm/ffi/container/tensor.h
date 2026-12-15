#pragma once
#include <tvm/ffi/extra/musa/base.h>

#ifndef kDLCPU
#define kDLCPU 1
#endif
#ifndef kDLInt
#define kDLInt 0
#endif

namespace tvm::ffi {
struct DLDeviceStub {
  int device_type = kDLCPU;
};
struct DLDataTypeStub {
  int code  = kDLInt;
  int bits  = 64;
  int lanes = 1;
};
struct TensorView {
  void*          data_ptr() const { return nullptr; }
  DLDeviceStub   device() const { return {}; }
  bool           IsContiguous() const { return true; }
  DLDataTypeStub dtype() const { return {}; }
  int            ndim() const { return 1; }
  int64_t        size(int64_t) const { return 0; }
};
}  // namespace tvm::ffi
