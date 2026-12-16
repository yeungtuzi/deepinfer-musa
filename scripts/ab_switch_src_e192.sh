#!/bin/bash
# Switch only the 3 optimization source files to A (2ef9c9f) or B (current). bench_p7 / mm fix untouched.
set -e
V=$1
BASE=/h/deepinfer-musa/notes/ab_versions/$V
[ -d "$BASE" ] || { echo "no version $V"; exit 1; }
cp -f "$BASE/deepinfer_musa_ops_kernels_fp8_gemm_tilelang_musa.py" /h/deepinfer-musa/deepinfer/musa_ops/kernels/fp8_gemm_tilelang_musa.py
cp -f "$BASE/deepinfer_musa_ops_kernels_mxfp4_grouped_triton_musa.py" /h/deepinfer-musa/deepinfer/musa_ops/kernels/mxfp4_grouped_triton_musa.py
cp -f "$BASE/deepinfer_musa_ops_shims_deep_gemm_shim.py" /h/deepinfer-musa/deepinfer/musa_ops/shims/deep_gemm_shim.py
echo "switched src to $V"
