#!/bin/bash
# Switch model source files to version A (pre-optimization, 2ef9c9f) or B (current optimized).
# Usage: ab_switch_e192.sh A|B
set -e
V=$1
BASE=/h/deepinfer-musa/notes/ab_versions/$V
[ -d "$BASE" ] || { echo "no version $V"; exit 1; }
cp -f "$BASE/deepinfer_musa_ops_kernels_fp8_gemm_tilelang_musa.py" /h/deepinfer-musa/deepinfer/musa_ops/kernels/fp8_gemm_tilelang_musa.py
cp -f "$BASE/deepinfer_musa_ops_kernels_mxfp4_grouped_triton_musa.py" /h/deepinfer-musa/deepinfer/musa_ops/kernels/mxfp4_grouped_triton_musa.py
cp -f "$BASE/deepinfer_musa_ops_shims_deep_gemm_shim.py" /h/deepinfer-musa/deepinfer/musa_ops/shims/deep_gemm_shim.py
cp -f "$BASE/scripts_bench_p7.py" /h/deepinfer-musa/scripts/bench_p7.py
echo "switched to $V"
