#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
CSRC_DIR="${ROOT_DIR}/deepinfer/musa_ops/csrc"
TARGET="${1:-all}"

build_main() {
  local src="${CSRC_DIR}/mp31_deepinfer_kernels.mu"
  local out="${CSRC_DIR}/_mp31_deepinfer_kernels.so"
  echo "[build_musa_kernels] compiling ${src} -> ${out}"
  "${MUSA_HOME}/bin/mcc" -O3 -std=c++17 -fPIC -shared \
    --offload-arch=mp_31 \
    "${src}" \
    -L"${MUSA_HOME}/lib" -Wl,-rpath,"${MUSA_HOME}/lib" -Wl,--no-as-needed -lmusart -lmusa \
    -o "${out}"
  ls -lh "${out}"
  nm -D "${out}" | grep -E "mp31_[a-zA-Z0-9_]+"
}

build_mega_moe() {
  local src="${CSRC_DIR}/mp31_mega_moe.mu"
  local out="${CSRC_DIR}/_mp31_mega_moe.so"
  local tp="${CSRC_DIR}/third_party"
  echo "[build_musa_kernels] compiling ${src} -> ${out}"
  "${MUSA_HOME}/bin/mcc" -Od3 -O2 -std=c++17 -fPIC -shared \
    --offload-arch=mp_31 \
    -DNDEBUG -DMARCH_TYPE=310 -fno-strict-aliasing -fno-signed-zeros -Wno-switch-bool \
    -mllvm -mtgpu-load-cluster-mutation=1 -mllvm --num-dwords-of-load-in-mutation=64 \
    -I"${CSRC_DIR}" \
    -I"${tp}/mate/include" \
    -I"${tp}/mate/csrc" \
    -I"${tp}/mutlass/include" \
    -I"${tp}/mate_compat" \
    "${src}" \
    -L"${MUSA_HOME}/lib" -Wl,-rpath,"${MUSA_HOME}/lib" -Wl,--no-as-needed -lmusart -lmusa \
    -o "${out}"
  ls -lh "${out}"
  nm -D "${out}" | grep -E "mp31_[a-zA-Z0-9_]+"
}

case "${TARGET}" in
  all)
    build_main
    build_mega_moe
    ;;
  main)
    build_main
    ;;
  mega_moe)
    build_mega_moe
    ;;
  *)
    echo "Unknown target: ${TARGET} (expected all|main|mega_moe)" >&2
    exit 1
    ;;
esac
