#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
SRC="${ROOT_DIR}/deepinfer/musa_ops/csrc/mp31_deepinfer_kernels.mu"
OUT="${ROOT_DIR}/deepinfer/musa_ops/csrc/_mp31_deepinfer_kernels.so"

echo "[build_musa_kernels] compiling ${SRC} -> ${OUT}"
"${MUSA_HOME}/bin/mcc" -O3 -std=c++17 -fPIC -shared \
  --offload-arch=mp_31 \
  "${SRC}" \
  -L"${MUSA_HOME}/lib" -Wl,-rpath,"${MUSA_HOME}/lib" -Wl,--no-as-needed -lmusart -lmusa \
  -o "${OUT}"

ls -lh "${OUT}"
nm -D "${OUT}" | grep -E "mp31_[a-zA-Z0-9_]+"
