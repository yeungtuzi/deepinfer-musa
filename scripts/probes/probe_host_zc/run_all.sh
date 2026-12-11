#!/usr/bin/env bash
set -uo pipefail
ulimit -c 0

ROOT="/h/deepinfer-musa"
SRC="$ROOT/scripts/probes/probe_host_zc/zc_host.c"
BUILD_DIR="$ROOT/scripts/probes/.build"
BIN="$BUILD_DIR/zc_host"

mkdir -p "$BUILD_DIR"
source "$ROOT/scripts/env_musa.sh"

echo "=== COMPILE ==="
mcc -x musa --offload-arch=mp_31 -O2 "$SRC" -o "$BIN" \
  -L/usr/local/musa/lib -lmusart -Wl,-rpath,/usr/local/musa/lib
echo "compile_rc=$?"

CASES=(
  props
  reg_mapped_devptr
  reg_mapped_hostptr
  reg_default_devptr
  hostalloc_mapped
  mmap_reg_mapped
  unreg_malloc
  unreg_mmap
  memcpy_pinned
  managed_steady
  managed_host_dirty
  engram_gather_c
)

for c in "${CASES[@]}"; do
  echo "=== CASE: $c ==="
  "$BIN" --case "$c"
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "CASE_EXIT|$c|rc=$rc"
  fi
done
