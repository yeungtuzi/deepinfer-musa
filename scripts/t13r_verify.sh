#!/usr/bin/env bash
# T13R verification: rebuild the touched TUs, then run the compiled-state smoke test and the
# container test sweep. One command so the artifact under test and the tests are from the same
# tree revision (md5 of the two changed sources is printed first).
#
# Usage (inside container deepinfer-musa, repo root):
#   bash scripts/t13r_verify.sh            # rebuild + smoke + pytest tests/musa
#   bash scripts/t13r_verify.sh --no-build
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PYTHONPATH="${PYTHONPATH:-}" source scripts/env_musa.sh >/dev/null 2>&1 || echo "[t13r-verify] WARN env_musa.sh rc=$?"
ulimit -c 0 || true

md5sum csrc/engine/prepare_sample.cpp csrc/engine/input_metadata/host_options.hpp \
       csrc/engine/input_metadata/prepare_tensor_input_base.cpp csrc/engine/input_metadata/block_load_plan.cpp

if [ "${1:-}" != "--no-build" ]; then
  t0=$(date +%s)
  python3 scripts/t13r_rebuild.py > notes/t13r_build.log 2>&1
  rc=$?
  echo "[t13r-verify] build rc=$rc elapsed=$(( $(date +%s) - t0 ))s"
  tail -2 notes/t13r_build.log
  [ $rc -eq 0 ] || exit $rc
fi

python3 -c "import deepinfer._C; print('[t13r-verify] import deepinfer._C OK', deepinfer._C.__file__)" || exit 1

MUSA_VISIBLE_DEVICES=0 DEEPINFER_ACCELERATOR=musa PYTHONPATH=. timeout 120 python3 scripts/t13r_smoke_sampler.py
echo "[t13r-verify] smoke rc=$?"

export MUSA_VISIBLE_DEVICES=0,1
PYTHONPATH=. timeout 2400 python3 -m pytest tests/musa -q > notes/t13r_pytest.log 2>&1
echo "[t13r-verify] pytest rc=$?"
tail -5 notes/t13r_pytest.log
