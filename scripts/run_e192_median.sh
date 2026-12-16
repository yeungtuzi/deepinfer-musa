#!/bin/bash
# Run bench_p7 N times on GPU 0-3 with the pruned e192 model (4-GPU EP=4), fp8 or baseline.
# Usage: run_e192_median.sh <tag-prefix> <n> <fp8|base>
set -u
PREFIX=${1:-med}; N=${2:-3}; MODE=${3:-fp8}
cd /h/deepinfer-musa || exit 1
set +u
source scripts/env_musa.sh >/dev/null 2>&1 || true
set -u
for i in $(seq 1 "$N"); do
  tag="${PREFIX}_${MODE}_${i}"
  extra=""
  [ "$MODE" = "base" ] && extra="DEEPINFER_MUSA_TILELANG_FP8_GEMM=0"
  echo "=== $tag start $(date +%H:%M:%S) ===" 
  env $extra DEEPINFER_HF_MODEL_DIR=/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-e192 \
      P7_ROUND_TAG="$tag" DEEPINFER_ENFORCE_EAGER=0 T13_LOG_PREFIX="$tag" \
      MUSA_VISIBLE_DEVICES=0,1,2,3 .venv/bin/python scripts/bench_p7.py > "notes/${tag}_stdout.log" 2>&1
  echo "=== $tag exit=$? $(date +%H:%M:%S) ==="
done
echo ALLDONE
