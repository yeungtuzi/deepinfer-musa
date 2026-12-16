#!/bin/bash
# Interleaved A/B: A = pre-optimization (2ef9c9f), B = optimized. 3 rounds each, 4-GPU e192.
set -u
N=${1:-3}
cd /h/deepinfer-musa || exit 1
set +u
source scripts/env_musa.sh >/dev/null 2>&1 || true
set -u
for i in $(seq 1 "$N"); do
  for V in A B; do
    bash /h/deepinfer-musa/scripts/ab_switch_e192.sh $V
    tag="ab_${V}_${i}"
    echo "=== $tag start $(date +%H:%M:%S) ==="
    EXTRA=""
    if [ "$V" = "B" ]; then
      EXTRA="DEEPINFER_MUSA_GROUPED_TC_BIG_M=1"
    fi
    env DEEPINFER_HF_MODEL_DIR=/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-e192 \
      P7_ROUND_TAG="$tag" DEEPINFER_ENFORCE_EAGER=0 T13_LOG_PREFIX="$tag" \
      MUSA_VISIBLE_DEVICES=0,1,2,3 $EXTRA \
      /h/deepinfer-musa/.venv/bin/python /h/deepinfer-musa/scripts/bench_p7.py \
      > "/h/deepinfer-musa/notes/${tag}_stdout.log" 2>&1
    echo "=== $tag exit=$? $(date +%H:%M:%S) ==="
  done
done
echo ABDONE > /h/deepinfer-musa/notes/ab_done.flag
