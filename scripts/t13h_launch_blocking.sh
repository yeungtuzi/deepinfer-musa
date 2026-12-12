# T13h: run the real EP8 entry with `MUSA_LAUNCH_BLOCKING=1` and a per-rank step trace.
#
# Why not `scripts/t13d_gate.sh` directly: with launch blocking, the process stops at the *first*
# operation whose kernel never completes, which is what the gate could not tell us (its traceback was
# the host thread that happened to call into MUSA next). This wrapper adds two things only:
#
# 1. exports `MUSA_LAUNCH_BLOCKING=1` (+ `T13H_PROGRESS=1` for the per-rank stage prints);
# 2. streams every rank log so a rank that dies is visible immediately, not after the wall clock.
#
# Per-rank logs land in `notes/t13h_rank<N>.log`; the wall clock is capped so a hung rank cannot burn
# the session.
#
# Usage (inside container deepinfer-musa, from the repo root):
#   bash scripts/t13h_launch_blocking.sh            # STAGE=1 (build + load), wall 1500 s
#   STAGE=2 bash scripts/t13h_launch_blocking.sh    # + one generation
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WALL="${T13H_WALL:-1500}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$REPO_ROOT/notes"
LOG="$LOG_DIR/t13h_launch_blocking_${STAMP}.log"
PY="${PYTHON:-python3}"

ulimit -c 0 || true
mkdir -p "$LOG_DIR"

set +eu
# shellcheck disable=SC1091
source "$REPO_ROOT/scripts/env_musa.sh" >/dev/null 2>&1 || echo "[t13h] WARN: env_musa.sh did not apply cleanly" >&2
set -eu

export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export CUDA_VISIBLE_DEVICES="$MUSA_VISIBLE_DEVICES"
export DEEPINFER_ACCELERATOR=musa
export DEEPINFER_ENFORCE_EAGER="${DEEPINFER_ENFORCE_EAGER:-1}"
export MASTER_PORT="${MASTER_PORT:-29611}"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export DEEPINFER_HF_MODEL_DIR="${DEEPINFER_HF_MODEL_DIR:-/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export DEEPINFER_MUSA_GPU_BUDGET_GIB="${DEEPINFER_MUSA_GPU_BUDGET_GIB:-78.4}"
export PYTORCH_MUSA_ALLOC_CONF="${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}"

# The two knobs this probe exists for.
export MUSA_LAUNCH_BLOCKING="${MUSA_LAUNCH_BLOCKING:-1}"
export T13H_PROGRESS="${T13H_PROGRESS:-1}"

STAGE="${STAGE:-1}"
PROMPT="${PROMPT:-请用一句话介绍你自己}"
MAX_TOKENS="${MAX_TOKENS:-16}"
export STAGE PROMPT MAX_TOKENS
export T13_LOG_PREFIX="${T13_LOG_PREFIX:-t13h}"
export T13_LOG_DIR="$LOG_DIR"
export PYTHONFAULTHANDLER=1

echo "[t13h] start=$STAMP stage=$STAGE wall=${WALL}s launch_blocking=$MUSA_LAUNCH_BLOCKING log=$LOG" | tee "$LOG"
echo "[t13h] cards=$MUSA_VISIBLE_DEVICES port=$MASTER_PORT" | tee -a "$LOG"

"$PY" "$REPO_ROOT/scripts/t13_ep8_entry.py" \
  --data-parallel-size 0 --context-parallel-size 1 --expert-parallel-size 8 >>"$LOG" 2>&1 &
PID=$!
echo "[t13h] entry pid=$PID" | tee -a "$LOG"

deadline=$(( $(date +%s) + WALL ))
timed_out=0
while kill -0 "$PID" 2>/dev/null; do
  if [ "$(date +%s)" -ge "$deadline" ]; then
    timed_out=1
    break
  fi
  sleep 10
done

if [ "$timed_out" -eq 1 ]; then
  echo "[t13h] WALL ${WALL}s EXPIRED -- snapshot then terminate" | tee -a "$LOG"
  { ps -eo pid,ppid,stat,etime,args | grep -F 't13_ep8_entry' | grep -v grep; } | tee -a "$LOG"
  kill -TERM "$PID" 2>/dev/null
  wait "$PID" 2>/dev/null
else
  wait "$PID"
  RC=$?
  echo "[t13h] entry exited rc=$RC after $(( $(date +%s) - (deadline - WALL) ))s timed_out=0" | tee -a "$LOG"
fi

for f in "$LOG_DIR"/t13d_rank*.log; do
  [ -f "$f" ] || continue
  echo "=== $(basename "$f") tail ==="
  tail -n 6 "$f"
done
