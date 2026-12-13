#!/usr/bin/env bash
# T13d: run the EP8 gate with a hard wall-clock cap (default 12 min) and keep evidence on timeout.
#
# Why a wrapper instead of a plain `docker exec`: the gate is started detached (`docker exec -d`,
# IRON_RULES W6) and the parent polls. If the cap expires, every rank is snapshotted (log tail,
# /proc/<pid>/status high-water marks) *before* it is cleaned up, so the post-mortem never depends
# on a rank having exited on its own.
#
# Prints one report to stdout; the launcher's own per-rank lines stay in notes/t13d_rank<N>.log.
#
# Usage (inside container deepinfer-musa, from the repo root):
#   T13_LOG_PREFIX=t13d bash scripts/t13d_gate.sh [WALL_SECONDS]
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
WALL="${1:-${T13D_WALL_SEC:-720}}"
# Hard cap: the runner is stopped this many seconds after start, *before* WALL. Default 120 s
# so a hung 8-rank collective (T13h: ~520 s) costs a fifth of the wall clock and still leaves
# a stack trace behind. `GATE_HARD_CAP_S=0` disables the cap.
HARD_CAP="${GATE_HARD_CAP_S:-420}"
# Staged monitoring: one 120 s cap fired before the forward started (a rank spends ~103 s in
# `loading model`). Only the forward is bounded; its clock starts at the load-complete marker.
STAGE_LOAD_S="${GATE_LOAD_CAP_S:-240}"
STAGE_FWD_S="${GATE_FWD_CAP_S:-180}"
LOAD_MARK="loading model costs"
FWD_MARK="Allocating temporary kvcache for profile run"
STAMP="$(date +%Y%m%d_%H%M%S)"
PREFIX="${T13_LOG_PREFIX:-t13d}"
LOG_DIR="$REPO_ROOT/notes"
RUNNER="$LOG_DIR/t13d_gate_${PREFIX}_${STAMP}.log"
STATUS="$LOG_DIR/t13d_status_${PREFIX}_${STAMP}.txt"

ulimit -c 0 || true
mkdir -p "$LOG_DIR"
# Rank logs from an earlier attempt under the same prefix would satisfy the load marker at t=0
# (observed T13k6: load complete at +0s), so the staged clock starts from this run own files.
rm -f "$LOG_DIR/${PREFIX}_rank"*.log

# Each rank gets PYTHONFAULTHANDLER + fd-level redirection inside t13_entry_io.run_rank.
export PYTHONFAULTHANDLER=1
export T13_LOG_PREFIX="$PREFIX"
export T13_FAULTHANDLER_SEC=120
export T13_LOG_DIR="$LOG_DIR"

echo "[t13d_gate] start=$STAMP wall=${WALL}s hard_cap=${HARD_CAP}s prefix=$PREFIX runner=$RUNNER"
: >"$STATUS"

# Detached: the runner keeps its own log even if this shell is killed.
nohup bash scripts/run_ep8_eager.sh >"$RUNNER" 2>&1 &
RUNNER_PID=$!
echo "[t13d_gate] runner pid=$RUNNER_PID" | tee -a "$STATUS"

start_epoch=$(date +%s)
deadline=$(( start_epoch + WALL ))
hard_deadline=$(( start_epoch + HARD_CAP ))
[ "$HARD_CAP" -le 0 ] && hard_deadline=$(( deadline + 1 ))
timed_out=0
stage="load"
loaded_at=""  # epoch when the load-complete marker first appears
hard_capped=0
# Bounded greps: rank logs are append-only, so -m 1 is enough to learn "marker seen".
while kill -0 "$RUNNER_PID" 2>/dev/null; do
  now=$(date +%s)
  if [ "$stage" = "load" ] && grep -qhm1 "$LOAD_MARK" "$LOG_DIR/${PREFIX}_rank"*.log 2>/dev/null; then
    stage="forward"; loaded_at=$now
    echo "[t13d_gate] load complete at +$(( now - start_epoch ))s -- forward stage, ${STAGE_FWD_S}s cap" | tee -a "$STATUS"
  fi
  if [ -n "$loaded_at" ] && [ "$STAGE_FWD_S" -gt 0 ] && [ $(( now - loaded_at )) -ge "$STAGE_FWD_S" ] && ! grep -qhm1 "$FWD_MARK" "$LOG_DIR/${PREFIX}_rank"*.log 2>/dev/null; then
    stage="forward"; hard_capped=1
    echo "[t13d_gate] FORWARD stage exceeded ${STAGE_FWD_S}s without a profiling result" >>"$STATUS"; break
  fi
  if [ -z "$loaded_at" ] && [ "$STAGE_LOAD_S" -gt 0 ] && [ $(( now - start_epoch )) -ge "$STAGE_LOAD_S" ] \
    && ! grep -qhm1 "$FWD_MARK" "$LOG_DIR/${PREFIX}_rank"*.log 2>/dev/null; then
    hard_capped=1
    echo "[t13d_gate] LOAD stage exceeded ${STAGE_LOAD_S}s without a load-complete marker" >>"$STATUS"; break
  fi
  if [ "$now" -ge "$hard_deadline" ]; then
    hard_capped=1
    break
  fi
  if [ "$now" -ge "$deadline" ]; then
    timed_out=1
    break
  fi
  sleep 5
done

# Hard cap: dump first, terminate second. Each rank has PYTHONFAULTHANDLER=1 and writes fd 2 to
# its own log, so SIGABRT lands the stacks there; the grace period lets the write finish.
if [ "$hard_capped" -eq 1 ]; then
  echo "[t13d_gate] CAP EXPIRED in ${stage} stage (hard ${HARD_CAP}s) -- faulthandler dump, then stop" | tee -a "$STATUS"
  { echo "=== hard-cap live processes ==="; ps -eo pid,ppid,stat,etime,wchan:20,args \
      | grep -F "t13_ep8_entry" | grep -v grep; } >>"$STATUS"
  abort_pids=$(ps -eo pid,args | grep -F "t13_ep8_entry" | grep -v grep | awk '{print $1}')
  for pid in $abort_pids; do kill -ABRT "$pid" 2>/dev/null; done
  sleep 10
  { echo "=== post-dump stacks (rank log faulthandler) ===";
    grep -hA 12 "Current thread" "$LOG_DIR/${PREFIX}_rank"*.log 2>/dev/null | head -200; } >>"$STATUS"
  timed_out=1
fi

if [ "$timed_out" -eq 1 ] && [ "$hard_capped" -eq 0 ]; then
  echo "[t13d_gate] WALL CLOCK ${WALL}s EXPIRED -- snapshotting then terminating" | tee -a "$STATUS"
fi
if [ "$timed_out" -eq 1 ] && [ "$hard_capped" -eq 1 ]; then
  echo "[t13d_gate] hard cap stop -- terminating runner $RUNNER_PID" | tee -a "$STATUS"
fi

if [ "$timed_out" -eq 1 ]; then
  # Snapshot live ranks before anything is signalled.
  for pid in $(pgrep -P "$RUNNER_PID" 2>/dev/null); do
    { echo "=== proc $pid ==="; ps -o pid,ppid,stat,etime,args -p "$pid" --no-headers;
      grep -E '^(VmPeak|VmRSS|VmHWM|Threads|State)' "/proc/$pid/status" 2>/dev/null; } >>"$STATUS"
  done
  { echo "=== all t13 python ==="; ps -eo pid,ppid,stat,etime,args | grep -F 't13_ep8_entry' | grep -v grep; } >>"$STATUS"
  # Single SIGTERM to the runner's process group head; ranks are its children.
  kill -TERM "$RUNNER_PID" 2>/dev/null
  for _ in $(seq 1 15); do kill -0 "$RUNNER_PID" 2>/dev/null || break; sleep 2; done
  kill -0 "$RUNNER_PID" 2>/dev/null && { echo "[t13d_gate] runner still alive, SIGKILL" | tee -a "$STATUS"; kill -KILL "$RUNNER_PID" 2>/dev/null; }
fi

wait "$RUNNER_PID" 2>/dev/null
RUNNER_RC=$?
echo "[t13d_gate] runner_rc=$RUNNER_RC timed_out=$timed_out" | tee -a "$STATUS"

# Per-rank evidence: exit code from the launcher line, last 40 lines of the rank log.
{
  echo "=== RANKMAP / RANKEXIT ==="
  grep -hE '^\[T13D\] (RANKMAP|RANKEXIT)' "$RUNNER" 2>/dev/null || true
  echo "=== per-rank log tails ==="
  for f in "$LOG_DIR/${PREFIX}_rank"*.log; do
    [ -e "$f" ] || continue
    echo "--- $f ($(stat -c %s "$f") B, mtime $(stat -c %y "$f")) ---"
    grep -hE '^\[T13D\] (VITALS|EXIT)|^\[T13\] RANK|Traceback|Error|error:' "$f" | tail -8
    echo "--- last 40 ---"
    tail -n 40 "$f"
  done
  echo "=== dmesg (device level) ==="
  dmesg 2>/dev/null | grep -iE 'mtgpu|musa|xdma|oom|killed' | tail -40 || echo "(dmesg unreadable)"
  echo "=== core files (must be none: ulimit -c 0) ==="
  ls -la "$REPO_ROOT"/core* 2>/dev/null || echo "(none)"
} | tee -a "$STATUS"

# Leftover ranks are *not* killed here: cleanup of any residue is a separate, PID-reviewed step.
{
  echo "=== leftovers still alive ==="
  ps -eo pid,ppid,etime,args | grep -F 't13_ep8_entry' | grep -v grep || echo "(none)"
} | tee -a "$STATUS"

echo "[t13d_gate] status=$STATUS"
[ "$timed_out" -eq 1 ] && exit 124
exit "$RUNNER_RC"
