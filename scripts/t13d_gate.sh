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
STAMP="$(date +%Y%m%d_%H%M%S)"
PREFIX="${T13_LOG_PREFIX:-t13d}"
LOG_DIR="$REPO_ROOT/notes"
RUNNER="$LOG_DIR/t13d_gate_${PREFIX}_${STAMP}.log"
STATUS="$LOG_DIR/t13d_status_${PREFIX}_${STAMP}.txt"

ulimit -c 0 || true
mkdir -p "$LOG_DIR"

# Each rank gets PYTHONFAULTHANDLER + fd-level redirection inside t13_entry_io.run_rank.
export PYTHONFAULTHANDLER=1
export T13_LOG_PREFIX="$PREFIX"
export T13_FAULTHANDLER_SEC="${T13_FAULTHANDLER_SEC:-600}"
export T13_LOG_DIR="$LOG_DIR"

echo "[t13d_gate] start=$STAMP wall=${WALL}s prefix=$PREFIX runner=$RUNNER"
: >"$STATUS"

# Detached: the runner keeps its own log even if this shell is killed.
nohup bash scripts/run_ep8_eager.sh >"$RUNNER" 2>&1 &
RUNNER_PID=$!
echo "[t13d_gate] runner pid=$RUNNER_PID" | tee -a "$STATUS"

deadline=$(( $(date +%s) + WALL ))
timed_out=0
while kill -0 "$RUNNER_PID" 2>/dev/null; do
  if [ "$(date +%s)" -ge "$deadline" ]; then
    timed_out=1
    break
  fi
  sleep 20
done

if [ "$timed_out" -eq 1 ]; then
  echo "[t13d_gate] WALL CLOCK ${WALL}s EXPIRED -- snapshotting then terminating" | tee -a "$STATUS"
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
