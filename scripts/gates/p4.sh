#!/usr/bin/env bash
# P4 gate: first end-to-end EP8 run produces coherent text and exits cleanly.
#
# Contract (PLAN.md §1, P4):
#   1. all 8 ranks exit 0 (no crash, no watchdog, no OOM);
#   2. rank 0 emits generated text that is non-empty, valid UTF-8, mostly printable,
#      and not a degenerate repetition.
#
# Runs (or judges) scripts/t13d_gate.sh, which drives scripts/t13_ep8_entry.py. The entry
# reads PROMPT / MAX_TOKENS / T13_SEQ_LEN from the environment and prints one line per rank:
#   [T13] RANK 0 GEN OK prompt=... tokens=16 wall=... first_token_latency=... decode_ms_per_token=... OUTPUT='...'
# and scripts/t13d_gate.sh writes notes/t13d_status_<prefix>_<stamp>.txt with
#   [t13d_gate] runner_rc=<rc> timed_out=<0|1>
# while each rank log ends with
#   [T13D] rank <n> EXIT code=<rc> wall=<...>
#
# Usage (inside container deepinfer-musa, from the repo root):
#   bash scripts/gates/p4.sh --run [WALL_SECONDS]   # run the gate, then judge
#   bash scripts/gates/p4.sh                        # judge the newest run of this prefix
#
# Tunables (environment):
#   P4_LOG_PREFIX     rank-log / status prefix      (default p4)
#   P4_PROMPT         prompt text                   (default 请用一句话介绍你自己)
#   P4_MAX_TOKENS     generation length             (default 16)
#   P4_SEQ_LEN        entry max_model_len + max_num_batched_tokens (default 16384)
#   P4_RANKS          expected rank count           (default 8)
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PREFIX="${P4_LOG_PREFIX:-p4}"
PROMPT_TEXT="${P4_PROMPT:-请用一句话介绍你自己}"
MAX_TOKENS="${P4_MAX_TOKENS:-16}"
SEQ_LEN="${P4_SEQ_LEN:-16384}"
EXPECT_RANKS="${P4_RANKS:-8}"
LOG_DIR="${T13_LOG_DIR:-$REPO_ROOT/notes}"

if [ "${1:-}" = "--run" ]; then
  shift || true
  export PROMPT="$PROMPT_TEXT" MAX_TOKENS="$MAX_TOKENS" T13_SEQ_LEN="$SEQ_LEN"
  export T13_LOG_PREFIX="$PREFIX"
  bash scripts/t13d_gate.sh "${1:-}" || true
fi

STATUS="$(ls -t "$LOG_DIR"/t13d_status_"${PREFIX}"_*.txt 2>/dev/null | head -1)"
if [ -z "$STATUS" ]; then
  echo "P4 GATE: FAIL - no status file for prefix '$PREFIX' in $LOG_DIR"
  echo "hint: bash scripts/gates/p4.sh --run"
  exit 1
fi
mapfile -t RANKS < <(ls -1 "$LOG_DIR"/"${PREFIX}"_rank*.log 2>/dev/null | sort -V)
if [ "${#RANKS[@]}" -eq 0 ]; then
  echo "P4 GATE: FAIL - no per-rank logs for prefix '$PREFIX'"
  exit 1
fi

fail=0
echo "P4 gate evidence: status=$(basename "$STATUS") rank_logs=${#RANKS[@]} seq_len=$SEQ_LEN max_tokens=$MAX_TOKENS"

rc_line="$(grep -m1 -oE 'runner_rc=[0-9]+ timed_out=[0-9]+' "$STATUS" || true)"
echo "  ${rc_line:-runner_rc=<missing>}"
case "$rc_line" in
  "runner_rc=0 timed_out=0") : ;;
  *) echo "  [x] runner did not finish cleanly"; fail=1 ;;
esac

if [ "${#RANKS[@]}" -ne "$EXPECT_RANKS" ]; then
  echo "  [x] expected $EXPECT_RANKS rank logs, found ${#RANKS[@]}"; fail=1
fi
for f in "${RANKS[@]}"; do
  line="$(grep -m1 -oE 'rank [0-9]+ EXIT code=[0-9]+ wall=[0-9.]+s' "$f" || true)"
  case "$line" in
    *"EXIT code=0"*) echo "  ok $(basename "$f"): $line" ;;
    "") echo "  [x] $(basename "$f"): no EXIT line (rank never finished)"; fail=1 ;;
    *)  echo "  [x] $(basename "$f"): $line"; fail=1 ;;
  esac
done

rank0="${RANKS[0]}"
gen="$(grep -m1 -oE "GEN OK .*OUTPUT=.*" "$rank0" || true)"
if [ -z "$gen" ]; then
  echo "  [x] rank 0 emitted no GEN OK line (generation never ran)"
  fail=1
else
  echo "  $(echo "$gen" | grep -oE 'tokens=[0-9]+|first_token_latency=[0-9.]+|decode_ms_per_token=[0-9.]+' | tr '\n' ' ')"
  printf '%s\n' "$gen" > "$LOG_DIR/p4_gen_line.tmp"
  if python3 scripts/gates/p4_text_check.py "$LOG_DIR/p4_gen_line.tmp"; then
    :
  else
    fail=1
  fi
fi

if [ "$fail" -eq 0 ]; then
  echo "P4 GATE: PASS"
  exit 0
fi
echo "P4 GATE: FAIL"
exit 1
exit 1
