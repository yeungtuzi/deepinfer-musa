#!/usr/bin/env bash
# p0.sh — P0 stage gate (preflight: fail before launch beats log errors).
# Host entry re-execs itself inside container deepinfer-musa.
# Hook: P0_ENV_SH=<path> overrides env_musa.sh (negative-test stub only).
set -uo pipefail

FAILS=0
ok()   { printf '[ok]   %s | %s\n' "$1" "${2:-}"; }
warn() { printf '[warn] %s | %s\n' "$1" "${2:-}"; }
bad()  { printf '[fail] %s | %s\n' "$1" "${2:-}"; FAILS=$((FAILS + 1)); }
verdict() { [ "$FAILS" -eq 0 ] && { printf 'P0 GATE: PASS\n'; exit 0; }; printf 'P0 GATE: FAIL\n'; exit 1; }

INSIDE=0
[ -f /h/deepinfer-musa/scripts/env_musa.sh ] && INSIDE=1

if [ "$INSIDE" -eq 0 ]; then
  if docker ps --format '{{.Names}}' | grep -qx deepinfer-musa; then
    ok container-up deepinfer-musa
  else
    bad container-up 'deepinfer-musa not running'; verdict
  fi
  exec docker exec deepinfer-musa bash /h/deepinfer-musa/scripts/gates/p0.sh
fi

WS=/h/deepinfer-musa
cd "$WS" || { bad workspace "$WS"; verdict; }

ENV_SH="${P0_ENV_SH:-scripts/env_musa.sh}"
if [ -f "$ENV_SH" ]; then
  set +u; . "$ENV_SH" >/dev/null 2>&1; _rc=$?; set -u
  [ "$_rc" -eq 0 ] && ok env-source "$ENV_SH" || bad env-source "$ENV_SH rc=$_rc"
else
  bad env-source "$ENV_SH missing"
fi

VDEV="${MUSA_VISIBLE_DEVICES:-}"
if [ -n "$VDEV" ] && printf '%s' "$VDEV" | grep -qE '^[0-9]+(,[0-9]+)*$'; then
  n=$(printf '%s' "$VDEV" | awk -F, '{print NF}')
  if [ "$n" -ge 1 ] && [ "$n" -le 8 ]; then ok musa-visible-devices "$VDEV ($n cards)"
  else bad musa-visible-devices "$VDEV (count $n, want 1..8)"; fi
else
  bad musa-visible-devices "'$VDEV' (empty or non-numeric)"
fi

MP="${MASTER_PORT:-}"
if printf '%s' "$MP" | grep -qE '^[0-9]+$' && [ "$MP" -ge 29610 ] && [ "$MP" -le 29699 ]; then
  ok master-port "$MP"
else
  bad master-port "'${MP:-unset}' not in 29610..29699"
fi

if out=$(python3 scripts/guard_gpu.py 2>&1); then ok guard-gpu "$out"
else bad guard-gpu "$out"; fi

if out=$(python3 -c 'import torch, torch_musa; n = torch.musa.device_count(); assert n >= 1; print(torch.__version__, torch_musa.__version__, n)' 2>&1); then
  ok torch-musa "torch/torch_musa=$out devices>=1"
else bad torch-musa "$out"; fi

BR=$(git -C "$WS" branch --show-current 2>/dev/null)
[ "$BR" = musa-port ] && ok git-branch "$BR" || bad git-branch "'${BR:-?}' != musa-port"
ST=$(git -C "$WS" status --porcelain 2>/dev/null)
if [ -z "$ST" ]; then ok git-tree clean
else ok git-tree "dirty, $(printf '%s\n' "$ST" | wc -l) entries (first 5):"
  printf '%s\n' "$ST" | head -n 5 | sed 's/^/         /'; fi

for f in docs/musa/PROBE_PY_TORCH.md docs/musa/PROBE_REPORT.md docs/musa/DEP_ACQUISITION.md; do
  if [ -s "$f" ]; then ok artifact "$f ($(wc -l < "$f") lines)"
  else bad artifact "$f missing-or-empty"; fi
done
if [ -s docs/musa/MEMORY_LEDGER.md ]; then ok artifact "docs/musa/MEMORY_LEDGER.md ($(wc -l < docs/musa/MEMORY_LEDGER.md) lines)"
else warn artifact "docs/musa/MEMORY_LEDGER.md absent (T3c pending)"; fi

CL=$(ulimit -c)
[ "$CL" = 0 ] && ok coredump-limit 'ulimit -c = 0' || warn coredump-limit "ulimit -c = $CL"

verdict
