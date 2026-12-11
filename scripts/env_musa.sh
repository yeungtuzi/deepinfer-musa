# env_musa.sh — deepinfer-musa environment guardrail (container deepinfer-musa,
# worker32093). Usage:  source /h/deepinfer-musa/scripts/env_musa.sh
# Effects: ulimit -c 0 (no coredump); MUSA_HOME=/usr/local/musa; CUDA_HOME and
# CUDA_PATH cleared; DEEPINFER_ACCELERATOR=musa; MASTER_PORT=29610; venv python
# prepended to PATH; MUSA_VISIBLE_DEVICES set by guard_gpu.py --pick (cards with
# >8 GiB used by other tasks excluded); sglang entries stripped from PYTHONPATH.
# Ends with one status line (card set / venv python / port).
_S="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd)"
if [ ! -f "$_S/guard_gpu.py" ]; then
  _S=/h/deepinfer-musa/scripts
fi

ulimit -c 0                              # no coredump (IRON_RULES W3)
export MUSA_HOME=/usr/local/musa         # MUSA toolchain
unset CUDA_HOME CUDA_PATH                # kill NV header leakage
export DEEPINFER_ACCELERATOR=musa
export MASTER_PORT=29610                 # allocated range 29610-29699

_VENV_BIN=/h/deepinfer-musa/.venv/bin
if [ -d "$_VENV_BIN" ]; then
  case ":$PATH:" in
    *":$_VENV_BIN:"*) ;;
    *) export PATH="$_VENV_BIN:$PATH" ;;
  esac
fi

# strip sglang entries from PYTHONPATH
_pp=""; _r="$PYTHONPATH"
while [ -n "$_r" ]; do
  case "$_r" in
    *:*) _p="${_r%%:*}"; _r="${_r#*:}" ;;
    *)   _p="$_r"; _r="" ;;
  esac
  case "$_p" in
    *sglang*) ;;
    *) _pp="${_pp:+$_pp:}$_p" ;;
  esac
done
export PYTHONPATH="$_pp"

# dynamic card pick: guard_gpu.py --pick enumerates all cards, excludes >8 GiB used
_cards="$(python3 "$_S/guard_gpu.py" --pick 2>/dev/null | tail -n 1)"
if [ -n "$_cards" ]; then
  export MUSA_VISIBLE_DEVICES="$_cards"
else
  echo "[env_musa] WARN: guard_gpu.py --pick failed; MUSA_VISIBLE_DEVICES left as-is" >&2
fi

echo "[env_musa] MUSA_VISIBLE_DEVICES=${MUSA_VISIBLE_DEVICES:-<unset>} python3=$(command -v python3 2>/dev/null) MASTER_PORT=$MASTER_PORT accel=$DEEPINFER_ACCELERATOR"
