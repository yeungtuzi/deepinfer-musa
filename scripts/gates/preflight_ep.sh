#!/usr/bin/env bash
# preflight_ep.sh — EP8 communication preflight gate (PRB-13; source docs/musa/PROBE_REPORT.md).
# p0.sh 风格双入口：容器外在 worker 上 docker exec 重入容器 deepinfer-musa；容器内以
# /h/deepinfer-musa 存在判定 $INSIDE。
# probe_runtime_d.py 真实接口：env WORLDS + --op {alltoall,step86}；payloads 固定
# {64,128,256,512,1024} KiB、iter 上限 4000/格。无 --json ⇒ 中位数从 stdout 正则
# "PRB13 <tag> ... payload=<B> median_us=<x>" 解析（兜底路径，容忍探针输出格式微调）。
# 阈值（env 可覆盖，默认按 PRB-13 验收）：EP_128_MAX_US=150 EP_STEP86_MAX_MS=6.5 EP_SINGLE_MAX_US=250
set -uo pipefail

FAILS=0
ok()  { printf '[ok]   %-24s %10s us  threshold %s us\n' "$1" "$2" "$3"; }
bad() { printf '[fail] %-24s %10s us  threshold %s us\n' "$1" "$2" "$3"; FAILS=$((FAILS + 1)); }
le()  { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a+0 <= b+0)}'; }
verdict() { if [ "$FAILS" -eq 0 ]; then printf 'EP PREFLIGHT: PASS\n'; exit 0; fi
            printf 'EP PREFLIGHT: FAIL\n'; exit 1; }

T128="${EP_128_MAX_US:-150}"
T86MS="${EP_STEP86_MAX_MS:-6.5}"
T86_US=$(awk -v m="$T86MS" 'BEGIN{printf "%d", m*1000}')
TS="${EP_SINGLE_MAX_US:-250}"

INSIDE=0
[ -f /h/deepinfer-musa/scripts/env_musa.sh ] && INSIDE=1
if [ "$INSIDE" -eq 0 ]; then
  docker ps --format '{{.Names}}' | grep -qx deepinfer-musa \
    || { bad container-up "deepinfer-musa not running" -; verdict; }
  exec docker exec -e EP_128_MAX_US="$T128" -e EP_STEP86_MAX_MS="$T86MS" -e EP_SINGLE_MAX_US="$TS" \
       deepinfer-musa bash /h/deepinfer-musa/scripts/gates/preflight_ep.sh
fi

WS=/h/deepinfer-musa
cd "$WS" || { bad workspace "$WS" -; verdict; }
set +u; . scripts/env_musa.sh >/dev/null 2>&1; _rc=$?; set -u
[ "$_rc" -eq 0 ] || bad env-source "scripts/env_musa.sh rc=$_rc" -

VDEV="${MUSA_VISIBLE_DEVICES:-}"
NCARD=$(printf '%s' "$VDEV" | awk -F, '{print NF}')
[ "${NCARD:-0}" -ge 8 ] && ok musa-visible-devices "$VDEV" ">=8 cards" \
  || { bad musa-visible-devices "'$VDEV' ($NCARD cards)" ">=8 (EP8)"; \
       printf 'hint: cards <8 => EP8 all-to-all impossible; fallback EP4 (WORLDS=4)\n'; verdict; }

PROBE=scripts/probes/probe_runtime_d.py
[ -f "$PROBE" ] || { bad probe "$PROBE missing" -; verdict; }

LOG=/tmp/preflight_ep_probe.log   # /tmp：一次性探针日志，可随时丢失
out_a=$(WORLDS=8 timeout 170 python3 "$PROBE" --op alltoall 2>&1)
out_s=$(WORLDS=8 timeout 170 python3 "$PROBE" --op step86 2>&1)
{ printf '%s\n' "$out_a"; printf '%s\n' "$out_s"; } > "$LOG"

declare -A A S
parse() { printf '%s\n' "$2" | awk -v tag="$1" '
  index($0, "PRB13 " tag " ") == 1 {
    p = ""; m = ""
    for (i = 1; i <= NF; i++) {
      if ($i ~ /^payload=/)   p = substr($i, 9)
      if ($i ~ /^median_us=/) m = substr($i, 11)
    }
    if (p != "" && m != "") print p, m
  }'; }
while read -r p m; do A[$p]=$m; done < <(parse A2A "$out_a")
while read -r p m; do S[$p]=$m; done < <(parse STEP86 "$out_s")

echo "--- measured matrix (world=8, median us; raw log: $LOG) ---"
printf '%-12s %14s %16s\n' payload_KiB a2a_single step86_per_step
for kb in 64 128 256 512 1024; do
  printf '%-12s %14s %16s\n' "$kb" "${A[$((kb*1024))]:-NA}" "${S[$((kb*1024))]:-NA}"
done

echo "--- assertions ---"
v="${A[131072]:-}"
if [ -n "$v" ]; then le "$v" "$T128" && ok a2a-128KiB-median "$v" "$T128" || bad a2a-128KiB-median "$v" "$T128"
else bad a2a-128KiB-median missing "$T128"; fi
v="${S[131072]:-}"
if [ -n "$v" ]; then le "$v" "$T86_US" && ok step86-128KiB-per-step "$v" "$T86_US" || bad step86-128KiB-per-step "$v" "$T86_US"
else bad step86-128KiB-per-step missing "$T86_US"; fi
for kb in 64 128 256 512 1024; do
  v="${A[$((kb*1024))]:-}"
  if [ -z "$v" ]; then
    bad "a2a-${kb}KiB-single" missing "$TS"
  elif le "$v" "$TS"; then
    ok "a2a-${kb}KiB-single" "$v" "$TS"
  else
    bad "a2a-${kb}KiB-single" "$v" "$TS"
  fi
done
[ "$FAILS" -gt 0 ] && printf 'hint: cells above exceed threshold => fallback EP4 (WORLDS=4) and re-measure\n'
verdict
