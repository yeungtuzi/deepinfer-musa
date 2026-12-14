#!/usr/bin/env python3
"""Collect P4/P5 acceptance evidence from gate logs into a markdown table.

PLAN.md §1 requires, per phase, a record of the numbers the gate produced. The gate itself only
prints; this script turns a finished run into the durable evidence file under
``docs/acceptance/`` so a reviewer can check a phase without re-running it.

Usage (inside container deepinfer-musa, repo root):
    python scripts/gates/collect_evidence.py --prefix p4 --phase P4
    python scripts/gates/collect_evidence.py --prefix t13z8 --phase P4 --out docs/acceptance/P4.md

It reads, for the newest run matching the prefix:
  notes/t13d_status_<prefix>_*.txt        runner_rc / timed_out / load-complete marker
  notes/<prefix>_rank<N>.log              per-rank EXIT line, MODEL READY vitals, GEN OK metrics
and extracts: load wall time, llm_init, vram_used, per-rank exit codes, first_token_latency,
decode_ms_per_token, token count, generated text, GPU blocks and kv_cache_size when logged.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

def _repo_root(start: str) -> str:
    """Walk up until the checkout root (marked by PLAN.md) is found."""
    path = os.path.abspath(start)
    while path != os.path.dirname(path):
        if os.path.exists(os.path.join(path, "PLAN.md")):
            return path
        path = os.path.dirname(path)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


REPO = _repo_root(os.path.dirname(os.path.abspath(__file__)))
NOTES = os.path.join(REPO, "notes")

RANK_EXIT = re.compile(r"rank (?P<rank>\d+) EXIT code=(?P<code>-?\d+) wall=(?P<wall>[0-9.]+)s")
MODEL_READY = re.compile(
    r"RANK (?P<rank>\d+)/(?P<world>\d+).*llm_init=(?P<llm_init>[0-9.]+)s.*vram_used=(?P<vram>[0-9.]+) GiB")
GEN_OK = re.compile(
    r"RANK (?P<rank>\d+) GEN OK prompt=(?P<prompt>.*?) tokens=(?P<tokens>\d+) wall=(?P<wall>[0-9.]+) ms "
    r"first_token_latency=(?P<ttft>[0-9.]+) ms decode_ms_per_token=(?P<dpt>[0-9.]+) OUTPUT=(?P<out>.*)")
LOAD_COSTS = re.compile(r"loading model costs (?P<t>[0-9.]+)s")
GPU_BLOCKS = re.compile(r"# GPU blocks: (?P<n>\d+)")
KV_SIZE = re.compile(r"kv_cache_size=(?P<v>[0-9.]+) GiB")
NON_TORCH = re.compile(r"non_torch_memory=(?P<v>[0-9.]+)GiB")
PEAK_TORCH = re.compile(r"peak_torch_memory=(?P<v>[0-9.]+)GiB")
RUNNER = re.compile(r"runner_rc=(?P<rc>-?\d+) timed_out=(?P<to>\d)")


def newest(pattern: str) -> str | None:
    hits = sorted(glob.glob(pattern))
    return hits[-1] if hits else None


def grep1(pattern: re.Pattern[str], text: str) -> re.Match[str] | None:
    return pattern.search(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True, help="log prefix, e.g. p4 or t13z8")
    ap.add_argument("--phase", default="P4")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    status = newest(os.path.join(NOTES, f"t13d_status_{args.prefix}_*.txt"))
    ranks = sorted(glob.glob(os.path.join(NOTES, f"{args.prefix}_rank*.log")))
    if status is None and not ranks:
        print(f"no logs for prefix {args.prefix!r} under {NOTES}", file=sys.stderr)
        return 2

    rows: list[tuple[str, str]] = []
    runner_log = newest(os.path.join(NOTES, f"t13d_gate_{args.prefix}_*.log"))
    parts = [open(p).read() for p in (status, runner_log) if p and os.path.exists(p)]
    status_text = "\n".join(parts)
    runner_m = grep1(RUNNER, status_text)
    rows.append(("runner", f"rc={runner_m.group('rc')} timed_out={runner_m.group('to')}" if runner_m else "<missing>"))
    load_m = grep1(LOAD_COSTS, "\n".join(open(r).read() for r in ranks)) if ranks else None
    if load_m:
        rows.append(("load (s)", load_m.group("t")))
    all_text = status_text + "".join(open(r, errors="replace").read() for r in ranks)
    for pat, label in ((GPU_BLOCKS, "#GPU blocks"), (KV_SIZE, "kv_cache GiB"),
                       (NON_TORCH, "non_torch GiB"), (PEAK_TORCH, "peak_torch GiB")):
        mm = grep1(pat, all_text)
        if mm:
            rows.append((label, mm.group(1)))

    exits = []
    ready = None
    gen = None
    for path in ranks:
        text = open(path, errors="replace").read()
        ex = RANK_EXIT.search(text)
        exits.append(f"{os.path.basename(path).split('_')[-1].split('.')[0]}:{ex.group('code') if ex else '?'}")
        if ready is None:
            ready = MODEL_READY.search(text)
        if gen is None:
            gen = GEN_OK.search(text)
    rows.append(("rank exits", " ".join(exits) if exits else "<none>"))
    if ready:
        rows.append(("llm_init (s)", ready.group("llm_init")))
        rows.append(("vram_used (GiB)", ready.group("vram")))
    if gen:
        rows.append(("tokens", gen.group("tokens")))
        rows.append(("prefill / TTFT (ms)", gen.group("ttft")))
        rows.append(("decode (ms/token)", gen.group("dpt")))
        rows.append(("wall (ms)", gen.group("wall")))
        rows.append(("output", gen.group("out").strip()))

    verdict = "PASS" if (runner_m and runner_m.group("rc") == "0" and exits and all(e.endswith(":0") for e in exits) and gen) else "FAIL"
    out = args.out or os.path.join(REPO, "docs", "acceptance", f"{args.phase}.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    lines = [f"# {args.phase} acceptance evidence", "",
             f"- prefix: `{args.prefix}`",
             f"- status file: `{os.path.relpath(status, REPO) if status else '<missing>'}`",
             f"- rank logs: {len(ranks)}",
             f"- verdict: **{verdict}**", "", "| metric | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    open(out, "w").write("\n".join(lines) + "\n")
    print(f"{verdict}: {os.path.relpath(out, REPO)}")
    for k, v in rows:
        print(f"  {k}: {v}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
