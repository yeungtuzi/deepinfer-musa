#!/usr/bin/env python3
"""Measure how much this port intrudes into upstream-owned files.

PLAN.md §1 caps the intrusion at 50 net lines. "Intrusion" counts only files that upstream owns
(the reference tree at ``$DEEPINFER_REFS``); files we add under ``deepinfer/musa_ops``,
``deepinfer/platforms/musa.py`` or ``.../tilelang_ops/musa`` are the port itself and are reported
separately, not counted.

Usage:
    python scripts/gates/upstream_intrusion.py
    python scripts/gates/upstream_intrusion.py --refs /root/lvllm/data/refs/deepinfer/deepinfer \\
        --repo . --limit 50 --out docs/acceptance/UPSTREAM_INTRUSION.md

Exit code: 0 when net added lines <= limit, 1 otherwise (so it can gate a release).
"""
from __future__ import annotations

import argparse
import difflib
import os
import sys

# Paths upstream owns. Everything else is either the port's own code or vendored material.
UPSTREAM_PREFIXES = (
    "deepinfer/model_executor/",
    "deepinfer/worker/",
    "deepinfer/hugging_face/",
    "deepinfer/engine/",
    "deepinfer/entrypoints/",
    "deepinfer/sampling_params.py",
    "deepinfer/config.py",
    "deepinfer/envs.py",
    "deepinfer/logger.py",
    "deepinfer/utils/",
    "csrc/",
    "examples/",
)
# The port's own additions, reported but not counted as intrusion.
PORT_PREFIXES = (
    "deepinfer/musa_ops/",
    "deepinfer/platforms/musa.py",
    "deepinfer/model_executor/layers/tilelang_ops/musa/",
)
SKIP_DIRS = {"__pycache__", ".git", ".venv", "notes", "build", "probe", "tests"}


def walk(root: str):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            path = os.path.join(dirpath, name)
            yield os.path.relpath(path, root)


def key(rel: str) -> bool:
    return rel.startswith(UPSTREAM_PREFIXES)


def port_own(rel: str) -> bool:
    return rel.startswith(PORT_PREFIXES)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default=os.environ.get("DEEPINFER_REFS", "/root/lvllm/data/refs/deepinfer/deepinfer"))
    ap.add_argument("--repo", default=".")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out", default="docs/acceptance/UPSTREAM_INTRUSION.md")
    args = ap.parse_args()

    refs, repo = args.refs, args.repo
    if not os.path.isdir(refs):
        print(f"reference tree not found: {refs}", file=sys.stderr)
        return 2

    ref_files = {f for f in walk(refs) if key(f)}
    repo_files = {f for f in walk(repo) if key(f)}

    added = removed = files_changed = 0
    rows: list[tuple[str, int, int]] = []
    for rel in sorted(ref_files & repo_files):
        with open(os.path.join(refs, rel), "rb") as fh:
            base = fh.read().decode("utf-8", "replace").splitlines()
        with open(os.path.join(repo, rel), "rb") as fh:
            cur = fh.read().decode("utf-8", "replace").splitlines()
        if base == cur:
            continue
        a = r = 0
        for line in difflib.unified_diff(base, cur, lineterm="", n=0):
            if line.startswith("+") and not line.startswith("+++"):
                a += 1
            elif line.startswith("-") and not line.startswith("---"):
                r += 1
        if a or r:
            rows.append((rel, a, r))
            added += a
            removed += r
            files_changed += 1

    deleted = sorted(ref_files - repo_files)
    new_upstream_paths = sorted(repo_files - ref_files)
    port_added = sum(1 for f in walk(repo) if port_own(f))
    net = added - removed

    verdict = "PASS" if net <= args.limit else "FAIL"
    lines = [
        "# 上游侵入统计", "",
        f"- 参照树：`{refs}`",
        f"- 统计口径：只算上游拥有的文件（`deepinfer/model_executor|worker|hugging_face|engine|entrypoints|utils`、`csrc`、`examples`）；"
        f"端口自身代码（`musa_ops`、`platforms/musa.py`、`tilelang_ops/musa`）单列不计入",
        f"- **净新增行：{net}**（+{added} / −{removed}），预算 {args.limit} ⇒ **{verdict}**",
        f"- 改动文件数：{files_changed}；上游文件被删：{len(deleted)}；上游路径下新增文件：{len(new_upstream_paths)}",
        f"- 端口自身文件数：{port_added}", "",
        "| 文件 | + | − |", "|---|---|---|",
    ]
    lines += [f"| `{rel}` | {a} | {r} |" for rel, a, r in rows]
    if deleted:
        lines += ["", "删除的上游文件："] + [f"- `{d}`" for d in deleted]
    if new_upstream_paths:
        lines += ["", "上游路径下新增的文件："] + [f"- `{n}`" for n in new_upstream_paths]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "w").write("\n".join(lines) + "\n")
    print(f"{verdict}: net={net} (+{added}/-{removed}) files={files_changed} -> {args.out}")
    for rel, a, r in rows:
        print(f"  {rel}: +{a}/-{r}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
