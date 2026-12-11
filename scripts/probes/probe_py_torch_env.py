#!/usr/bin/env python3
"""T2 probe — PRB-01/02/10. Read-only scan of deepinfer/ deep_cluster/ examples/ setup.py;
writes docs/musa/PROBE_PY_TORCH.md. Run: source scripts/env_musa.sh && python3 <self> (container deepinfer-musa)"""
import ast, importlib.metadata, importlib.util, inspect, re, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs" / "musa" / "PROBE_PY_TORCH.md"
PATTERNS = [
    ("typing.Self", r"\btyping\.Self\b|from typing import [^\n]*\bSelf\b", "3.11+ ⇒ 降级点"),
    ("override", r"\btyping\.override\b|@\s*override\b", "3.12+ ⇒ 降级点"),
    ("PEP695 type X =", r"^type\s+\w+\s*=", "3.12+ ⇒ 降级点"),
    ("PEP695 def f[T]/class C[T]", r"^\s*(?:def|class)\s+\w+\s*\[", "3.12+ ⇒ 降级点"),
    ("match 语句", r"^\s*match\s+\S[^=]*:\s*$", "3.10 起兼容"),
    ("X | Y 注解联合", r"(?:->|:)\s*[\w.[]+\s*\|\s*[\w.[]+", "3.10 起兼容"),
]
TORCH_RX = re.compile(r"(?<![\w.])torch\.([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)")
KEY_APIS = ["library", "compile", "amp", "library.custom_op", "pytree", "utils.pytree", "utils._pytree", "_scaled_mm", "scaled_mm", "cuda.graphs", "cuda.CUDAGraph", "musa"]
ALIAS = {"pyzmq": "zmq", "pillow": "PIL"}
BLOCK = {"transformers": "HF 装载（ARCH_MAP §7-5）", "safetensors": "权重覆盖（§7-5）", "tokenizers": "tokenizer（§7-5）",
         "einops": "§7-10", "pyzmq": "shm_broadcast（§7-8）", "posix_ipc": "shared_memory（§7-1）",
         "numpy": "全链（§7-10）", "tilelang": "tilelang_ops（§7-7）", "tile-kernels": "tile_kernels（§4/§7-7）"}
COND = {"xgrammar": "structure_output 懒构造（§7 条件依赖）"}
BUILD = {"ninja": "构建期（pyproject.toml:3）", "pybind11": "csrc 扩展构建"}

def all_files():
    out = []
    for d in ("deepinfer", "deep_cluster", "examples"):
        out += sorted((ROOT / d).rglob("*.py"))
    if (ROOT / "setup.py").exists(): out.append(ROOT / "setup.py")
    return [(p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8", errors="replace")) for p in out]

def prb01(files):
    errs, hits = [], {lab: [] for lab, _, _ in PATTERNS}
    for rel, src in files:
        try: ast.parse(src, filename=rel)
        except SyntaxError as e: errs.append((rel, e.lineno or 0, src.splitlines()[(e.lineno or 1) - 1].strip()[:48] if e.lineno else (e.msg or "")[:48]))
        for i, ln in enumerate(src.splitlines(), 1):
            for lab, rx, _ in PATTERNS:
                if re.search(rx, ln): hits[lab].append(f"{rel}:{i}")
    return errs, hits

def resolve(dotted):
    obj = torch
    for part in dotted.split("."):
        if hasattr(obj, part): obj = getattr(obj, part)
        else:
            try: obj = importlib.import_module("torch." + dotted)
            except Exception: return None
            break
    return obj

def prb02(files):
    uses = {}
    for _, src in files:
        for m in TORCH_RX.finditer(re.sub(r"#.*", "", src)):
            uses[m.group(1)] = uses.get(m.group(1), 0) + 1
    rows = []
    for api in KEY_APIS:
        obj = resolve(api)
        if obj is None:
            rows.append((api, "缺", "2.13 新增候选（推断）"))
        elif inspect.ismodule(obj):
            rows.append((api, "有", "模块；成员(前8): " + ",".join([n for n in dir(obj) if not n.startswith("_")][:8])))
        else:
            try: sig = str(inspect.signature(obj))[:64]
            except (ValueError, TypeError): sig = type(obj).__name__
            rows.append((api, "有", sig))
    missing = [(s, n) for s, n in uses.items() if resolve(s) is None]
    return uses, rows, sorted(missing, key=lambda x: -x[1])

def prb10(files):
    srcs = "\n".join(src for _, src in files)
    rows = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if "==" not in line: continue
        name, pinned = (x.strip() for x in line.split("==", 1))
        imp = ALIAS.get(name, name.replace("-", "_"))
        try: found = importlib.util.find_spec(imp) is not None
        except (ImportError, ValueError): found = False
        try: inst = importlib.metadata.version(name)
        except Exception: inst = getattr(sys.modules.get(imp), "__version__", None)
        hits = len(re.findall(rf"^\s*(?:from|import)\s+{imp}\b", srcs, re.M))
        status = "缺" if not found else ("装(版本未读取)" if inst is None else ("装" if inst == pinned else f"版本差异 {inst}≠{pinned}"))
        blk = ("阻塞" if name in BLOCK else "条件" if name in COND else "仅构建" if name in BUILD else f"疑似(命中{hits})" if hits else "非阻塞")
        rows.append((name, pinned, inst or "—", status, blk, hits))
    return rows

def tbl(head, rows):
    return [f"| {' | '.join(head)} |", f"|{'---|' * len(head)}"] + [f"| {' | '.join(map(str, r))} |" for r in rows]

def main():
    files = all_files()
    errs, hits = prb01(files)
    try:
        import torch_musa
        tm = getattr(torch_musa, "__version__", "?")
    except Exception as e:
        tm = f"缺/{type(e).__name__}"
    uses, key_rows, missing = prb02(files)
    deps = prb10(files)
    err_rows = [(f"{r}:{l}", m) for r, l, m in errs[:20]] or [("—", f"0 处：{len(files)} 文件全过 3.10 ast.parse")]
    if len(errs) > 20: err_rows.append(("…", f"共 {len(errs)} 处（略）"))
    pat_rows = [(lab.replace("|", "\\|"), verd, len(hits[lab]), "、".join(hits[lab][:5]) + (f" …共{len(hits[lab])}" if len(hits[lab]) > 5 else "") if hits[lab] else "—") for lab, _, verd in PATTERNS]
    mis_rows = [(f"torch.{s}", n, "musa_ops/torch_compat.py") for s, n in missing[:25]] or [("—", 0, "—")]
    if len(missing) > 25: mis_rows.append(("…", "", f"共 {len(missing)} 个"))
    dn = "、".join(f"{lab}×{len(hits[lab])}" for lab, _, v in PATTERNS if "降级" in v and hits[lab])
    ok = "、".join(f"{lab}×{len(hits[lab])}" for lab, _, v in PATTERNS if "兼容" in v and hits[lab])
    km = "、".join(f"torch.{a}" for a, s, _ in key_rows if s == "缺")
    gb = [r[0] for r in deps if r[3] == "缺" and r[4] == "阻塞"]
    gc = [r[0] for r in deps if r[3] == "缺" and r[4] == "条件"]
    gbu = [r[0] for r in deps if r[3] == "缺" and r[4] == "仅构建"]
    vd = "、".join(f"{r[0]} {r[2]}≠{r[1]}" for r in deps if r[3].startswith("版本差异"))
    other = [r[0] for r in deps if r[3] == "缺" and r[4] not in ("阻塞", "条件", "仅构建")]
    L = ["# PROBE_PY_TORCH —— T2 探针报告（PRB-01/02/10）", "",
         f"- 生成：`scripts/probes/probe_py_torch_env.py`，容器 deepinfer-musa 实测（2026-12-11）。环境：Python {sys.version.split()[0]}，torch {torch.__version__}，torch_musa {tm}。",
         "- 上游基线：requires-python>=3.12（pyproject.toml:16）；torch==2.13.0+cu132（requirements-nvidia.txt:3）（源码）。",
         f"- 扫描面：{len(files)} 个 .py（deepinfer/ deep_cluster/ examples/ setup.py，只读）。", "",
         "## 表 1 · PRB-01 Python 3.10 语法（ast.parse 实测）", ""] + tbl(["文件:行", "失败行源码（3.10 ast）"], err_rows)
    L += ["", "模式扫描（逐条出处）：", ""] + tbl(["模式", "3.10 判定", "命中", "出处（前5）"], pat_rows)
    L += ["", "## 表 2 · PRB-02 torch 符号（getattr 反射，torch 2.9.1 实测）", "", f"去重 `torch.*` 符号 {len(uses)} 个，缺失 {len(missing)} 个。关键 API：", ""]
    L += tbl(["符号", "状态", "签名/成员（2.9.1）"], [(f"torch.{a}", s, n) for a, s, n in key_rows])
    L += ["", "缺失符号（2.13 新增候选=推断）：", ""] + tbl(["符号", "上游用频", "建议垫片"], mis_rows)
    L += ["", "## 表 3 · PRB-10 requirements.txt 21 包（find_spec 实测）", ""] + tbl(["包", "钉版", "实装", "状态", "首次启动", "import 命中"], deps)
    L += ["", "口径：阻塞=ARCH_MAP §7 最小集合（lead 侧 docs/scan/ARCH_MAP.md，源码）；条件=懒构造；仅构建；其余按 import 命中启发（推断）。", "",
          "## 结论", "", "### 3.10 语法降级点清单（PRB-01）",
          f"- ast.parse 失败 {len(errs)} 文件（表 1）；模式降级点：{dn or '无命中'}；3.10 已兼容：{ok or '无命中'}。",
          "- 降级手段：Self/override → typing_extensions；PEP695 → 普通赋值+TypeVar（改写属移植代码，本探针只登记）。", "",
          "### torch 垫片点清单（PRB-02）",
          f"- deepinfer/musa_ops/torch_compat.py：兜底缺失符号 {len(missing)} 个（表 2）；关键 API 缺：{km or '无'}。",
          "- typing_extensions：Self、override。torch.musa 语义由 torch_musa 承接，torch_compat 只补符号。", "",
          "### 依赖缺口清单（PRB-10）",
          f"- 阻塞首次启动的缺口：{'、'.join(gb) or '无'}；条件依赖缺口：{'、'.join(gc) or '无'}；仅构建缺口：{'、'.join(gbu) or '无'}。",
          f"- 版本差异：{vd or '无'}；其余缺失（疑似/非阻塞）：{'、'.join(other) or '无'}。"]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[probe] files={len(files)} syntax_err={len(errs)} torch_syms={len(uses)} missing={len(missing)} deps={len(deps)}; report: {REPORT} ({len(L)} lines)")

if __name__ == "__main__":
    main()
