"""Judge one rank-0 `GEN OK ... OUTPUT='...'` line for the P4 gate.

Usage: python3 scripts/gates/p4_text_check.py <file-with-the-gen-line>

Pass criterion (PLAN.md P4.2): the generated text is non-empty, valid UTF-8, mostly printable,
has meaningful non-special-token content, and is not a single-char or periodic substring
repetition. Exit 0 on pass, 1 on fail.

Kept in its own file rather than inlined in p4.sh: the inline `python3 -c '...'` block carried a
`raw.strip("'\"")` line whose quoting broke bash parsing of the whole gate script (bash -n:
"unexpected EOF while looking for matching `\"`").
"""
import ast
import re
import sys

_SPECIAL_TOKEN_RE = re.compile(r"<｜[^｜]+｜>|<\|[^|]+\|>")


def _max_repeat_coverage(s: str) -> float:
    """Fraction of `s` covered by the longest contiguous repeat of any unit of length 1..64."""
    n = len(s)
    if n < 2:
        return 0.0
    best = 1
    max_p = min(64, n // 2)
    for p in range(1, max_p + 1):
        i = 0
        while i + 2 * p <= n:
            unit = s[i : i + p]
            j = i + p
            while j + p <= n and s[j : j + p] == unit:
                j += p
            if j > i + p:
                if j - i > best:
                    best = j - i
                i = j - p + 1
            else:
                i += 1
    return best / n


with open(sys.argv[1], encoding="utf-8") as f:
    line = f.read()
raw = line.split("OUTPUT=", 1)[1].strip() if "OUTPUT=" in line else ""
try:
    text = ast.literal_eval(raw)
except Exception:
    text = raw.strip("'\"")
if not isinstance(text, str):
    text = str(text)
bad = [c for c in text if not (c.isprintable() or c in "\n\t")]
printable = 1.0 - (len(bad) / max(1, len(text)))
runs = cur = 1
for a, b in zip(text, text[1:]):
    cur = cur + 1 if a == b else 1
    runs = max(runs, cur)
ratio = runs / max(1, len(text))

cleaned = _SPECIAL_TOKEN_RE.sub("", text).strip()
non_special_chars = len(cleaned)
stripped = text.strip()
max_repeat_cov = _max_repeat_coverage(stripped)

ok = (
    len(stripped) >= 4
    and printable >= 0.8
    and ratio <= 0.4
    and non_special_chars >= 4
    and (len(stripped) < 16 or max_repeat_cov <= 0.60)
)
print("  text: %r" % text)
print(
    "  printable=%.2f longest_run_ratio=%.2f max_repeat_cov=%.2f non_special_chars=%d chars=%d"
    % (printable, ratio, max_repeat_cov, non_special_chars, len(text))
)
print("  [%s] text plausibility" % ("ok" if ok else "x"))
sys.exit(0 if ok else 1)
