"""Judge one rank-0 `GEN OK ... OUTPUT='...'` line for the P4 gate.

Usage: python3 scripts/gates/p4_text_check.py <file-with-the-gen-line>

Pass criterion (PLAN.md P4.2): the generated text is non-empty, valid UTF-8, at least 80%
printable, and not a degenerate repetition (longest run of one repeated character <= 40% of the
text). Exit 0 on pass, 1 on fail.

Kept in its own file rather than inlined in p4.sh: the inline `python3 -c '...'` block carried a
`raw.strip("'\"")` line whose quoting broke bash parsing of the whole gate script (bash -n:
"unexpected EOF while looking for matching `\"`").
"""
import ast
import sys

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
ok = len(text.strip()) >= 4 and printable >= 0.8 and ratio <= 0.4
print("  text: %r" % text)
print("  printable=%.2f longest_run_ratio=%.2f chars=%d" % (printable, ratio, len(text)))
print("  [%s] text plausibility" % ("ok" if ok else "x"))
sys.exit(0 if ok else 1)
