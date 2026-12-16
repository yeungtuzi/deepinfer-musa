import json, sys
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "/h/deepinfer-musa/notes/p7_profile_r14e192g7.json"))
for ph in ("prefill", "decode"):
    p = d.get(ph, {})
    print("==", ph, "step_total", p.get("step_total_ms"))
    for o in (p.get("ops") or [])[:30]:
        print(f"{o.get('op',''):44s} calls={o.get('calls_per_step')} excl={o.get('excl_ms')} pct={o.get('pct')}")
