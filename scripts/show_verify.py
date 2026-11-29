"""Print a verification report as a table: one row per document, pass/fail per check, with reasons."""
import json, sys

path = sys.argv[1]
print(f"Report: {path}\n")
print(f'{"document":38} {"result":10} {"quality":8} {"complete":9} {"recency":8} {"unique":7}  reason')
for line in open(path):
    d = json.loads(line)
    c = d["checks"]
    mark = lambda k: "pass" if c.get(k, {}).get("passed") else "FAIL"
    reasons = "; ".join(f'{k}: {v["reason"][:60]}' for k, v in c.items() if v.get("passed") is False)
    result = "SKIPPED" if d.get("skipped") else ("PASS" if d["passed"] else "QUARANTINE")
    arch = f' [archives: {",".join(d["docs_to_archive"])}]' if d.get("docs_to_archive") else ""
    print(f'{d["source"]:38} {result:10} {mark("quality"):8} {mark("completeness"):9} {mark("recency"):8} {mark("uniqueness"):7}  {reasons}{arch}')
