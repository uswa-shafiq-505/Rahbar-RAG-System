import json, sys
R = json.load(open(sys.argv[1]))
pq = [q for q in R["e2e"]["per_question"] if not q["abstained"] and q["answer"].strip()]
tr = {}
for l in open("traces/traces-local.jsonl", encoding="utf-8"):
    try: d = json.loads(l)
    except Exception: continue
    tr[d.get("user_query") or d.get("query")] = d
out = "eval/fixtures/labelled_answers_final.jsonl"
done = {}
try:
    for l in open(out, encoding="utf-8"):
        d = json.loads(l); done[d["id"]] = d
except FileNotFoundError:
    pass
for q in pq:
    if q["id"] in done: continue
    t = tr.get(q["question"])
    print("=" * 78); print("Q:", q["question"]); print("ANSWER:", q["answer"])
    if t:
        for c in t.get("context", [])[:4]: print("--- EVIDENCE:", c["text"][:700].replace("\n", " "))
    else:
        print("(no trace found for this question; press s)")
    a = input("Is EVERY claim in ANSWER directly supported by EVIDENCE? y / n / s(skip) / q(quit): ").strip().lower()
    if a == "q": break
    if a not in ("y", "n"): continue
    rec = {"id": q["id"], "question": q["question"], "answer": q["answer"], "human_faithful": a == "y", "judge_faithful": q["judge_faithful"]}
    done[q["id"]] = rec
    with open(out, "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
n = len(done); agree = sum(r["human_faithful"] == r["judge_faithful"] for r in done.values())
print(f"\nlabelled {n}; judge agrees on {agree} ({agree / n:.3f})" if n else "nothing labelled")
