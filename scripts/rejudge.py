"""Re-judge saved answers with a rubric that ignores citation markers; report agreement with hand labels."""
import json, os, sys, time, httpx, chromadb
res = sys.argv[1]; lab = sys.argv[2]
W = os.environ["WINIP"]; O = f"http://{W}:11434"
col = chromadb.HttpClient(host=W, port=8001).get_collection("rahbar")
labels = {}
for l in open(lab):
    if l.strip():
        d = json.loads(l); labels[d.get("question_id") or d.get("id") or d.get("qid")] = bool(d["human_faithful"])
def emb(t): return httpx.post(O + "/api/embeddings", json={"model": "nomic-embed-text", "prompt": t}, timeout=300).json()["embedding"]
def judge(q, ev, a):
    p = ("You judge whether an ANSWER is supported by EVIDENCE.\nReply JSON only: {\"faithful\": true|false, \"reason\": \"...\"}.\n"
         "faithful=true if the key facts of the ANSWER appear in the EVIDENCE. Ignore citation markers such as [1], formatting and wording.\n"
         "faithful=false if the ANSWER contradicts the EVIDENCE, states facts that are not in it, or does not answer the question.\n\n"
         f"QUESTION: {q}\n\nEVIDENCE:\n{ev}\n\nANSWER: {a}")
    r = httpx.post(O + "/api/generate", json={"model": "llama3.2:3b", "prompt": p, "stream": False, "format": "json", "options": {"temperature": 0}}, timeout=600).json()
    try: return bool(json.loads(r["response"])["faithful"])
    except Exception: return None
out = []
for q in json.load(open(res))["e2e"]["per_question"]:
    if q.get("abstained") or not q.get("answer"): continue
    hits = col.query(query_embeddings=[emb(q["question"])], n_results=5, include=["documents"])["documents"][0]
    out.append({"id": q["id"], "judge2": judge(q["question"], "\n\n".join(hits), q["answer"])})
ok = [o for o in out if o["judge2"] is not None]
faith = sum(o["judge2"] for o in ok) / len(ok)
both = [(o["judge2"], labels[o["id"]]) for o in ok if o["id"] in labels]
agree = sum(a == b for a, b in both) / len(both) if both else None
rep = {"source": res, "n_judged": len(ok), "faithfulness_judge2": round(faith, 4), "n_labelled_overlap": len(both),
       "agreement_with_hand_labels": None if agree is None else round(agree, 4), "per_question": out}
fn = f"eval/results/rejudge_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
json.dump(rep, open(fn, "w"), indent=1)
print(fn, {k: v for k, v in rep.items() if k != "per_question"})
