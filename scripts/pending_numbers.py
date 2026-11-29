import json, os
R = "eval/results/"
idx = {}
if os.path.exists(R + "final_runs_index.txt"):
    for l in open(R + "final_runs_index.txt"):
        if " -> " in l:
            k, v = l.strip().split(" -> "); idx[k] = v
L = lambda p: json.load(open(p if p.startswith("eval") else R + p))
b1 = L("20261129T105554Z.json")
M = ["embedding_gap","recall_at_3","recall_at_5","mrr","ndcg_at_5","faithfulness","citation_validity","abstention_correctness","latency_p50","latency_p95"]
def table(title, a, b, la, lb):
    print(f"\n### {title}\n| Metric | {la} | {lb} | Delta |\n|---|---|---|---|")
    for k in M:
        x, y = a["metrics"].get(k), b["metrics"].get(k)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            print(f"| {k} | {x:.4f} | {y:.4f} | {y-x:+.4f} |")
for key, title in (("v2_clean", "C1: prompt v1 (baseline) vs v2 (candidate)"), ("e3_drift", "E3: before vs after ingesting Batch B")):
    if key in idx:
        d = L(idx[key]); fails = sum("api request failed" in (q.get("judge_reason") or "") for q in d["e2e"]["per_question"])
        table(title + f"  [file {idx[key]}, API failures {fails}/37]", b1, d, "before/v1", "after/v2")
    else:
        print("missing in index:", key)
