#!/usr/bin/env bash
# Needs: chroma port-forward :8001, Ollama, API v1 on :8000 and API v2 on :8002 (scripts/start_api.sh).
cd "$(dirname "$0")/.." && source .venv/bin/activate
pgrep -f "ragops.suite" >/dev/null && { echo "another suite is running"; exit 1; }
export WINIP=$(ip route | awk '/default/ {print $3}') CHROMA_HOST=$(ip route | awk '/default/ {print $3}') CHROMA_PORT=8001
export PYTHONPATH="$PWD/eval:$PWD"
LOG=eval/results/final_runs_$(date -u +%Y%m%dT%H%M%SZ).log
suite() {  # label api_port collection
  echo "=== $1 start $(date -u +%FT%TZ)" | tee -a "$LOG"
  CHROMA_COLLECTION=$3 python -m ragops.suite --out eval/results --api-url http://localhost:$2 --collection $3 \
    --golden eval/golden.jsonl --chroma-host $WINIP --chroma-port 8001 \
    --ollama-url http://$WINIP:11434 --seed 42 >> "$LOG" 2>&1
  rc=$?
  echo "=== $1 end $(date -u +%FT%TZ) exit=$rc" | tee -a "$LOG"
  grep -o 'eval/results/2[0-9T]*Z\.json' "$LOG" | tail -1 | sed "s/^/$1 -> /" | tee -a eval/results/final_runs_index.txt
}
# 1) candidate v2, clean rerun
suite v2_clean 8002 rahbar
# 2) E3 drift: copy of live collection + Batch B chunks built by the fixed verified indexer (a3_demo)
python - <<'PY'
import os, chromadb
c = chromadb.HttpClient(host=os.environ["CHROMA_HOST"], port=8001)
src = c.get_collection("rahbar"); demo = c.get_collection("a3_demo")
try: c.delete_collection("rahbar_e3b")
except Exception: pass
try: dst = c.create_collection("rahbar_e3b", metadata=src.metadata or None)
except Exception: dst = c.create_collection("rahbar_e3b")
for col in (src, demo):
    off = 0
    while True:
        g = col.get(include=["embeddings","documents","metadatas"], limit=200, offset=off)
        if not g["ids"]: break
        dst.upsert(ids=g["ids"], embeddings=[[float(x) for x in e] for e in g["embeddings"]], documents=g["documents"], metadatas=g["metadatas"])
        off += 200
print("rahbar_e3b chunks:", dst.count())
PY
nohup bash scripts/start_api.sh 8004 rahbar_e3b > /tmp/api8004.log 2>&1 &
for i in $(seq 1 40); do curl -s localhost:8004/readyz | grep -q ready && break; sleep 3; done
suite e3_drift 8004 rahbar_e3b
pkill -f "port 8004"
# 3) optional second baseline run (stochasticity on the final set)
[ "${BASE2:-0}" = "1" ] && suite base_run2 8000 rahbar
echo ALL DONE | tee -a "$LOG"
