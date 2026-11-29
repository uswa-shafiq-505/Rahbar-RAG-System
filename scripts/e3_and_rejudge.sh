#!/usr/bin/env bash
cd "$(dirname "$0")/.." && source .venv/bin/activate
export WINIP=$(ip route | awk '/default/ {print $3}'); export CHROMA_HOST=$WINIP CHROMA_PORT=8001 PYTHONPATH="$PWD/eval:$PWD"
python - <<'PY'
import os, chromadb
c = chromadb.HttpClient(host=os.environ["CHROMA_HOST"], port=8001)
print("rahbar_e3b chunks:", c.get_collection("rahbar_e3b").count())
PY
nohup bash scripts/start_api.sh 8004 rahbar_e3b > /tmp/api8004.log 2>&1 &
for i in $(seq 1 40); do curl -s localhost:8004/readyz | grep -q ready && break; sleep 3; done
LOG=eval/results/e3_run_$(date -u +%Y%m%dT%H%M%SZ).log
CHROMA_COLLECTION=rahbar_e3b python -m ragops.suite --out eval/results --api-url http://localhost:8004 --collection rahbar_e3b \
  --golden eval/golden.jsonl --chroma-host $WINIP --chroma-port 8001 --ollama-url http://$WINIP:11434 --seed 42 > "$LOG" 2>&1
f=$(grep -o 'eval/results/2[0-9T]*Z\.json' "$LOG" | tail -1)
echo "e3_drift -> $f" >> eval/results/final_runs_index.txt
pkill -f "port 8004"
python scripts/rejudge.py eval/results/20261129T105554Z.json eval/fixtures/labelled_answers_final.jsonl
git add -A eval scripts && git commit -m "A3: E3 drift, rejudge, gate demo" && git push
echo E3_AND_REJUDGE_DONE
