#!/usr/bin/env bash
# Part B full suite, twice with the same seed (stochasticity). API on :8000, collection rahbar.
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/eval:$PWD"
for i in 1 2; do
  echo "=== RUN $i start $(date -u +%FT%TZ)"
  python -m ragops.suite --out eval/results --api-url http://localhost:8000 --collection rahbar \
    --golden eval/golden.jsonl --chroma-host "$WINIP" --chroma-port 8001 \
    --ollama-url "http://$WINIP:11434" --seed 42 || echo "run $i exited $?"
  echo "=== RUN $i end $(date -u +%FT%TZ)"
done
