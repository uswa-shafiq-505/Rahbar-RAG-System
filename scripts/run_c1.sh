#!/usr/bin/env bash
# Orchestrate the Part C1 baseline vs candidate experiment and exit 0 (RELEASE),
# 1 (REJECT), or 2 (precondition/reachability failure).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
[ -x "$PY" ] || PY="python3"

CHROMA_HOST="${CHROMA_HOST:-localhost}"
CHROMA_PORT="${CHROMA_PORT:-8000}"
API_URL="${API_URL:-http://localhost:8000}"
CANDIDATE_API_URL="${CANDIDATE_API_URL:-http://localhost:8001}"
BASELINE_COLLECTION="${BASELINE_COLLECTION:-rahbar}"
CANDIDATE_COLLECTION="${CANDIDATE_COLLECTION:-rahbar_candidate}"
CHANGE="${CHANGE:-chunk_size}"
EMBED_MODEL="${EMBED_MODEL:-nomic-embed-text}"
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --chroma-host)          CHROMA_HOST="$2"; shift 2 ;;
    --chroma-port)          CHROMA_PORT="$2"; shift 2 ;;
    --api-url|--baseline-api-url) API_URL="$2"; shift 2 ;;
    --candidate-api-url)    CANDIDATE_API_URL="$2"; shift 2 ;;
    --baseline-collection)  BASELINE_COLLECTION="$2"; shift 2 ;;
    --candidate-collection) CANDIDATE_COLLECTION="$2"; shift 2 ;;
    --change)               CHANGE="$2"; shift 2 ;;
    --embed-model)          EMBED_MODEL="$2"; shift 2 ;;
    --ollama-url)           OLLAMA_URL="$2"; shift 2 ;;
    --use-suite)            EXTRA_ARGS+=("--use-suite"); shift ;;
    -h|--help)
      echo "Usage: scripts/run_c1.sh [--chroma-host H] [--chroma-port P] [--api-url URL] [--candidate-api-url URL] [--baseline-collection C] [--candidate-collection C] [--change TYPE] [--use-suite]"
      exit 0 ;;
    *) echo "Unknown option: $1"; exit 2 ;;
  esac
done

curl -sf "http://${CHROMA_HOST}:${CHROMA_PORT}/api/v2/heartbeat" >/dev/null || {
  echo "Chroma unreachable at http://${CHROMA_HOST}:${CHROMA_PORT}"; exit 2;
}
for url in "$API_URL" "$CANDIDATE_API_URL"; do
  curl -sf "${url%/}/readyz" >/dev/null || {
    echo "API unreachable/not ready at ${url%/}/readyz"; exit 2;
  }
done

cand_count="$("$PY" -c "
import chromadb
c = chromadb.HttpClient(host='$CHROMA_HOST', port=int('$CHROMA_PORT'))
try:
    print(c.get_collection('$CANDIDATE_COLLECTION').count())
except Exception:
    print(0)
")"
if [ "${cand_count:-0}" -le 0 ]; then
  echo "Candidate collection empty — run k8s/candidate-ingest-job.yaml first"
  exit 2
fi

mkdir -p eval/results
exec "$PY" -m eval.change_experiment \
  --change "$CHANGE" \
  --baseline-collection "$BASELINE_COLLECTION" \
  --candidate-collection "$CANDIDATE_COLLECTION" \
  --api-url "$API_URL" \
  --candidate-api-url "$CANDIDATE_API_URL" \
  --chroma-host "$CHROMA_HOST" \
  --chroma-port "$CHROMA_PORT" \
  --embed-model "$EMBED_MODEL" \
  --ollama-url "$OLLAMA_URL" \
  --out eval/results \
  "${EXTRA_ARGS[@]}"
