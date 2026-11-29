#!/usr/bin/env bash
# usage: scripts/start_api.sh PORT COLLECTION [VARIANT]
cd "$(dirname "$0")/.." && source .venv/bin/activate
ROOT=$PWD
WINIP=$(ip route | awk '/default/ {print $3}')
VAR=${3:-v1}
export RETRIEVER=chroma LLM_PROVIDER=ollama-host CHROMA_HOST=$WINIP CHROMA_PORT=8001 CHROMA_COLLECTION=${2:-rahbar} OLLAMA_URL=http://$WINIP:11434 LLM_SEED=42 PROMPT_VARIANT=$VAR
if [ "$VAR" = "v1" ]; then export TRACE_DIR=$ROOT/traces; else export TRACE_DIR=/tmp/traces_$VAR; fi
mkdir -p "$TRACE_DIR"; cd api && exec uvicorn app.main:app --port $1
