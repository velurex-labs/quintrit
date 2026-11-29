#!/usr/bin/env bash
# Requests to a running quintrit-server with curl. See README.md.
set -euo pipefail

URL="${QUINTRIT_URL:-http://127.0.0.1:8080}"
AUTH=()
if [ -n "${QUINTRIT_API_KEY:-}" ]; then
    AUTH=(-H "Authorization: Bearer ${QUINTRIT_API_KEY}")
fi

request() {
    # --fail-with-body: a refused request ends the script and still shows why.
    curl --silent --show-error --fail-with-body --no-buffer ${AUTH[@]+"${AUTH[@]}"} "$@"
    printf '\n'
}

echo "== Health"
request "$URL/health"

echo "== Models"
request "$URL/v1/models"

echo "== Chat completion"
request "$URL/v1/chat/completions" -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "What is ternary computing?"}],
  "max_tokens": 64,
  "temperature": 0
}'

echo "== Chat completion, streamed"
request "$URL/v1/chat/completions" -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "Name the three digits of balanced ternary."}],
  "max_tokens": 48,
  "temperature": 0,
  "stream": true,
  "stream_options": {"include_usage": true}
}'

echo "== Text completion"
request "$URL/v1/completions" -H "Content-Type: application/json" -d '{
  "prompt": "Ternary computing is",
  "max_tokens": 32,
  "stop": ["\n\n"]
}'
