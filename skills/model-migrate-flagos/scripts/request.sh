#!/bin/bash

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Send a test chat request to a running local server.
# Usage: bash request.sh <MODEL_PATH_OR_NAME_OR_ID> [PORT]
# Env overrides: PROMPT (default prompt text), MAX_TOKENS (default 256), SERVED_MODEL (override model id)
set -euo pipefail

MODEL_ARG="${1:?Usage: request.sh <MODEL> [PORT]}"
PORT="${2:-8122}"
PROMPT="${PROMPT:-Explain the main advantage of vLLM in one sentence.}"
MAX_TOKENS="${MAX_TOKENS:-256}"

if [ -n "${SERVED_MODEL:-}" ]; then
    MODEL_ID="$SERVED_MODEL"
else
    MODEL_ID=$(curl -sf "http://127.0.0.1:${PORT}/v1/models" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['data'][0]['id'])" 2>/dev/null || echo "$MODEL_ARG")
fi

PAYLOAD=$(python3 -c '
import json, sys
print(json.dumps({
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": sys.argv[2]}],
    "max_tokens": int(sys.argv[3]),
    "temperature": 0.0,
}))
' "$MODEL_ID" "$PROMPT" "$MAX_TOKENS")

curl -sSf "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "$PAYLOAD"
echo
