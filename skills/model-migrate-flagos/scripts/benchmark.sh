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

# Serving benchmark on a temporary isolated server (FlagOS 2.3 / vLLM 0.32 `vllm bench serve`).
# Usage: bash benchmark.sh <MODEL_PATH_OR_NAME> [TP_SIZE] [extra vllm serve args...]
# Env overrides: BENCH_PORT (default 8123, avoids local serve.sh port 8122), INPUT_LEN (4096),
# OUTPUT_LEN (1024), NUM_PROMPTS (64), MAX_CONCURRENCY (64), WARMUP_PROMPTS (8), HEALTH_TIMEOUT (600).
set -euo pipefail

MODEL_ARG="${1:?Usage: benchmark.sh <MODEL> [TP_SIZE] [extra vllm args...]}"
TP_SIZE="${2:-${TP_SIZE:-1}}"
if [ "$#" -ge 2 ]; then
    shift 2
else
    shift "$#"
fi

if [ -d "$MODEL_ARG" ]; then
    MODEL_PATH="$MODEL_ARG"
elif [ -d "${MODELS_DIR:-/models}/${MODEL_ARG}" ]; then
    MODEL_PATH="${MODELS_DIR:-/models}/${MODEL_ARG}"
else
    MODEL_PATH="$MODEL_ARG"
fi

BENCH_PORT="${BENCH_PORT:-8123}"
export VLLM_PLUGINS="${VLLM_PLUGINS-fl}"
export USE_FLAGGEMS="${USE_FLAGGEMS-1}"

PID_FILE="/tmp/vllm_migrate_bench_${BENCH_PORT}.pid"
LOG_FILE="/tmp/vllm_migrate_bench_${BENCH_PORT}.log"

cleanup() {
    if [ -f "$PID_FILE" ]; then
        local pid
        pid="$(cat "$PID_FILE")"
        kill "$pid" 2>/dev/null || true
        sleep 5
        kill -9 "$pid" 2>/dev/null || true
        rm -f "$PID_FILE"
    fi
}
trap cleanup EXIT

if curl -s -o /dev/null "http://127.0.0.1:${BENCH_PORT}/health"; then
    echo "ERROR: port ${BENCH_PORT} already has a service running; set BENCH_PORT to a free port." >&2
    exit 1
fi

echo "Starting benchmark server on port ${BENCH_PORT} (plugins=${VLLM_PLUGINS})..."
nohup vllm serve "$MODEL_PATH" \
    --port "$BENCH_PORT" \
    --tensor-parallel-size "$TP_SIZE" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}" \
    --trust-remote-code \
    "$@" > "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"

ELAPSED=0
TIMEOUT="${HEALTH_TIMEOUT:-600}"
until [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${BENCH_PORT}/health" || true)" = "200" ]; do
    if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "Benchmark server exited early. Last logs:" >&2
        tail -n 50 "$LOG_FILE" >&2 || true
        exit 1
    fi
    if [ "$ELAPSED" -ge "$TIMEOUT" ]; then
        echo "Server not ready after ${TIMEOUT}s. Last logs:" >&2
        tail -n 50 "$LOG_FILE" >&2 || true
        exit 1
    fi
    sleep 5
    ELAPSED=$((ELAPSED + 5))
done

MODEL_ID=$(curl -s "http://127.0.0.1:${BENCH_PORT}/v1/models" | python3 -c "import json,sys; print(json.load(sys.stdin)['data'][0]['id'])")

echo "Running benchmark against served model: ${MODEL_ID}"
vllm bench serve \
    --host 127.0.0.1 --port "$BENCH_PORT" \
    --backend openai --endpoint /v1/completions \
    --model "$MODEL_ID" --tokenizer "$MODEL_PATH" \
    --dataset-name random \
    --random-input-len "${INPUT_LEN:-4096}" --random-output-len "${OUTPUT_LEN:-1024}" \
    --num-prompts "${NUM_PROMPTS:-64}" --max-concurrency "${MAX_CONCURRENCY:-64}" \
    --num-warmups "${WARMUP_PROMPTS:-8}" \
    --seed 0 --ignore-eos --trust-remote-code
