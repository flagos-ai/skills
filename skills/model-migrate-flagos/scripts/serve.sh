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

# Start local vLLM server with the FL plugin for verification (E2E or manual testing).
# Usage: bash serve.sh <MODEL_PATH_OR_NAME> [PORT] [TP_SIZE] [extra vllm serve args...]
# Environment overrides:
#   MODELS_DIR (default /models, used only when first arg is a bare name found there)
#   VLLM_PLUGINS (default: fl — plugin baseline; pass "" for native baseline)
#   USE_FLAGGEMS (default: 1)
set -euo pipefail

MODEL_ARG="${1:?Usage: serve.sh <MODEL> [PORT] [TP_SIZE] [extra vllm args...]}"
PORT="${2:-8122}"
TP_SIZE="${3:-${TP_SIZE:-1}}"
shift 1
if [ "$#" -ge 3 ]; then
    shift 3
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

# Enable FL plugin and dispatch by default — do NOT disable FL dispatch on the local plugin server.
export VLLM_PLUGINS="${VLLM_PLUGINS-fl}"
export VLLM_FL_PREFER_ENABLED="${VLLM_FL_PREFER_ENABLED-true}"
export USE_FLAGGEMS="${USE_FLAGGEMS-1}"
export VLLM_USE_DEEP_GEMM="${VLLM_USE_DEEP_GEMM-0}"

exec vllm serve "$MODEL_PATH" \
    --host "${HOST:-0.0.0.0}" \
    --port "$PORT" \
    --tensor-parallel-size "$TP_SIZE" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}" \
    --trust-remote-code \
    "$@"
