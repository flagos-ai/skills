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

# Manage native upstream vLLM GT server on a remote machine via SSH.
# GT baseline runs with VLLM_PLUGINS="" (from config env_vars) to isolate native vLLM.
# Usage:
#   bash e2e_remote_serve.sh start  <config.json> <MODEL_NAME_OR_PATH>
#   bash e2e_remote_serve.sh stop   <config.json>
#   bash e2e_remote_serve.sh status <config.json>
#   bash e2e_remote_serve.sh logs   <config.json>
# Set DRY_RUN=1 to print remote commands without executing SSH (for review/testing).
set -euo pipefail

ACTION="${1:?Usage: e2e_remote_serve.sh <start|stop|status|logs> <config.json> [MODEL]}"
CONFIG="${2:?Usage: e2e_remote_serve.sh <start|stop|status|logs> <config.json> [MODEL]}"

eval "$(python3 - "$CONFIG" <<'PYEOF'
import json
import shlex
import sys

cfg = json.load(open(sys.argv[1], encoding="utf-8"))
gt = cfg["gt_machine"]
ss = cfg["shared_storage"]
env_vars = gt.get("env_vars", {})
# Use shlex.quote on each KEY=VALUE token so empty values (VLLM_PLUGINS='') stay intact.
env_str = " ".join(shlex.quote(f"{k}={v}") for k, v in env_vars.items())
fields = {
    "GT_HOST": gt["host"],
    "GT_USER": gt.get("ssh_user", "root"),
    "GT_SSH_PORT": str(gt.get("ssh_port", 22)),
    "GT_SSH_KEY": gt.get("ssh_key", "~/.ssh/id_ed25519"),
    "GT_CONTAINER": gt.get("docker_container", ""),
    "GT_CONDA_ENV": gt.get("conda_env", ""),
    "GT_VLLM_PORT": str(gt.get("vllm_port", 8123)),
    "GT_GPU_IDS": gt.get("gpu_ids", "0"),
    "GT_TP": str(gt.get("tensor_parallel_size", 1)),
    "GT_EXTRA_ARGS": gt.get("extra_serve_args", "--trust-remote-code"),
    "MODELS_DIR": ss.get("models_dir", "/models"),
    "GT_ENV_VARS": env_str,
}
for k, v in fields.items():
    print(f"{k}={shlex.quote(v)}")
PYEOF
)"

SSH_CMD=(ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -p "${GT_SSH_PORT}" -i "${GT_SSH_KEY}" "${GT_USER}@${GT_HOST}")
PID_REMOTE="/tmp/vllm_gt_server.pid"
LOG_REMOTE="/tmp/vllm_gt_server.log"

run_ssh() {
    if [ "${DRY_RUN:-0}" = "1" ]; then
        printf 'DRY_RUN ssh:'; printf ' %q' "$@"; printf '\n'
    else
        "${SSH_CMD[@]}" "$@"
    fi
}

# Wrap an inner command string for optional conda and docker execution.
wrap_inner() {
    local inner="$1"
    if [ -n "${GT_CONDA_ENV}" ]; then
        inner="/root/miniconda3/bin/conda run --no-capture-output -n ${GT_CONDA_ENV} bash -c $(printf '%q' "$inner")"
    fi
    if [ -n "${GT_CONTAINER}" ]; then
        printf 'docker exec %s bash -c %s' "${GT_CONTAINER}" "$(printf '%q' "$inner")"
    else
        printf '%s' "$inner"
    fi
}

case "${ACTION}" in
    start)
        MODEL="${3:?start requires <MODEL_NAME_OR_PATH>}"
        if [ -d "${MODELS_DIR}/${MODEL}" ] || [ ! -d "$MODEL" ] && [[ "$MODEL" != /* ]]; then
            MODEL_PATH="${MODELS_DIR}/${MODEL}"
        else
            MODEL_PATH="$MODEL"
        fi

        # Refuse to touch unrelated running servers on the GT port.
        if [ "${DRY_RUN:-0}" != "1" ] && curl -s --connect-timeout 3 "http://${GT_HOST}:${GT_VLLM_PORT}/health" >/dev/null 2>&1; then
            if ! run_ssh "$(wrap_inner "test -f ${PID_REMOTE}")"; then
                echo "ERROR: port ${GT_VLLM_PORT} is already serving but not owned by ${PID_REMOTE}; refusing to kill it." >&2
                exit 1
            fi
            echo "Stopping previous GT server started by this script..."
            run_ssh "$(wrap_inner "kill \$(cat ${PID_REMOTE}) 2>/dev/null || true")"
            sleep 3
        fi

        LAUNCH_INNER="nohup env CUDA_VISIBLE_DEVICES=${GT_GPU_IDS} ${GT_ENV_VARS} vllm serve ${MODEL_PATH} --host 0.0.0.0 --port ${GT_VLLM_PORT} --tensor-parallel-size ${GT_TP} ${GT_EXTRA_ARGS} > ${LOG_REMOTE} 2>&1 & echo \$! > ${PID_REMOTE}"
        echo ">>> Starting native GT vLLM server on ${GT_HOST}:${GT_VLLM_PORT} for ${MODEL_PATH}"
        run_ssh "$(wrap_inner "${LAUNCH_INNER}")"

        if [ "${DRY_RUN:-0}" = "1" ]; then
            exit 0
        fi

        ELAPSED=0
        MAX_WAIT="${MAX_WAIT_SECONDS:-600}"
        while [ "${ELAPSED}" -lt "${MAX_WAIT}" ]; do
            if curl -s -o /dev/null -w '%{http_code}' "http://${GT_HOST}:${GT_VLLM_PORT}/health" | grep -q '^200$'; then
                echo "GT server is ready at ${GT_HOST}:${GT_VLLM_PORT}"
                exit 0
            fi
            sleep 15
            ELAPSED=$((ELAPSED + 15))
            echo "Waiting... (${ELAPSED}s / ${MAX_WAIT}s)"
        done
        echo "GT server failed to start within ${MAX_WAIT}s. Check: bash $0 logs ${CONFIG}" >&2
        exit 1
        ;;

    stop)
        echo ">>> Stopping GT server started by this script on ${GT_HOST}..."
        run_ssh "$(wrap_inner "if [ -f ${PID_REMOTE} ]; then kill \$(cat ${PID_REMOTE}) 2>/dev/null || true; sleep 3; kill -9 \$(cat ${PID_REMOTE}) 2>/dev/null || true; rm -f ${PID_REMOTE}; fi")"
        echo "GT server stop requested"
        ;;

    status)
        if curl -sf --connect-timeout 5 "http://${GT_HOST}:${GT_VLLM_PORT}/health" >/dev/null 2>&1; then
            echo "GT server is healthy at ${GT_HOST}:${GT_VLLM_PORT}"
            exit 0
        fi
        echo "GT server is not reachable"
        exit 1
        ;;

    logs)
        run_ssh "$(wrap_inner "tail -n 50 ${LOG_REMOTE} 2>/dev/null || echo 'No log file found'")"
        ;;

    *)
        echo "Unknown action: ${ACTION}" >&2
        exit 1
        ;;
esac
