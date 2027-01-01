---
name: model-verify-flagos
description: >
  Verify a serving stack on FlagOS 2.3 with clean A/B isolation: native vLLM
  (VLLM_PLUGINS="" and USE_FLAGGEMS=0) vs FL plugin stack (VLLM_PLUGINS=fl,
  USE_FLAGGEMS=1). Self-contained offline and serve scripts plus layer-diff
  classification. Use for multi-chip model verification and precision parity. Trigger
  phrases: 精度对齐, 国产芯片模型验证, 推理精度对比, 模型精度校验, multi-chip accuracy verification, model parity
  check.
user-invokable: true
metadata:
  version: "2.3.0"
  category: "Benchmarking & Eval"
  sub_category: "Deployment A/B Verification"
allowed-tools: "Bash(*) Read Edit Write Glob Grep WebSearch WebFetch AskUserQuestion"
---

<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->


# Target Model Verification (A/B Isolation)

Compare the **native vLLM baseline** against the **FL plugin multi-chip stack** on the
same model, hardware and runtime settings to localize failures to FlagGems, FlagTree,
FlagCX or `vllm-plugin-FL`.

## Why `VLLM_PLUGINS` Matters on vLLM 0.32

In vLLM 0.32 (`vllm/plugins/__init__.py`), an **unset** `VLLM_PLUGINS` loads **all**
installed plugins (including `fl`), whereas `VLLM_PLUGINS=""` loads **none**. This is
also the native-baseline convention in FEP-0140. Therefore:

| Variable | Run A: Native baseline (OFF) | Run B: FL stack (ON) |
|---|---|---|
| `VLLM_PLUGINS` | `""` (empty string — disables all plugins) | `fl` |
| `USE_FLAGGEMS` | `0` | `1` |
| `FLAGCX_PATH` | unset | set **only if** FlagCX is intentionally used and verified |

## Skill Components (Self-Contained)

No external `env-verify` skill is required — all test scripts ship in this directory:

```
model-verify-flagos/
├── SKILL.md
├── scripts/
│   ├── run_offline_inference.py    # Offline LLM test -> JSON file (--output)
│   ├── test_serve_mode.py          # vllm serve + HTTP 200 health + completions -> JSON
│   └── diff_analysis.py            # Compare two JSON results -> conclusion (stdout)
└── references/
    ├── multichip-errors.md         # Component patterns & diff truth table
    └── error-classification.md     # Base layer classification
```

Note on JSON I/O: `run_offline_inference.py` and `test_serve_mode.py` write clean JSON
to the `--output` file **inside the container** and send human logs to stderr. Always
`docker cp` result files back to the host before running `diff_analysis.py` on the host.

## Prerequisites

- Running container with the FlagOS 2.3 software stack installed (`install-stack-flagos`).
- User-provided target model path (local path inside container, or ModelScope/HF ID).

## Execution Flow

### Step 1: Gather Model and Runtime Parameters

Ask the user (via AskUserQuestion if missing):

1. **Model path** (required) — local path in container or remote model ID
2. **TP size** (`--tensor-parallel-size`) — default to device count
3. **Platform runtime flags** — e.g. `--enforce-eager` on eager-only/validated configs
   (Tsingmicro on 0.32 is eager-only; check plugin `docs/usage/<vendor>.md`)
4. **Whether to include FlagCX in Run B** — default **NO** (keep vendor default NCCL/HCCL;
   only set `FLAGCX_PATH` if FlagCX was installed and requested by user)
5. **Host result directory** — default `mktemp -d /tmp/model-verify.XXXXXX`

Device count default:

```bash
docker exec <CONTAINER> python3 -c "import torch; print(torch.cuda.device_count() or 1)"
```

If model path is a remote ID (not starting with `/`), download with ModelScope into a
user-confirmed directory:

```bash
docker exec <CONTAINER> python3 -c "from modelscope import snapshot_download; snapshot_download('<MODEL_ID>', local_dir='<TARGET_DIR>')"
```

Verify local `config.json` exists before running.

### Step 2: Copy Scripts into Container

```bash
docker cp <SKILL_DIR>/scripts/run_offline_inference.py <CONTAINER>:/tmp/
docker cp <SKILL_DIR>/scripts/test_serve_mode.py <CONTAINER>:/tmp/
export HOST_RUN_DIR=$(mktemp -d /tmp/model-verify.XXXXXX)
```

### Step 3: Run A — Native Baseline (Plugins OFF)

Run offline and serve sequentially (never concurrently on the same GPUs):

```bash
docker exec <CONTAINER> bash -c '
  export VLLM_PLUGINS="" USE_FLAGGEMS=0
  unset FLAGCX_PATH
  timeout 900 python3 /tmp/run_offline_inference.py \
    --model <MODEL_PATH> --tp <TP_SIZE> <ENFORCE_EAGER_FLAG> \
    --output /tmp/run_a_offline.json
'

docker exec <CONTAINER> bash -c '
  export VLLM_PLUGINS="" USE_FLAGGEMS=0
  unset FLAGCX_PATH
  timeout 900 python3 /tmp/test_serve_mode.py \
    --model <MODEL_PATH> --tp <TP_SIZE> <ENFORCE_EAGER_FLAG> \
    --health-timeout 300 --output /tmp/run_a_serve.json \
    --log-file /tmp/run_a_serve.log
'
```

`timeout` return code may be non-zero on failure; the scripts still write their JSON
report before exiting (except hard timeout kill — handle missing file in Step 6).

### Step 4: Run B — Full Multi-Chip Stack (FL Plugin ON)

Skip Run B only if FlagGems, FlagTree and the FL plugin are all absent/uninstalled.
When FlagCX is **not** selected, omit `FLAGCX_PATH` assignment and add `unset FLAGCX_PATH`.

```bash
docker exec <CONTAINER> bash -c '
  export VLLM_PLUGINS=fl USE_FLAGGEMS=1
  <FLAGCX_EXPORT_OR_UNSET>
  timeout 900 python3 /tmp/run_offline_inference.py \
    --model <MODEL_PATH> --tp <TP_SIZE> <ENFORCE_EAGER_FLAG> \
    --output /tmp/run_b_offline.json
'

docker exec <CONTAINER> bash -c '
  export VLLM_PLUGINS=fl USE_FLAGGEMS=1
  <FLAGCX_EXPORT_OR_UNSET>
  timeout 900 python3 /tmp/test_serve_mode.py \
    --model <MODEL_PATH> --tp <TP_SIZE> <ENFORCE_EAGER_FLAG> \
    --port 8001 --health-timeout 300 --output /tmp/run_b_serve.json \
    --log-file /tmp/run_b_serve.log
'
```

### Step 5: Diff Analysis on Host

Copy result JSONs from container to host and run `diff_analysis.py` for both offline
and serve phases:

```bash
for f in run_a_offline.json run_b_offline.json run_a_serve.json run_b_serve.json; do
  docker cp <CONTAINER>:/tmp/$f "$HOST_RUN_DIR/$f" || true
done

python3 <SKILL_DIR>/scripts/diff_analysis.py \
  --run-a "$HOST_RUN_DIR/run_a_offline.json" \
  --run-b "$HOST_RUN_DIR/run_b_offline.json" > "$HOST_RUN_DIR/diff_offline.json"
```

If a result file is missing (e.g. killed by outer `timeout`), synthesize
`{"status": "FAIL", "error": "Timed out or killed before writing JSON"}` so
`diff_analysis.py` can classify it. Read
[references/multichip-errors.md](references/multichip-errors.md) and
[references/error-classification.md](references/error-classification.md) to interpret.

### Step 6: Produce Report

```json
{
  "status": "PASS | PARTIAL | FAIL",
  "stage": "model-verify",
  "model": "<MODEL_PATH>",
  "tensor_parallel_size": 8,
  "run_a_without_multichip": {
    "flags": {"VLLM_PLUGINS": "", "USE_FLAGGEMS": "0", "FLAGCX_PATH": "unset"},
    "phase_a_offline": "PASS | FAIL",
    "phase_b_serve": "PASS | FAIL",
    "output_sample": "..."
  },
  "run_b_with_multichip": {
    "flags": {"VLLM_PLUGINS": "fl", "USE_FLAGGEMS": "1", "FLAGCX_PATH": "<path or unset>"},
    "skipped": false,
    "phase_a_offline": "PASS | FAIL",
    "phase_b_serve": "PASS | FAIL"
  },
  "diff_offline": {"conclusion": "BOTH_PASS", "multichip_component": null},
  "diff_serve": {"conclusion": "BOTH_PASS", "multichip_component": null},
  "recommended_stack": "full | base | none",
  "host_results_dir": "/tmp/model-verify.XXXXXX"
}
```

**Status / `recommended_stack` logic:**

- Run A native baseline fails → `status: FAIL`, `recommended_stack: none` (do **not**
  blame FlagGems/FlagTree/FlagCX until native baseline works).
- Run A passes and Run B passes (offline + serve) → `status: PASS`, `recommended_stack: full`.
- Run A passes and Run B fails any phase → `status: PARTIAL`, `recommended_stack: base`
  (or report partial if only serve failed while offline passed — flag explicitly in notes).

## Troubleshooting

| Problem | Action |
|---|---|
| Run A also fails | Native vLLM / vendor image issue — check driver, memory, `enforce_eager` or model compatibility; do not debug FlagGems yet. |
| Run B OOM | Lower `--gpu-memory-utilization` or model context length, or increase TP after checking device count. Never kill other users' processes automatically. |
| Server startup timeout | Inspect `--log-file` tail (`log_tail` field) and confirm port is free (`test_serve_mode.py` uses distinct ports 8000/8001). |
| `VLLM_PLUGINS=""` syntax in shell | Use double quotes so bash exports an empty string variable (not literal quotes `""` or `''`). |

## Timeout Rules

| Operation | Timeout |
|---|---|
| Model download | 1800s (confirm with user for large weights) |
| Offline run (model load + generate) | 900s |
| Serve run (startup + health + request) | 900s (`--health-timeout 300`) |
| Diff analysis | 30s |
