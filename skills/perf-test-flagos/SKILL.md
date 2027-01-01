---
name: perf-test-flagos
description: >
  Run performance benchmarks (vllm bench serve) on FlagOS 2.3 across 5 workload profiles
  with bounded concurrency, warmup and JSON metric parsing (req/s, output tok/s, TTFT,
  TPOT, P99 E2EL). Trigger phrases: 国产芯片推理压测, 多芯性能测试, 推理性能基准, multi-chip inference
  benchmark, vLLM serving benchmark, throughput latency test.
user-invokable: true
metadata:
  version: "2.3.0"
  category: "Benchmarking & Eval"
  sub_category: "Accuracy & Performance Test"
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


# Accuracy + Performance Test (FlagOS 2.3)

Serve the target model with the stack selected by `model-verify-flagos` and measure
throughput and latency across 5 workload profiles using `vllm bench serve`.

## Skill Components

```
perf-test-flagos/
├── SKILL.md
├── scripts/
│   ├── run_benchmark.py            # Single profile -> vllm bench serve JSON metrics (stdout JSON)
│   └── run_all_benchmarks.py       # Runs 5 profiles -> summary JSON + markdown table
└── references/
    └── benchmark-profiles.md       # Profile matrix, flags and metric mapping
```

## Prerequisites

- Running container with the FlagOS 2.3 stack installed.
- `model-verify-flagos` result for the model (`recommended_stack`: `full` or `base`).
  Do not benchmark a stack that failed native verification.
- Model path, TP size, and chosen stack flags (`VLLM_PLUGINS`, `USE_FLAGGEMS`, optional `FLAGCX_PATH`).

## Execution Flow

### Step 1: Start vLLM Server with a Tracked PID

Use stack flags from `model-verify-flagos`:
- `recommended_stack == "full"`: `VLLM_PLUGINS=fl`, `USE_FLAGGEMS=1` (`FLAGCX_PATH` only if validated with FlagCX).
- `recommended_stack == "base"`: `VLLM_PLUGINS=""`, `USE_FLAGGEMS=0`, `FLAGCX_PATH` unset.

Check port 8000 is free first, then start the server and write its PID to a file so
Step 4 stops **only** this server (never broad `pkill -f "vllm serve"` which can kill
unrelated jobs in the same container):

```bash
docker exec <CONTAINER> bash -c '
  if [ -f /tmp/perf_vllm.pid ] && kill -0 $(cat /tmp/perf_vllm.pid) 2>/dev/null; then
    echo "Existing perf server running"; exit 1
  fi
'
docker exec -d <CONTAINER> bash -c '
  echo $$ > /tmp/perf_vllm.pid
  export VLLM_PLUGINS="<fl_or_empty>" USE_FLAGGEMS="<1_or_0>"
  exec vllm serve <MODEL_PATH> \
    --tensor-parallel-size <TP_SIZE> \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 256 \
    --trust-remote-code \
    --port 8000 <EXTRA_ARGS> > /tmp/perf_vllm.log 2>&1
'
```

### Step 2: Wait for HTTP 200 on /health

vLLM `/health` returns HTTP 200 with an **empty body** — check HTTP status, not body text:

```bash
docker exec <CONTAINER> bash -c '
for i in $(seq 1 150); do
    code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/health || true)
    if [ "$code" = "200" ]; then
        echo "SERVER_READY"; exit 0
    fi
    sleep 2
done
echo "SERVER_TIMEOUT"; exit 1
'
```

If timeout, read `docker exec <CONTAINER> tail -n 100 /tmp/perf_vllm.log`, report and exit.

Get served model name:

```bash
docker exec <CONTAINER> bash -c 'curl -s http://127.0.0.1:8000/v1/models'
```

### Part A: Accuracy Test (Explicit Evaluation Only)

Accuracy testing is **SKIPPED by default** unless the user supplies a validated
FlagEval / lm-eval / plugin `adaptation-gate-cases` command and baseline thresholds.
Do not report placeholder accuracy as a pass. When supplied, record command, dataset,
metric and threshold in the report.

### Part B: Performance Benchmarks

Copy scripts into the container (keep them in the same directory — `run_all_benchmarks.py`
invokes `run_benchmark.py` by sibling path) and run:

```bash
docker exec <CONTAINER> mkdir -p /tmp/perf_scripts /data/results/perf
docker cp <SKILL_DIR>/scripts/run_benchmark.py <CONTAINER>:/tmp/perf_scripts/
docker cp <SKILL_DIR>/scripts/run_all_benchmarks.py <CONTAINER>:/tmp/perf_scripts/

docker exec <CONTAINER> python3 /tmp/perf_scripts/run_all_benchmarks.py \
    --model <SERVED_MODEL_NAME> \
    --tokenizer <MODEL_PATH> \
    --port 8000 \
    --output-dir /data/results/perf \
    --max-concurrency <OPTIONAL_OVERRIDE> \
    > <HOST_OUTPUT_DIR>/perf_report.json
```

`run_all_benchmarks.py` prints progress to stderr and JSON to stdout. Redirect on the
host to `<HOST_OUTPUT_DIR>/perf_report.json` (or run and parse stdout). Copy individual
artifacts out with `docker cp <CONTAINER>:/data/results/perf <HOST_OUTPUT_DIR>/`.

Each profile runs with `--percentile-metrics ttft,tpot,e2el`, warmup, `--max-concurrency`
and `--save-result`; a profile is marked PASS only when exit code is 0 and
`completed == num_prompts` and `failed == 0` and throughput was parsed. A single profile
failure does not skip remaining profiles.

### Step 3: Stop Only Our Server

```bash
docker exec <CONTAINER> bash -c '
if [ -f /tmp/perf_vllm.pid ]; then
  pid=$(cat /tmp/perf_vllm.pid)
  kill "$pid" 2>/dev/null || true
  sleep 5
  kill -9 "$pid" 2>/dev/null || true
  rm -f /tmp/perf_vllm.pid
fi
'
```

Confirm GPU memory released or remaining processes belong to their original owners
before starting follow-up runs.

### Step 4: Produce Report

```json
{
  "status": "PASS | PARTIAL | FAIL",
  "stage": "perf-test",
  "model": "<MODEL_PATH>",
  "tensor_parallel_size": 8,
  "flags": {"VLLM_PLUGINS": "fl", "USE_FLAGGEMS": "1", "FLAGCX_PATH": "<path or unset>"},
  "accuracy": {"status": "SKIPPED", "reason": "No validated evaluation command supplied"},
  "performance": {
    "status": "PASS | PARTIAL | FAIL",
    "profiles_passed": "5/5",
    "summary_table": "| Profile | ... |"
  }
}
```

Present the summary table from `summary_table` (columns: Profile, Input, Output,
Prompts, Req/s, Tok/s, vLLM TTFT(ms), vLLM TPOT(ms), P99 E2EL(ms), Status).
Clarify that default column `TTFT(ms)`/`TPOT(ms)` values in the table are **mean**
values (see metrics keys) and `P99 E2EL(ms)` is end-to-end P99.

## Examples

Compare native vs full FL stack on the same hardware (2 runs):

1. Run with `VLLM_PLUGINS=fl` (`recommended_stack="full"`) → save summary table as `<model>_fl.md`.
2. Run with `VLLM_PLUGINS=""` and `USE_FLAGGEMS=0` → save summary table as `<model>_native.md`.
3. Present both tables side by side with identical input/output lengths and concurrency.

## Troubleshooting

- **Metrics dict empty / throughput missing:** ensure vLLM 0.32 `vllm bench serve` ran and
  check `raw_output` for early request failure (wrong endpoint/model name or chat template error).
- **`completed` < `num_prompts`:** profile marked FAIL intentionally — inspect `raw_output`
  for server crash or request timeouts; check `/tmp/perf_vllm.log`.
- **`--backend openai-chat` chat template errors on base models:** pass
  `--extra-args "--backend openai --endpoint /v1/completions"` and override profile args
  or run `run_benchmark.py` directly for completions-only testing.

## Timeout Rules

| Operation | Timeout |
|---|---|
| Server startup | 300s (poll loop) |
| Per profile benchmark | 900s (`run_benchmark.py` internal timeout; parent timeout 960s) |
