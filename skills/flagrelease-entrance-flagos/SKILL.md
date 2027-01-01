---
name: flagrelease-entrance-flagos
description: >
  FlagRelease pipeline orchestrator on FlagOS 2.3: runs install-stack-flagos, optional
  smoke check, model-verify-flagos (native vs FL A/B) and perf-test-flagos with structured
  state handoff and final report. Trigger phrases: 模型迁移发版, 多芯一键适配, 国产芯片发版流水线, 模型发版验证,
  multi-chip model release pipeline, FlagRelease workflow.
user-invokable: true
metadata:
  version: "2.3.0"
  category: "Deployment & Release"
  sub_category: "Release Pipeline"
allowed-tools: "Bash(*) Read Edit Write Glob Grep WebSearch WebFetch AskUserQuestion Agent"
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


# FlagRelease Pipeline Orchestrator (FlagOS 2.3)

End-to-end LLM deployment + verification + benchmarking pipeline for multi-chip
backends on FlagOS 2.3. Orchestrates sibling skills **using their actual directory names**.

## Sub-Skills (Real Paths in This Repository)

| Step | Directory | Entry file | Role |
|---|---|---|---|
| 0 (prerequisite) | `../gpu-container-setup-flagos/` | `../gpu-container-setup-flagos/SKILL.md` | Container + PyTorch + accelerator mount |
| 1 | `../install-stack-flagos/` | `../install-stack-flagos/SKILL.md` | Install FlagOS 2.3 stack and validate gate |
| 2 (optional) | *(scripts from step 3 skill)* | `../model-verify-flagos/scripts/run_offline_inference.py` | Small-model smoke test (no separate `env-verify` skill required) |
| 3 | `../model-verify-flagos/` | `../model-verify-flagos/SKILL.md` | Native (`VLLM_PLUGINS=""`) vs FL (`VLLM_PLUGINS=fl`) A/B verification |
| 4 | `../perf-test-flagos/` | `../perf-test-flagos/SKILL.md` | Performance profiles on verified stack |

> **Important:** This repository does **not** contain an `env-verify-flagos` directory.
> Do not read legacy short env-verify paths or copy scripts from a non-existent env-verify directory. All scripts
> needed for smoke and model verification live in `../model-verify-flagos/scripts/`.

## Pipeline Overview

```
[Prerequisite: running container with PyTorch + accelerator access]
        │
        ▼
install-stack-flagos  → Install/verify FlagOS 2.3 stack (gate: vLLM + plugin)
        │ gate_passed == true
        ▼
Optional smoke check  → run_offline_inference.py on user-approved small model
        │              (can SKIP — model-verify Run A is authoritative native baseline)
        ▼
model-verify-flagos   → Target model Run A (native) vs Run B (FL stack)
        │              → recommended_stack: full | base | none
        │ none → STOP
        ▼
perf-test-flagos      → 5 benchmark profiles on recommended_stack
        │
        ▼
   Final Report
```

## Prerequisites

- A running Docker container with PyTorch installed and accelerator accessible.
- Container name known (e.g. `flagrelease-worker`). Verify:

```bash
docker inspect --format='{{.State.Status}}' <CONTAINER> | grep -q running
```

Read [references/pipeline-state.md](references/pipeline-state.md) for state schema.

## Execution Flow

### Step 0: Gather Initial Context

Collect from the user (ask via AskUserQuestion when missing):

- Container name (or detect from `docker ps --format '{{.Names}}'`)
- Target model path (required for step 3) and TP size
- Target vLLM line (default `0.32.0`; `0.24.0` only on explicit request)
- Whether to run an optional smoke model before target verification

Initialize pipeline state per [references/pipeline-state.md](references/pipeline-state.md).

### Step 1: Install Software Stack

Read and follow `../install-stack-flagos/SKILL.md`. Pass container, vendor and target
vLLM line. Run its `validate_packages.py` with matching `--expected-vllm` and
`--expected-plugin` (and `--require-flagcx` only if FlagCX is required).

**Gate check:** if `gate_passed` is false (`overall.gate_passed` or top-level
`gate_passed`), **STOP** with `status: FAIL`. Do not run model/perf tests on an
unvalidated stack. Record `flagcx_path` only if FlagCX is intended to be enabled.

### Step 2: Optional Environment Smoke Check

Purpose: quick early warning with a small model before loading a large target model.

- Ask user for a small model path already available (or confirm download of a small
  model such as `Qwen/Qwen3-0.6B` — do **not** download weights without user consent).
- If no smoke model is provided or user skips, set `env_verify.status = "SKIPPED"` and
  continue to Step 3 (target model Run A still verifies native baseline).
- If provided, copy `../model-verify-flagos/scripts/run_offline_inference.py` and
  `test_serve_mode.py` into the container and run once with native baseline flags
  (`VLLM_PLUGINS=""`, `USE_FLAGGEMS=0`, unset `FLAGCX_PATH`). Classify fatal vs non-fatal
  per `../model-verify-flagos/references/error-classification.md`.

**Decision:** fatal device/driver failure → STOP. Non-fatal failure or skip → record
and continue to Step 3 for the target model A/B test.

### Step 3: Model Verification

Read and follow `../model-verify-flagos/SKILL.md` with the target model, TP and
FlagCX preference. The skill already contains `run_offline_inference.py`,
`test_serve_mode.py` and `diff_analysis.py` — do not reference `env-verify` paths.

**Decision:**
- `recommended_stack == "none"` (native Run A failed) → **STOP** with FAIL.
- `recommended_stack` of `"full"` or `"base"` → continue to Step 4.

### Step 4: Performance Test

Read and follow `../perf-test-flagos/SKILL.md` using `recommended_stack` flags
(`full` → `VLLM_PLUGINS=fl`, `USE_FLAGGEMS=1`; `base` → `VLLM_PLUGINS=""`, `USE_FLAGGEMS=0`).
Pass model path, served model name and TP. Record profiles passed and summary table.

### Step 5: Final Report

Produce structured JSON (schema in `references/pipeline-state.md`) and present a concise summary:

1. Package versions and `gate_passed` (and which components were reused vs installed)
2. Smoke result (`PASS` / `SKIPPED` / `FAIL`)
3. Native baseline Run A result vs FL stack Run B result (`recommended_stack`)
4. Performance summary table (with exact concurrency and input/output lengths)
5. All errors with layer/component classification and result directory path

**Overall status:**
- `PASS` — install gate passed, model verification Run A and Run B both pass, and perf profiles pass
- `PARTIAL` — model serves on `base` or `full` stack but some FL/perf profiles failed
- `FAIL` — install gate failed or native baseline cannot serve the target model

## Design Rules

- **Sibling paths include `-flagos`** — never invent legacy short directory names.
- **Native baseline always sets `VLLM_PLUGINS=""`** — unset `VLLM_PLUGINS` loads all installed plugins on vLLM 0.32.
- **Never kill unrelated processes** — stop servers only by tracked PID / process group.
- **Every operation has a timeout** and produces structured JSON.
- **Gate failure stops the pipeline**; non-gate profile failures do not skip remaining profiles.
