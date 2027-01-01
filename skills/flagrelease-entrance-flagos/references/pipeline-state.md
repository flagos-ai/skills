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


# Pipeline State Schema

State object that flows between skills during orchestrated execution on FlagOS 2.3.

## Schema

```json
{
  "container": "<CONTAINER_NAME>",
  "vendor": "<GPU_VENDOR>",
  "release": "FlagOS 2.3",

  "install_stack": {
    "status": "PASS | PARTIAL | FAIL",
    "gate_passed": true,
    "packages": {
      "vllm": "PASS | FAIL",
      "flagtree": "PASS | FAIL",
      "flaggems": "PASS | FAIL",
      "flagcx": "PASS | SKIPPED | FAIL",
      "vllm_plugin_fl": "PASS | FAIL"
    },
    "flagcx_path": null,
    "python_version": "3.12",
    "arch": "x86_64",
    "errors": []
  },

  "env_verify": {
    "status": "PASS | FAIL | SKIPPED",
    "note": "Optional smoke check; SKIPPED when no smoke model supplied"
  },

  "model_verify": {
    "status": "PASS | PARTIAL | FAIL",
    "model_path": "<path>",
    "tensor_parallel_size": 8,
    "run_a": "PASS | FAIL",
    "run_b": "PASS | FAIL | SKIPPED",
    "recommended_stack": "full | base | none",
    "diff_conclusion": "BOTH_PASS | MULTICHIP_ERROR | ...",
    "errors": []
  },

  "perf_test": {
    "status": "PASS | PARTIAL | FAIL | SKIPPED",
    "accuracy": "SKIPPED",
    "profiles_passed": "5/5",
    "summary_table": "...",
    "errors": []
  }
}
```

## Gate Logic

- `install_stack.gate_passed == false` → **STOP** (`status: FAIL`).
- `env_verify.status == "SKIPPED"` → continue (optional step).
- `env_verify` fatal device/driver error → STOP; non-fatal error → record and continue.
- `model_verify.recommended_stack == "none"` (Run A native baseline failed) → **STOP** (`status: FAIL`).
- `model_verify.recommended_stack` of `full` or `base` → continue to `perf_test` with matching flags.

## Data Flow Between Skills

- Orchestrator → `install-stack-flagos`: `container`, `vendor`, `vllm_target`
  ← `packages`, `gate_passed`, `flagcx_path`
- Orchestrator → `model-verify-flagos`: `container`, `vendor`, `model_path`, `tp_size`,
  install results (`flagtree`/`flaggems` availability, `flagcx_path`)
  ← `run_a`, `run_b`, `recommended_stack`, `diff_offline`, `diff_serve`
- Orchestrator → `perf-test-flagos`: `container`, `model_path`, `tp_size`,
  `recommended_stack` and its corresponding flags (`VLLM_PLUGINS`, `USE_FLAGGEMS`, `FLAGCX_PATH`)
  ← `status`, `profiles_passed`, `summary_table`
