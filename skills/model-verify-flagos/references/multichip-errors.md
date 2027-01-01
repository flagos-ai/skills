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


# Multi-Chip Error Classification

When Run A (native baseline) passes but Run B (FL stack) fails, isolate by component
using the error patterns below and by per-op dispatch controls.

## Component Identification

| Error Pattern | Component | Meaning |
|--------------|-----------|---------|
| `flag_gems` / `FlagGems` / missing ATen op | FlagGems | Operator missing or failed under FlagGems |
| `Triton` / `triton` / compiler lowering error | FlagTree | Backend compiler / codegen failure |
| `flagcx` / `all_reduce` / `all_gather` hang | FlagCX | Collective communication failure (only when FLAGCX_PATH set) |
| `vllm_fl` / `platform_plugins` / OOT dispatch error | vllm-plugin-FL | Platform or operator routing integration |
| `NaN` / `inf` / garbled or repetitive text | Operator precision | Suspect specific op — narrow via `VLLM_FL_FLAGOS_BLACKLIST` |

## Diff Truth Table

| Run A (native, VLLM_PLUGINS="") | Run B (FL, VLLM_PLUGINS=fl) | Conclusion | `recommended_stack` |
|---|---|---|---|
| PASS | PASS | Full stack works on tested scope | `full` |
| PASS | FAIL | Multi-chip stack issue — inspect component | `base` |
| FAIL | FAIL (same root error) | Base vLLM/runtime/model issue, not multi-chip | `none` |
| FAIL | FAIL (different error) | Both baseline and stack have issues | `none` |
| FAIL | PASS | Unusual — check Run A env (e.g. vendor plugins disabled) | investigate |

## Environment Variables for Stack Control

| Config | Run A: Native baseline | Run B: FL stack |
|---|---|---|
| `VLLM_PLUGINS` | `""` (empty string; **unset would load all plugins**) | `fl` |
| `USE_FLAGGEMS` | `0` | `1` |
| `FLAGCX_PATH` | unset | only when intentionally using FlagCX (otherwise unset) |
| `VLLM_FL_PREFER_ENABLED` | irrelevant (plugin not loaded) | `true` (default; `false` disables FL dispatch) |

## Per-Operator Isolation on vLLM 0.32

When Run B crashes or miscalculates on specific kernels, narrow down without disabling
the whole plugin:

- `VLLM_FL_FLAGOS_BLACKLIST="op1,op2"` — exclude specific FlagGems ops from FL dispatch.
- `VLLM_FL_PREFER=vendor` or `reference` — prefer vendor or PyTorch reference backend
  for A/B precision comparison (`VLLM_FL_PREFER=flagos` is default).
- Use `vllm-plugin-FL/tools/operator_profile` (FEP-0140 G3) to record operators and
  shapes exercised during model execution.
