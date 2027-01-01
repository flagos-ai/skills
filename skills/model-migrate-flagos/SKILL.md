---
name: model-migrate-flagos
description: >
  Multi-chip model adaptation and migration for FlagOS 2.3 on vllm-plugin-FL (main line
  vLLM 0.32.0 + plugin v0.5.0; secondary vLLM 0.24.0 + v0.3.1). Port, adapt or enable
  models on Ascend, Hygon, MetaX, Iluvatar, T-Head, MUSA and NVIDIA accelerators via
  upstream-native-first enablement and native vs FL token-level E2E checks. Use for
  multi-chip adaptation or domestic chip deployment. Trigger phrases: 多芯适配, 国产芯片迁移, 跨芯片部署,
  多芯片适配, multi-chip model, adapt model to Ascend/Hygon/MetaX, migrate X model, Day0 model
  adaptation, /model-migrate-flagos model_name.
argument-hint: model_name [upstream_folder] [plugin_folder]
user-invokable: true
compatibility: "Linux, Python 3.10–3.13 (<3.14 per plugin pyproject), vLLM 0.32.0 + vllm-plugin-FL v0.5.0 (or vLLM 0.24.0 + v0.3.1), accelerator runtime"
metadata:
  version: "2.3.0"
  author: flagos-ai
  category: "Deployment & Release"
  sub_category: "Model Migration"
  tags: [model-migration, vllm, flagos-2.3, day0, e2e-verification]
allowed-tools: "Bash(pytest:*) Bash(python3:*) Bash(git:*) Bash(vllm:*) Bash(cp:*) Bash(curl:*) Bash(bash:*) Bash(test:*) Bash(ls:*) Bash(pip:*) Bash(cd:*) Read Edit Write Glob Grep AskUserQuestion TaskCreate TaskUpdate TaskList TaskGet"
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


# FL Plugin — Model Migration / Enablement Skill (FlagOS 2.3)

Enable a target model on **vllm-plugin-FL** aligned with **FlagOS 2.3 GA** and prove it
against a **native vLLM** baseline.

## Critical Mindset Shift for FlagOS 2.3 (vLLM 0.32)

The old version of this skill targeted vLLM `0.13.0` and copied upstream model files
into `vllm_fl/models/`. In FlagOS 2.3, `vllm-plugin-FL@v0.5.0` explicitly states:

> Model configs and classes that are native in vLLM 0.32.0 and Transformers 5 are not
> duplicated here.

At tag `v0.5.0`, `vllm_fl/models/` contains only a handful of vendor-specific overrides
(e.g. `deepseek_v4.py`, `glm_moe_dsa.py` registered for Ascend in `register_model()`),
while other models run via upstream vLLM classes plus FL platform, dispatch, operator
and patch integration.

Therefore follow **upstream-native-first**:

| Track | When | What to modify |
|---|---|---|
| **Track A (default)** — Upstream-native enablement | Model/arch class already exists in target vLLM (`0.32.0` main or `0.24.0` secondary) | Do **not** duplicate model class. Adapt operator dispatch (`VLLM_FL_*` policies), FlagGems / FlagGems-vllm coverage or fallbacks, quantization/OOT hooks, attention/runner config or vendor patch modules. |
| **Track B (conditional)** — FL model override/subclass | Upstream model class needs FL-specific behavior for a model arch or vendor (like Ascend `DeepseekV4ForCausalLM` in v0.5.0) | Minimal subclass in `vllm_fl/models/<model>.py` importing base class from `vllm.*` where possible, registered narrowly in `register_model()` (scoped by `vendor_name` when vendor-specific). |
| **Legacy backport (explicit request only)** — vLLM 0.24 line | User explicitly targets `vLLM 0.24.0` + `vllm-plugin-FL v0.3.1` | Re-derive compatibility diffs against tag `v0.24.0` source. **Never** apply the 0.13.0 patch catalog blindly. |

> **GA tag vs development branch:** For FlagOS 2.3 GA reproducibility, pin release tags `v0.5.0` (vLLM `0.32.0`) or `v0.3.1` (vLLM `0.24.0`) and plugin dist `0.5.0`/`0.3.1`. Development branches such as `0.5.0-dev` (referenced in plugin README examples) or `main` are moving pre-release targets — use them only when the user explicitly tests unreleased features, record the exact commit SHA (`git rev-parse HEAD`) and re-run `validate_migration.py` and E2E A/B checks against that pinned commit.

## Usage

```
/model-migrate-flagos <model_name> [upstream_folder] [plugin_folder] [--vllm-version 0.32.0|0.24.0]
```

| Parameter | Default | Meaning |
|---|---|---|
| `model_name` | required | Model name / file stem in snake_case (e.g. `qwen3_6`, `glm5`) |
| `upstream_folder` | `/tmp/vllm-upstream-ref` | Local upstream vLLM checkout at tag `v{{vllm_version}}` |
| `plugin_folder` | current working directory | Local `vllm-plugin-FL` checkout (tag `v0.5.0` or `v0.3.1`) |
| `--vllm-version` | `0.32.0` (main) | Target vLLM base version: `0.32.0` → plugin `v0.5.0`; `0.24.0` → plugin `v0.3.1` |

## Authoritative Sources

- FlagOS 2.3 GA manifest: `https://github.com/flagos-ai/community/blob/main/release/2.3/release-2.3.yaml`
  (plugin `v0.3.1` for vLLM 0.24.0; plugin `v0.5.0` for vLLM 0.32.0; FlagGems-vllm `v0.3.0`).
- Plugin tag `v0.5.0` source: `vllm_fl/__init__.py` (`register()` and `register_model()`),
  `vllm_fl/dispatch/README.md` (env vars and per-op policy), `tools/adaptation-gate-cases/README.md`
  (gate matrix), `tools/operator_profile/README.md` (operator/shape profiling — shipped in source checkout, not wheel).
- FEP-0140: `https://github.com/flagos-ai/community/blob/main/fep/sig-framework/0140-vllm-multi-version-platform-compatibility.md`.

## Execution

### Step 1: Parse Arguments and Confirm Target Line

- `{{model_name}}` = first argument (required).
- `{{upstream_folder}}` = second positional arg or `/tmp/vllm-upstream-ref`.
- `{{plugin_folder}}` = third positional arg or current working directory (must exist).
- `{{vllm_version}}` = `0.32.0` unless user asks for `0.24.0`; `{{plugin_tag}}` = `v0.5.0` (`v0.3.1` for 0.24.0).

Confirm with user the target line, `plugin_folder` and model weights path before changing code.

### Step 2: Load References and Resolve Placeholders

Read:
- `references/procedure.md` — 11-step procedure for Track A / Track B
- `references/operational-rules.md` — GPU resource safety, communication and debugging rules
- `references/compatibility-patches.md` — **legacy 0.13 archive + 2.3 notes** (do not apply 0.13 patches to 2.3)

Scripts used by the procedure (in `scripts/`):
- `validate_migration.py` — AST/registration checks against target vLLM (`--expected-vllm {{vllm_version}}`)
- `benchmark.sh` — temporary server + FEP-0140-style `vllm bench serve` random benchmark
- `serve.sh` — local FL server (`VLLM_PLUGINS=fl` by default; optional TP/port/extra args)
- `request.sh` — chat smoke request (queries `/v1/models` for actual served model ID)
- `e2e_eval.py` — token-level E2E comparison (queries `/v1/models` on GT and local)
- `e2e_config.template.json` — E2E template (GT uses `VLLM_PLUGINS: ""`, local uses FL)
- `e2e_remote_serve.sh` — remote GT lifecycle with PID file (`DRY_RUN=1` preview supported)

Resolve placeholders: `{{model_name}}`, `{{model_name_lower}}`, `{{MODEL_DISPLAY_NAME}}`,
`{{ModelClassName}}` (from actual upstream class), `{{model_type}}` (from HF `config.json`),
`{{ConfigClassName}}` (only if a config bridge is genuinely needed), `{{skill_root}}`
(absolute path of this skill directory), `{{vllm_version}}`, `{{plugin_tag}}`.

### Step 3: Execute Procedure

Run `procedure.md` steps sequentially following `operational-rules.md`. Before starting,
output a numbered plan and report progress at step boundaries.

## Examples

**Example 1 — Model already in vLLM 0.32.0 (typical Day0/2.3 case):**
```
User: /model-migrate-flagos qwen3_6
Actions:
  1. Target vLLM 0.32.0 + plugin v0.5.0; inspect installed vLLM model registry.
  2. Model exists upstream → Track A (no copy into vllm_fl/models/).
  3. Run with VLLM_PLUGINS=fl on platform; profile operators with tools/operator_profile.
  4. Fix specific dispatch/FlagGems gaps (or verify platform policy); run unit + adaptation-gate tests.
  5. Compare VLLM_PLUGINS="" native GT vs VLLM_PLUGINS=fl local via serve.sh + e2e_eval.py.
```

**Example 2 — Vendor-specific model adapter needed (Track B):**
```
User: Add FL override for deepseek_v4 on Ascend
Actions:
  1. Subclass upstream vLLM model in vllm_fl/models/deepseek_v4.py, override only adapter methods.
  2. Register ModelRegistry.register_model("DeepseekV4ForCausalLM", "vllm_fl.models.deepseek_v4:DeepseekV4ForCausalLM")
     inside register_model() under vendor_name == "ascend" (matching v0.5.0 pattern).
  3. Run validate_migration.py --expected-vllm 0.32.0, unit tests and E2E against native baseline.
```

## Troubleshooting

| Problem | Typical Cause | Fix |
|---|---|---|
| Model runs identically with or without plugin | `VLLM_PLUGINS` unset or `VLLM_FL_PREFER_ENABLED=false` on local side | Explicitly use `VLLM_PLUGINS=fl` and default `VLLM_FL_PREFER_ENABLED=true` on local FL server; `VLLM_PLUGINS=""` on native GT |
| `ImportError` in copied/custom model | Missing symbol in target vLLM tag or relative import escaping `vllm_fl` | Check against installed target vLLM (`{{vllm_version}}`) source — never assume 0.13 APIs |
| E2E `model not found` error | Served model id differs from `/models/<name>` | `e2e_eval.py` and `request.sh` now query `/v1/models` automatically; verify server started |
| Registration has no effect | Wrong arch string or class path, or silently swallowed exception | Compare `ModelRegistry.register_model` arch string with HF `architectures`; do not wrap registration in bare `except: pass` |
| GPUs already occupied before benchmark | Other jobs/users running | **Never `kill -9` unknown processes.** Check occupancy with vendor SMI tool and ask user, or set `CUDA_VISIBLE_DEVICES` / `BENCH_PORT` to free resources |
| E2E diverges after first few tokens | Weight mapping, TP sharding or FlagGems op precision | Narrow with `VLLM_FL_FLAGOS_BLACKLIST` per-op exclusion and `tools/operator_profile`; early divergence (<5 tokens) is a blocker |
