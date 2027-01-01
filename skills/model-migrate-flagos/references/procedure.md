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


# Migration / Model Enablement Procedure (FlagOS 2.3)

## Goal and Constraints

Enable **{{MODEL_DISPLAY_NAME}}** (`model_type = {{model_type}}`, arch `{{ModelClassName}}`)
on **vllm-plugin-FL** (`{{plugin_tag}}`) with vLLM **{{vllm_version}}**, and verify token-level
correctness against native vLLM.

Hard constraints:
- Target vLLM version is **`{{vllm_version}}`** (`0.32.0` main line with plugin `v0.5.0`, or `0.24.0` secondary with `v0.3.1`).
- Modify only `vllm-plugin-FL` checkout (`{{plugin_folder}}`, installed editable with `--no-deps`) and relevant
  FlagOS configs; do not edit installed site-packages vLLM directly.
- Pin upstream reference checkout to tag `v{{vllm_version}}` — never `git pull` floating master (future unreleased APIs).
- Idempotent: re-running updates/verifies changes without leaving duplicate registrations.
- Never kill other users' processes automatically (see `operational-rules.md`).

## Track Decision (Do This Before Writing Any Code)

1. Check whether `{{ModelClassName}}` or `{{model_type}}` already exists in target upstream vLLM
   `{{upstream_folder}}/vllm/model_executor/models/` (or `ModelRegistry`).
2. Check `{{plugin_folder}}/vllm_fl/models/` and `register_model()` — is there already an FL override?
3. Choose:
   - **Track A (native model in vLLM):** upstream-first — adapt dispatch / ops / vendor hooks. Do not copy model file.
   - **Track B (needs FL model override):** minimal subclass in `vllm_fl/models/`, narrow registration.

---

## Step 1: Baseline Environment and Unit Tests

Verify installed versions and entry points in target environment:

```bash
python3 -c "import vllm, importlib.metadata as m; print('vllm:', m.version('vllm')); print('plugin:', m.version('vllm-plugin-fl'))"
python3 -c "from importlib.metadata import entry_points; print(list(entry_points(group='vllm.platform_plugins', name='fl')))"
```

Run baseline unit tests before editing and record pass/fail/skip counts:

```bash
pytest {{plugin_folder}}/tests/unit_tests/ -q --tb=short
```

Record pre-existing failures to distinguish them from regressions later.

## Step 2: Prepare Exact-Tag Upstream Reference

If `{{upstream_folder}}` does not exist, clone the **exact tag**:

```bash
git clone --depth 1 --branch v{{vllm_version}} https://github.com/vllm-project/vllm.git {{upstream_folder}}
```

If it already exists, verify it is at tag `v{{vllm_version}}` (`git -C {{upstream_folder}} describe --tags`); do not `git pull` master.

Locate:
- `vllm/model_executor/models/` implementation for `{{model_name_lower}}`
- config class (`transformers` or `vllm/transformers_utils/configs/`)
- HF `config.json` `model_type` and `architectures`

## Step 3: Native Smoke Run (Establish Where It Breaks)

Run with the FL plugin first to see current behavior:

```bash
export VLLM_PLUGINS=fl
# Start on a free port (e.g. 8122) via serve.sh, then smoke-test:
bash {{skill_root}}/scripts/serve.sh {{MODEL_DISPLAY_NAME}} 8122 1 &
# Or run serve.sh with nohup and a tracked PID so you can stop only this server later.
```

Use a small controlled smoke run (`--max-model-len` or `--enforce-eager` on port 8122 as appropriate
for platform guide). If it already serves and answers correctly:
- Record what works; proceed to adaptation-gate tests (Step 8) and operator coverage profiling — do not add unnecessary code.

If it fails, classify the failure layer:
- Platform/attention backend unsupported for model arch → Track A attention/platform config or Track B subclass.
- Missing or crashing custom/fused op → `vllm_fl/ops/` or FlagGems/FlagGems-vllm integration, or dispatch blacklist as diagnostic.
- Quantization / MoE / FLA / GDN path → existing `vllm_fl/quantization/`, `vllm_fl/ops/fused_moe/` or vendor patches.
- Weight loading mismatch on `empty` build → plugin `register_model` weight-loader adapter or vendor-specific subclass.

## Step 4: Implement Minimal Adaptation

### Track A — Native Model (Default on vLLM 0.32)

Prefer changes at the layer that actually owns the failure:
- **Operator dispatch policy:** use `vllm_fl/dispatch/config/<platform>.yaml` or dispatch config
  (`VLLM_FL_FLAGOS_BLACKLIST` to isolate first, then proper config/policy fix). Never ship a broad
  whitelist that silently disables all FlagGems ops.
- **Explicit vLLM fused ops:** integrate with FlagGems-vllm `v0.3.0` where applicable (see `docs/flaggems-vllm.md`).
- **Operator / backend implementation:** add or fix in `vllm_fl/dispatch/backends/...` following existing `Backend` + `register_ops.py` conventions.
- **Compatibility hooks:** add narrow capability-checked patches under `vllm_fl/patches/` or vendor
  patch modules (reference pattern: `_patch_custom_ops`, `_patch_flash_attn_import`, `patches/flagtree_target_info.py` in v0.5.0 `__init__.py`).

### Track B — FL Model Override (Only When Justified)

1. Prefer **subclassing the upstream vLLM class** over copying the whole file:

```python
from vllm.model_executor.models.<upstream_mod> import <BaseClass>

class {{ModelClassName}}({{BaseClass}}):
    # Override only the specific methods that need FL adaptation.
    ...
```

2. Save as `{{plugin_folder}}/vllm_fl/models/{{model_name_lower}}.py`.
3. If config is unknown to target vLLM/Transformers (rare on 0.32 + Transformers 5), create a config bridge in
   `vllm_fl/configs/` subclassing `PretrainedConfig` with correct `model_type`.
4. Convert upstream-model-specific relative imports only if you copied code; never leave broken relative imports.

## Step 5: Narrow Registration

Only needed for Track B (or missing config bridge):

In `{{plugin_folder}}/vllm_fl/__init__.py`, inside `register_model()` (matching existing structure):

```python
ModelRegistry.register_model(
    "{{ModelClassName}}",
    "vllm_fl.models.{{model_name_lower}}:{{ModelClassName}}",
)
```

- If the override is **vendor-specific**, register it inside the matching `vendor_name == ...` branch
  (real v0.5.0 pattern: Ascend-only registration of `DeepseekV4ForCausalLM` and `GlmMoeDsaForCausalLM`).
- If overriding a native upstream architecture intentionally on all vendors, explain and justify it in PR description.
- Do **not** wrap `register_model` in blanket `try/except: pass` — invalid registration must fail visibly during tests.
- Config bridges (only when used) register via the target vLLM version's config registry mechanism — verify
  symbol exists in `{{vllm_version}}` before using (`_CONFIG_REGISTRY` or newer `register_config` API).

## Step 6: Automated Static Review

```bash
python3 {{skill_root}}/scripts/validate_migration.py \
  {{plugin_folder}} \
  {{plugin_folder}}/vllm_fl/models/{{model_name_lower}}.py \
  --expected-vllm {{vllm_version}}
```

For Track A without a model file, run syntax check on modified `.py` files and unit tests; pass a changed
`vllm_fl/models/` file when present. Fix all `ISSUES` (exit code 1); review every `WARNINGS` item.
`--legacy-013` exists only for maintaining legacy 0.13 branches — never pass it for 2.3.

Manual review checklist:
- Inherited method signatures match installed vLLM `{{vllm_version}}` (compare with `inspect.signature` on installed vllm class).
- Merged projection sharding (`MergedColumnParallelLinear` vs `ColumnParallelLinear`) verified when overriding `__init__`.
- All parent attributes used by inherited `forward` / `_forward_core` initialized if overriding `__init__`.
- No commented-out dead blocks or hardcoded personal paths.

## Step 7: Unit Regression Tests

Re-run unit tests and compare with Step 1 baseline:

```bash
pytest {{plugin_folder}}/tests/unit_tests/ -q --tb=short
```

New failures must be fixed before proceeding. Also run `ruff` / pre-commit on changed files if repo hooks require it
(note: vllm-plugin-FL CLA rejects `Co-Authored-By` in commits — follow plugin `CONTRIBUTING.md`).

## Step 8: Functional / Adaptation-Gate Tests

Use the plugin's official adaptation gate (`tools/adaptation-gate-cases` — shipped in source checkout):

```bash
cd {{plugin_folder}}/tools/adaptation-gate-cases
MODEL_PATH=<MODEL_PATH> PORT=8000 TENSOR_PARALLEL_SIZE=<TP> ./run_serve_eager.sh
```

From a second terminal (with same environment):

```bash
cd {{plugin_folder}}/tools/adaptation-gate-cases
MODEL_PATH=<MODEL_PATH> PORT=8000 ./run_test.sh
```

- Also run graph-mode gate (`run_serve_graph.sh` on port 8001 + `run_test.sh`) **where the platform supports graph mode**.
- Tsingmicro on 0.32 is eager-only; document scope. Never substitute an eager pass for a required graph-mode gate.
- Confirm text, multimodal (for VL models), concurrent and mixed requests behave without garbled/empty/repetitive output.

## Step 9: Serving Benchmark (Resource-Safe)

Check accelerator memory usage first (`nvidia-smi` or vendor tool). If free memory is insufficient,
ask the user or pick free devices via `CUDA_VISIBLE_DEVICES` — never auto-`kill -9`.

Run benchmark script (starts and cleans up its own temporary server on `BENCH_PORT`, default 8123):

```bash
TP_SIZE=<TP> NUM_PROMPTS=64 MAX_CONCURRENCY=64 bash {{skill_root}}/scripts/benchmark.sh <MODEL_PATH> <TP>
```

It runs `vllm bench serve` against random inputs (`INPUT_LEN` default 4096, `OUTPUT_LEN` default 1024) with warmup
and real weights. Record throughput, TTFT and TPOT, and compare like-for-like with native baseline.

## Step 10: Local FL Serve and Smoke Request

Start local FL server with plugin enabled (`serve.sh` sets `VLLM_PLUGINS=fl` by default):

```bash
nohup bash {{skill_root}}/scripts/serve.sh <MODEL_PATH> 8122 <TP> > /tmp/migrate_local_serve.log 2>&1 &
echo $! > /tmp/migrate_local_serve.pid
```

Wait for `/health` HTTP 200, then:

```bash
bash {{skill_root}}/scripts/request.sh <MODEL_PATH> 8122
```

Stop the local server when done (kill only the tracked PID and its process group; ensure no port 8122 process is left).

## Step 11: Native-vs-FL E2E Token Comparison

GT (native baseline) and Local (FL plugin) must use **identical** model weights, TP, max model len and greedy decoding:

- **Native GT:** `VLLM_PLUGINS=""` (`e2e_config.template.json` sets `VLLM_PLUGINS: ""` and `USE_FLAGGEMS: "0"` for GT).
- **Local FL:** `VLLM_PLUGINS=fl`, `USE_FLAGGEMS=1` (via `serve.sh`).

If GT runs on a separate machine, copy `e2e_config.template.json` to `e2e_config.json`, fill `gt_machine` fields,
preview with `DRY_RUN=1 bash {{skill_root}}/scripts/e2e_remote_serve.sh start e2e_config.json <MODEL>`, then run start
without `DRY_RUN`. If GT runs locally, start native vLLM with `VLLM_PLUGINS=""` on a separate free port (when memory allows).

Run comparison:

```bash
python3 {{skill_root}}/scripts/e2e_eval.py --config e2e_config.json --model <MODEL_DISPLAY_NAME> --mode text
# For multimodal models add: --mode all (requires valid image prompts in e2e_test_prompts.json)
```

Interpretation (record evidence, do not hand-wave):
- Early token divergence (within first 5 tokens) or large systematic divergence → **FAIL**; investigate weights, TP sharding or operator bug.
- Late small divergence under greedy decoding → investigate and document which operator differs (use `VLLM_FL_FLAGOS_BLACKLIST`
  bisection); report match rate and first-divergence position explicitly — accept only with reviewer confirmation.
- Multimodal E2E is required for VL models and is not covered by text-only runs.

## Final Report

Present:
- Target line (`vLLM {{vllm_version}}` + plugin `{{plugin_tag}}`), track chosen (A or B) and why
- Files created/modified with concise rationale
- Static validation and unit baseline vs post-change counts
- Adaptation-gate results (eager and graph scope clearly separated)
- Benchmark numbers (input/output lengths, concurrency, prompt count) native vs FL
- E2E token match stats and first-divergence details, plus remaining known gaps
