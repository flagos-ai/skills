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


# Operational Rules (FlagOS 2.3 Model Enablement)

## Communication and Progress

1. Present a concise numbered plan before modifying code and report at each step boundary.
2. Ask the user (`AskUserQuestion`) before ambiguous choices: target vLLM line (`0.32.0` vs `0.24.0`),
   choosing Track B model override over Track A, downloading large weights, or stopping existing processes.
3. Report failures with exact command, exit code, relevant log lines and next hypothesis — never silently skip a failed verification step and claim success.

## Environment Isolation and Package Safety

1. **Protect vendor torch and vLLM builds:** install `vllm-plugin-FL` editable with `--no-deps`:
   `VLLM_VENDOR= python3 -m pip install --no-build-isolation --no-deps -e .` (use `VLLM_VENDOR=cuda` only when the platform guide requires `vllm_fl._C`).
2. Never `pip install` unpinned `vllm` into a container with an already validated target vLLM `{{vllm_version}}` build.
3. Do not modify `/usr/local/lib` or `/models/` contents directly; keep source work in `{{plugin_folder}}` and `{{upstream_folder}}`.
4. Use `--no-deps` on FlagGems / FlagTree installs unless vendor guide explicitly specifies otherwise.

## Debugging Priority: Target-Tag First

When runtime or precision errors occur:
1. Inspect the **installed target vLLM** (`python3 -c "import vllm; print(vllm.__version__, vllm.__file__)"`) and the exact tag `v{{vllm_version}}` source in `{{upstream_folder}}` — not master, not memory, not 0.13 notes.
2. Compare native (`VLLM_PLUGINS=""`, `USE_FLAGGEMS=0`) vs FL (`VLLM_PLUGINS=fl`, `USE_FLAGGEMS=1`) under identical arguments, model revision and hardware topology.
3. Isolate the subsystem using plugin controls before rewriting code:
   - `VLLM_FL_PREFER=vendor` or `reference` to compare backend choices
   - `VLLM_FL_FLAGOS_BLACKLIST` (additive env `VLLM_FL_FLAGOS_BLACKLIST_APPEND` exists) to bisect operators
   - `USE_FLAGGEMS=0` to isolate ATen operator replacement vs FL fused/dispatch logic
   - `tools/operator_profile` to capture operators and shapes exercised during model execution
4. Do not duplicate models that vLLM 0.32 + Transformers 5 already implement natively — check v0.5.0 `register_model()` and `vllm_fl/models/` first.

## GPU and Process Resource Management (Hard Safety Rules)

**NEVER run automatic kill commands on unknown or shared GPU processes** (no `nvidia-smi ... | xargs -r kill -9`, no broad `pkill -f vllm`).

Protocol:
1. Inspect device occupancy using the vendor tool:
   - NVIDIA: `nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv` and `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`
   - Other vendors: `npu-smi info`, `mthreads-gmi`, `ixsmi`, `hy-smi`, etc.
2. If free memory is insufficient:
   - Choose unoccupied devices via `CUDA_VISIBLE_DEVICES` (or vendor equivalent) and a free port, **or**
   - Ask the user explicitly which processes may be stopped, listing PID, command and memory. Only stop what the user confirms.
3. For servers started by this skill:
   - Record PID in a file (e.g. `echo $! > /tmp/migrate_server.pid`) or use the tracked PID in `benchmark.sh` / `e2e_remote_serve.sh`.
   - Stop only that PID (and its child process group after confirming it is ours); never `pkill -f python` or `pkill -f vllm` broadly.
4. Respect timeouts — kill hung *owned* server processes via their tracked PID group after timeout and preserve logs for diagnosis.

## Code Quality and PR Hygiene

- Keep changes minimal and scoped to the model/feature; no unrelated reformatting.
- Follow plugin `pyproject.toml` Python requirement (`>=3.10,<3.14`) and repo ruff/pre-commit config.
- Follow vllm-plugin-FL `CONTRIBUTING.md` for commit messages and CLA rules (no `Co-Authored-By` trailers where prohibited).
- Keep unit tests deterministic; skip explicitly with reason when weights or GPU topology are unavailable.

## Filesystem Access Scope

- Full read: plugin checkout `{{plugin_folder}}`, upstream checkout `{{upstream_folder}}`, model weights dir (read-only).
- Write: `{{plugin_folder}}` source files and `results/` / temp log files under `/tmp` or user-specified output directory.
- Never write into system site-packages or overwrite model checkpoints.
