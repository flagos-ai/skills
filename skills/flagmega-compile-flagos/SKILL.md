---
name: flagmega-compile-flagos
description: >
  Compile, verify and run models with FlagMega v0.1.0 on FlagOS 2.3 (FlagTree 0.8.0 TLE
  stack). Covers FlagTree-first TLE install, 6 GA targets and supported model importers,
  GA CLI subcommands with flagmega.cli/v1 JSON envelopes and typed exit codes, artifact
  verify/run, and handoff to upstream flagmega-developer optimization skill. Trigger
  phrases: FlagMega 整图编译, MegaKernel 编译, FlagMega 模型编译, multi-chip model compilation,
  megakernel compiler.
user-invokable: true
metadata:
  version: "2.3.0"
  category: "Deployment & Release"
  sub_category: "Model Compilation"
allowed-tools: "Bash(*) Read Edit Write Glob Grep WebFetch AskUserQuestion"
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

# FlagMega Model Compilation (FlagOS 2.3)

FlagMega is a staged model compiler and runtime for FlagTree: checkpoint → typed
Python IR → rewrite → distribution/kernel selection → TIR lowering and buffer plan →
executable artifact (generated kernels, `artifact.json` manifest, packed read-only
weights). Every stage boundary is an editable Python file.

## GA Version Baseline and Scope Honesty

From the FlagOS 2.3 GA manifest `release/2.3/release-2.3.yaml` and FEP-0163 (tracking
issue #173, owner `@sunnycase`):

| Item | GA 2.3 pin / scope |
|---|---|
| FlagMega | tag `v0.1.0` (manifest target commit `d6ebd46796d876379bfbd23bdfec5aca8c297ea5`), pip dist `flagmega` (`0.1.0`) |
| FlagTree (GA manifest) | `0.8.0+triton3.6` (also `+triton3.5`, `+triton3.7` lines); PyPI wheel versions are `0.8.0` / `0.8.0+<vendor><triton>` |
| FlagTree (FlagMega `v0.1.0` CI ref) | commit `ab48b423cc60668e0e8559645947f22a3781be43` (`ci/flagtree-ref.txt`) |
| Python | `>=3.10,<3.13` (3.10, 3.11, 3.12 only — Python 3.13 is rejected by `pyproject.toml`) |
| Validated GA example backends | NVIDIA and AMD examples ship in the GA tag; Iluvatar target `iluvatar-bi-v150` exists, but CoreX 5.0 full-model validation is an open acceptance item |

**Do not assume post-GA docs commands exist at `v0.1.0`.** Blog posts and floating
`main` docs show `flagmega serve`, `flagmega opt` or `flagmega query`. At tag `v0.1.0`,
the documented commands are only: `verify`, `inspect`, `schedule`, `diff`, `candidates`,
`select`, `import`, `stage`, `compile`, `resume` (`replay`), `artifact verify`, and
`artifact run`. Always check `flagmega --help` before using anything else.

## Hard Guardrails (from `AGENTS.md` at `v0.1.0`)

1. Use the `flagmega` CLI (`python -m flagmega` is equivalent) for compiler actions;
   pass `--json` when parsing output. Envelope schema is `flagmega.cli/v1` with `"ok": true/false`.
2. Only load trusted checkpoints — loading executes Python builders.
3. Edit the Python IR only, never `generated_kernels.py`, `artifact.json`, the `.script`
   companion, or packed weight images. Regenerate artifacts after IR edits.
4. Verify every boundary (`flagmega verify --expect-stage ... --expect-dialect ...`) and
   always run `flagmega artifact verify` before `artifact run` or claiming success.
5. Report measured numbers only: no estimates, no copied figures, never round a tie
   into a win. Report ties and regressions too (upstream Qwen3.8 27B raw-prompt MTP on
   RTX 5060 Ti is a tie with llama.cpp, not a win).
6. Respect typed exit codes — branch on code, not error text:
   `10` invalid IR/checkpoint, `20` unsupported selection, `30` `ReviewRequired`
   (stop and hand off, do not retry-loop past it), `40` codegen, `50` artifact,
   `60` runtime contract, `1` other `FlagMegaError`/internal.
7. Keep `--target` explicit (CLI default `nvidia-sm90` is a convenience, not detection);
   a result on `nvidia-sm90` is not evidence for `nvidia-sm120` or `amd-gfx1201`.

## Supported Models, Modes and Targets at `v0.1.0`

| Model family (`model_type` / `architectures`) | Importer | Modes at `v0.1.0` |
|---|---|---|
| Llama 3.x | `llama3` | `decode-1`, `prefill` |
| Qwen3 | `qwen3` | `decode-1`, `prefill` |
| Qwen3.5 dense | `qwen3.5` | `decode-1` (layer 0 scope per README) |
| Qwen3.5 / Qwen3.8 MoE | `qwen3.5_moe` | `decode-1`, `prefill` |
| GLM5 MoE | `glm5_moe` | `decode-1` |
| DFlash | `dflash` | `decode-1` |

- Checkpoints: `safetensors` directory (`'.[safetensors]'`) or GGUF (`'.[gguf]'`).
- Targets: `nvidia-sm90` (H100/H800), `nvidia-sm89` (L40S/4090), `nvidia-sm120` (RTX 50),
  `amd-gfx1100` (RDNA3 W7900/RX 7900), `amd-gfx1201` (RDNA4), `iluvatar-bi-v150` (BI-V150).
- Codegen backends: `triton` (default) and `cpp` (`--codegen-backend {triton,cpp}`,
  C++20 FTT library). Graph target backends include PyFTT / PyNTT (SM120 default is
  PyNTT; AMD/Iluvatar/SM90 default PyFTT). Keep the recorded target backend on resume.

## Step 1: Environment and Installation (FlagTree FIRST, FlagMega SECOND)

Installing FlagTree after FlagMega can shadow `flagmega` with FlagTree's bundled copy.
Reuse a matching preinstalled FlagTree `0.8.0` TLE stack when available; otherwise
follow FlagMega `v0.1.0` `docs/start/installation.md`:

```bash
# Python must be 3.10-3.12. Install FlagTree with TLE enabled (NVIDIA example):
git clone https://github.com/flagos-ai/FlagTree.git
git -C FlagTree checkout ab48b423cc60668e0e8559645947f22a3781be43
python -m pip install -r FlagTree/python/requirements.txt
env -u FLAGTREE_BACKEND FLAGTREE_TLE=1 python -m pip install --no-deps ./FlagTree
# AMD build: FLAGTREE_BACKEND=amd FLAGTREE_TLE=1 python -m pip install --no-deps ./FlagTree
# (NVIDIA multi-GPU execution also needs FlagTree built with FlagCX + NCCL SDK.)

# Then FlagMega at GA tag v0.1.0 (reinstall after any FlagTree change):
git clone --branch v0.1.0 https://github.com/flagos-ai/FlagMega.git
cd FlagMega
python -m pip install --no-deps -e .
python -m pip install --no-deps safetensors gguf   # or -e '.[safetensors,gguf]' in clean env
flagmega --help && python -m flagmega --help
```

Note on `--no-deps`: FlagMega core deps are `jinja2>=3.1`, `numpy>=1.26`,
`ortools==9.10.4067`; optional extras add `safetensors`, `gguf`, `transformers` (`chat`).
Use unpinned `pip install -e '.[safetensors]'` only in a clean environment where pip
cannot replace vendor torch or FlagTree. If FlagTree's `flagmega` entry point conflicts,
rebuild FlagTree with `FLAGTREE_FLAGMEGA=0`.

Check the environment (and optional no-GPU IR smoke test) with this skill's script:

```bash
python3 scripts/check_flagmega_env.py --cli-smoke
# Dev checkout with non-GA version string: add --skip-version-check
```

## Step 2: Compile → Artifact Verify → Run (Definition of Done for Compile)

```bash
export CUDA_VISIBLE_DEVICES=0
CHECKPOINT=/path/to/Llama-3.2-1B-Instruct   # trusted local checkpoint
WORK_DIR="$(mktemp -d)"
TARGET=nvidia-sm90

flagmega compile --model "$CHECKPOINT" --full-model --mode decode-1 \
  --target "$TARGET" --emit-executable --output "$WORK_DIR/artifact" --json

flagmega artifact verify "$WORK_DIR/artifact" --json

python3 - "$WORK_DIR/input.pt" <<'PY'
import sys, torch
torch.save(torch.tensor([128000], dtype=torch.int32), sys.argv[1])
PY

flagmega artifact run "$WORK_DIR/artifact" --input "$WORK_DIR/input.pt" \
  --device cuda:0 --output "$WORK_DIR/output.pt" --json
```

`artifact verify` checks manifest/schema version and recorded sections — it does not
re-run codegen. A compile is "done" only when `artifact verify` passes, one decode step
runs, and logits are finite. Inspect the saved `output.pt` dictionary (logits, greedy
next token, paged KV state per upstream `examples/01-llama3.2-1b-bf16`). Note `--input`
compile with `--emit-executable` requires `--checkpoint PATH` if the plan has read-only data.
`artifact run` supports `--steps N` with one input tensor (or N inputs for N steps).

Run the CPU compiler test suite before reporting compiler changes:

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -n 32 --dist worksteal -m 'not gpu and not multi_gpu'
```

## Step 3: Stop, Inspect, Edit and Resume (Agent Loop)

Use selection points instead of blind retries:

```bash
# 1. Import and verify boundary
flagmega import --model "$CHECKPOINT" --full-model --mode decode-1 --output "$WORK_DIR/imported.py"
flagmega verify "$WORK_DIR/imported.py" --expect-stage imported --json
flagmega inspect "$WORK_DIR/imported.py" --json

# 2. Stop before distribution selection commits (exit 30 if --require-review is set)
flagmega compile --model "$CHECKPOINT" --full-model --mode decode-1 \
  --target "$TARGET" --stop-after propose-distribution --output "$WORK_DIR/candidates"
flagmega candidates "$WORK_DIR/candidates/ir/final.py" --json

# 3. Record a decision (does NOT mutate IR) and apply at the consuming stage
flagmega select "$WORK_DIR/candidates/ir/final.py" \
  --point "$POINT" --candidate "$CAND" --rationale "<measured reason>" \
  --output "$WORK_DIR/selection.json"
flagmega stage auto-distributed --input "$WORK_DIR/candidates/ir/final.py" \
  --target "$TARGET" --decisions "$WORK_DIR/selection.json" --output "$WORK_DIR/distributed.py"

# 4. Resume remaining stages and verify artifact
flagmega resume --input "$WORK_DIR/distributed.py" --checkpoint "$CHECKPOINT" \
  --target "$TARGET" --emit-executable --output "$WORK_DIR/artifact"
flagmega artifact verify "$WORK_DIR/artifact" --json
```

`resume` runs remaining stages from the checkpoint (it does not replay history).
Use `flagmega diff LEFT RIGHT --json` to prove semantic changes between IR checkpoints.

## Step 4: When to Hand Off to `flagmega-developer` (Upstream Optimization Skill)

For "compile and verify" or "run one decode", this skill plus the CLI is sufficient.
For structured performance optimization ("make it faster and prove it"), use the
**upstream** developer skill at the GA tag — do not copy stale versions from floating `main`:

```bash
git clone --depth 1 --branch v0.1.0 https://github.com/flagos-ai/FlagMega.git
mkdir -p "${CODEX_HOME:-$HOME/.codex}/skills"
cp -R FlagMega/skills/flagmega-developer "${CODEX_HOME:-$HOME/.codex}/skills/"
# Claude Code project scope: cp -R FlagMega/skills/flagmega-developer .claude/skills/
```

It provides 8 roles (orchestrator, graph/kernel expert, optimizer, profiler, independent
reviewer), signed revisions, workspace tools and trace/swimlane figures. Core rules:
never reuse evidence across a changed plan/source/artifact/workload, optimizer and
reviewer signatures must differ, and a plan or theoretical bound is not a milestone.

## 2.3 Acceptance Status (Report Honestly — Do Not Overclaim)

Per FEP-0163 tracking issue #173 and acceptance issue #240, the tag was released as GA,
but several release acceptance items remained open at GA cut (tracking issue closed
`not_planned` at 2026-12-28 cutoff and follow-up items tracked for 2.4 in #241):

- Full-model validation on Iluvatar CoreX 5.0 is missing.
- Four-H800 GLM5.3 Flash BS=1 throughput comparison against vLLM (>5% throughput
  improvement target) is missing; FEP test plan used Qwen3.8 and GLM5.3 Flash while
  some vLLM plans served Qwen3.6 — do not mix model baselines.
- Dedicated FlagMega G1–G5 suites in FlagSVT release plans were pending RC acceptance
  (FEP specifies G1–G5 package, compile models, vLLM decode, devices, performance).
  Prove FlagMega handled decode at BS=1 before reporting matched throughput.

Also note FEP-0163 mentions vLLM integration as a goal: at tag `v0.1.0` the verified
public runtime entry points are `flagmega compile` and `flagmega artifact run` (no
`flagmega serve` command in the v0.1.0 CLI reference). If integrating with vLLM decode,
record the exact integration commit/patch and do not assume `main` integration code is in `v0.1.0`.

## Example

See `references/acceptance-and-guardrails.md` for the full command/exit-code table,
FlagTree pin reconciliation, user-facing environment variables (`FLAGTREE_TLE=1`,
`FLAGTREE_BACKEND`, `CUDA_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES`) and troubleshooting
of `GLIBCXX_3.4.30` and target-backend mismatches.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `GLIBCXX_3.4.30 not found` importing `triton` | libstdc++ older than FlagTree wheel expects; use newer toolchain or Conda `libstdcxx-ng`. |
| `flagmega: command not found` | Run `python -m flagmega` or reinstall `pip install --no-deps -e .` in the active env. |
| Wrong IR boundary / `10` exit | Check `--expect-stage` and `--expect-dialect`; `--input` `mode`/`num-tokens` must match saved IR. |
| `30` exit (`ReviewRequired`) | Stop and hand off to user/reviewer — never auto-retry in a loop. |
| Stale artifact rejected after FlagTree upgrade | Reinstall FlagMega after FlagTree and regenerate artifact from source IR + `--checkpoint`. |
