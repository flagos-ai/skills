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

# FlagMega `v0.1.0` Reference Notes

Sources (all read at tag `v0.1.0`, not floating `main`):

- `FlagMega@v0.1.0` `README.md`, `AGENTS.md`, `pyproject.toml`, `ci/flagtree-ref.txt`
- `docs/start/installation.md`, `docs/reference/cli.md`, `docs/reference/environment.md`
- `docs/agents/README.md`, `docs/agents/skill.md`
- Community GA manifest `release/2.3/release-2.3.yaml`, FEP-0163 issue #173

## GA Commit Pins

| Component | Tag / version | Target commit in manifest |
|---|---|---|
| FlagMega | `v0.1.0` | `d6ebd46796d876379bfbd23bdfec5aca8c297ea5` |
| FlagTree triton3.6 | `0.8.0+triton3.6` | `d88ff461b0a523320bdf961512a42946de676499` |
| FlagTree triton3.5 | `0.8.0+triton3.5` | `dbed19e8b579cb32cdd4791132aa0e670b541521` |
| FlagTree triton3.7 | `0.8.0+triton3.7` | `c0f59e2a2c0b95da7970c9fab82f72e684f642d3` |

FlagMega `v0.1.0` `ci/flagtree-ref.txt` separately pins FlagTree commit
`ab48b423cc60668e0e8559645947f22a3781be43` for its CI wheels. When using a prebuilt
FlagOS 2.3 FlagTree `0.8.0` wheel or vendor release image, record the actual FlagTree
commit/version and run `artifact verify` plus a numerical decode gate before comparing
performance. Never mix artifacts across different FlagTree revisions without regenerating.

## CLI Commands at `v0.1.0` (13 documented forms)

| Command | Key options |
|---|---|
| `verify INPUT` | `--expect-stage`, `--expect-dialect`, `--json` |
| `inspect INPUT` | `--json` (selection points, metadata, constant recipes) |
| `schedule INPUT` | `--function`, requires `bufferized_tir` checkpoint |
| `diff LHS RHS` | semantic diff (`equal`, added/removed/changed nodes) |
| `candidates INPUT` | list selection points, alternatives and suggested `select` commands |
| `select INPUT` | `--point`, `--candidate`, `--output PLAN.json`, `--rationale` |
| `import` | `--model`, `--layer N` or `--full-model`, `--mode {decode-1,prefill}`, `--num-tokens`, `--numerical-profile` (default `nncase`), `--output FILE.py` |
| `stage STAGE` | `--input`, `--output`, `--decisions PLAN.json` |
| `compile` | `--model` or `--input`, `--stop-after BOUNDARY`, `--emit-executable`, `--checkpoint`, `--codegen-backend {triton,cpp}`, `--require-review` |
| `resume` / `replay` | `--input FILE.py`, `--checkpoint`, `--emit-executable` (aliases) |
| `artifact verify` | `PATH` — checks manifest/schema and sections, does not re-run codegen |
| `artifact run` | `PATH --input FILE.pt [--input ...] --output FILE.pt [--device cuda:0] [--steps N]` |

Shared compiler options on `stage`/`compile`/`resume`/`replay` include `--target`,
`--target-backend {ftt,ntt}` (must match checkpoint's recorded backend on resume),
`--placement`, `--bufferize-opt-level {fast,optimized}` (set before bufferize),
`--dump-flags` (requires `--work-dir`), and `--shape-bucket-segment`.

## JSON Envelope and Streams

- With `--json`: one JSON object on stdout on both success and failure.
- Without `--json`: pretty JSON on stdout on success; `flagmega: <code>: <message>` on
  stderr on failure. Parse stdout, not stderr.

## User-Facing Environment Variables

Only these are documented compatibility surface (other `FLAGMEGA_*` variables are
internal solver/codegen/tuning knobs and may change without notice):

- `FLAGTREE_BACKEND`: `nvidia` (default) or `amd` at FlagTree build/install time.
- `FLAGTREE_TLE=1`: builds Triton Language Extensions used by FlagMega generated kernels.
- `FLAGTREE_FLAGMEGA=0`: disables FlagTree's bundled `flagmega` console entry point.
- `CUDA_VISIBLE_DEVICES` (NVIDIA) / `HIP_VISIBLE_DEVICES` (AMD): set explicitly.
- `CODEX_HOME`: default `~/.codex` for Codex skills installation.

## Benchmarking Contract

For any optimization claim: numerical gate first, baseline and candidate on the same
checkpoint, prompt, sampling, context, clocks and metric; at least two measured runs;
report every run including ties and regressions; state measurement boundary.
Do not run one concurrent benchmark with another process holding an active context
(pytest markers distinguish `gpu`, `gpu_exclusive` and `multi_gpu`).
