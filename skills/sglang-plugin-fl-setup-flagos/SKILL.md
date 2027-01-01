---
name: sglang-plugin-fl-setup-flagos
description: >
  Install and configure sglang-plugin-FL v0.4.0 for SGLang 0.5.18 on FlagOS 2.3 multi-chip
  inference stacks (with FlagGems v5.5.0 and optional FlagCX v0.15.0). Use when setting up
  SGLang on Ascend or other domestic accelerators via the FL plugin. Trigger phrases: 多芯推理
  SGLang, 国产芯片 SGLang 部署, SGLang 插件安装, multi-chip SGLang inference, setup
  sglang-plugin-FL.
argument-hint: "[backend]"
user-invocable: true
compatibility: "Linux, Python 3.10+, SGLang 0.5.18, sglang-plugin-FL v0.4.0, vendor accelerator runtime"
metadata:
  version: "2.3.0"
  category: "Deployment & Release"
  sub_category: "Stack Installation"
  tags: [sglang, sglang-plugin-fl, flaggems, flagcx, multi-chip, flagos-2.3]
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

# sglang-plugin-FL Setup (FlagOS 2.3)

Set up and verify SGLang multi-chip inference using the FlagOS `sglang-plugin-FL`
out-of-tree (OOT) plugin.

## FlagOS 2.3 Release Baseline

From the community GA manifest (`release/2.3/release-2.3.yaml`) and FEP-0141:

| Component | FlagOS 2.3 GA tag / version | Package / module |
|---|---|---|
| SGLang | `0.5.18` | `sglang` |
| sglang-plugin-FL | tag `v0.4.0` (`version = "0.4.0"`) | pip dist and module `sglang_fl` |
| FlagGems | tag `v5.5.0` | `flag_gems` |
| FlagTree | `0.8.0` (`0.8.0+triton3.6` GA entry; Ascend triton3.5 line) | `flagtree` (provides `triton` module) |
| FlagCX (optional) | tag `v0.15.0` | `flagcx` |
| FlagGems-sglang (sibling GA artifact) | tag `v0.2.0` | `flaggems_sglang` (see note below) |

**Important scope clarifications (verified from source, do not overclaim):**

1. `sglang-plugin-FL@v0.4.0` `pyproject.toml` depends only on `flag_gems` and `pyyaml`
   (optional extra `cuda = ["sglang==0.5.18"]`). Its runtime ATen and fused-op backends
   call `flag_gems` — installing `flaggems_sglang` alone does **not** switch plugin
   dispatch to it. Treat FlagGems-sglang as a separate operator library and verify
   actual executed providers via `SGLANG_FL_DISPATCH_LOG` and ATen logs.
2. Plugin README's environment table records a specific validated H100 setup
   (PyTorch `2.13.0+cu130`, FlagTree `0.6.2a1`, `sglang-kernel 0.4.6.post1`,
   `flashinfer 0.6.17`, FlagGems commit `8ea592...`), whereas FlagOS 2.3 GA ships
   FlagTree `0.8.0` and FlagGems `v5.5.0`. **Keep a coherent image/stack as a unit**:
   start from a validated 2.3 image and do not mix individual pins from two different
   stack tables blindly.
3. Known 2.3 acceptance gaps from FEP-0141: the selected W8A8 model, the NVIDIA 10%
   throughput-gain objective, and the second-accelerator result are undocumented
   (acceptance tracking issue #240). Do not report these as verified by default.
4. Three-layer replacement model of the plugin:
   - Layer 1: ATen operators via FlagGems (`flag_gems` replacement; `USE_FLAGGEMS=0` disables)
   - Layer 2: SGLang fused ops via `BaseFusedOp` OOT registry (`SGLANG_FL_OOT_ENABLED=0` disables)
   - Layer 3: Distributed communication (`SGLANG_FL_DIST_BACKEND` = `nccl` | `hccl` | `flagcx`)

## Architecture: Entry Points and Plugin Switches (SGLang 0.5.18)

`sglang-plugin-FL@v0.4.0` `pyproject.toml` registers two entry points, both named `sglang_fl`:

- `sglang.srt.platforms`: `sglang_fl = "sglang_fl:activate_platform"`
- `sglang.srt.plugins`: `sglang_fl = "sglang_fl:load_plugin"`

Verified behavior in SGLang `v0.5.18` `python/sglang/srt/plugins/__init__.py`:

- `SGLANG_PLUGINS` is a **comma-separated allowlist for general plugins**. Unset or `""`
  (empty) means **no filter (all general plugins load)**. Any non-empty non-matching
  value such as `SGLANG_PLUGINS="__none__"` matches nothing and **skips all general plugins**.
- `SGLANG_PLATFORM` selects a platform plugin when multiple are installed, and excludes
  general plugins belonging to *other* platform distributions. When setting
  `SGLANG_PLATFORM=sglang_fl`, also keep `sglang_fl` in `SGLANG_PLUGINS` (or leave
  `SGLANG_PLUGINS` unset) so `load_plugin` general hooks are not skipped.
- Clean native baseline for bisection: `SGLANG_PLUGINS="__none__"` and leave `SGLANG_PLATFORM`
  unset (or set the vendor's native platform name).

## Installation Workflow

### Step 1: Identify Mode and Hardware

Choose one of two modes based on the container and target hardware:

| Mode | When to use | Communication default |
|---|---|---|
| Standard NVIDIA CUDA | NVIDIA GPUs with official SGLang runtime image or 2.3 validated CUDA image | NCCL (`SGLANG_FL_DIST_BACKEND=nccl` default) |
| Empty (non-NVIDIA) | Ascend, MUSA, MetaX, Hygon, Iluvatar, Enflame, Kunlunxin, T-Head, Tsingmicro | Vendor backend (`hccl` on Ascend, etc.) or FlagCX |

FEP-0141 covers 10 vendor backends: NVIDIA, Huawei Ascend, Moore Threads, T-Head,
MetaX, Hygon, Iluvatar, Enflame, Kunlunxin and Tsingmicro.

### Step 2A: Standard NVIDIA CUDA Install

1. Start from `lmsysorg/sglang:v0.5.18-runtime` or the validated FlagOS 2.3 SGLang image.
   Do not replace the image's PyTorch, CUDA or Triton/FlagTree stack without checking
   compatibility.
2. Install plugin from tag `v0.4.0` with **`--no-deps`** so pip cannot pull PyPI
   `flag_gems` or `sglang` over validated packages:

```bash
mkdir -p ~/flagos-sglang && cd ~/flagos-sglang
git clone --depth 1 --branch v0.4.0 https://github.com/flagos-ai/sglang-plugin-FL.git
cd sglang-plugin-FL
python3 -m pip install --no-deps --no-build-isolation -e .
```

Note: plugin README's Option A snippet uses `pip install --no-deps -e .` without
`--no-build-isolation`; either is fine as long as `--no-deps` is kept and `setuptools>=64`
is present.

3. Verify FlagGems `v5.5.0` is present and importable (`python3 -c "import flag_gems"`).
   If absent, install FlagGems from tag `v5.5.0` with `--no-deps` and ensure FlagTree is
   the active Triton provider (do not install stock `triton` over FlagTree).
4. Optional FlagCX: on NVIDIA leave FlagCX uninstalled and `FLAGCX_PATH` unset unless
   FlagCX collectives or PD disaggregation transfer are explicitly needed.

### Step 2B: Non-NVIDIA Empty Mode Install

Why empty mode: standard SGLang `pyproject.toml` hard-pins CUDA-specific dependencies
(`torch`, `torchao`, `flashinfer`, etc.) that conflict with vendor PyTorch builds.
SGLang's `pyproject_other.toml` + `.[srt_empty]` installs pure-Python SGLang without them.

1. Keep the vendor image's PyTorch, `torch_npu`/`torch_musa`/vendor runtime packages.
   Install nothing that replaces vendor `torch`.
2. Install SGLang `v0.5.18` in empty mode:

```bash
cd ~/flagos-sglang
git clone --depth 1 -b v0.5.18 https://github.com/sgl-project/sglang.git
cd sglang/python
cp pyproject_other.toml pyproject.toml
python3 -m pip install -e ".[srt_empty]" --no-deps
```

If `.[srt_empty]` is installed with `--no-deps`, check imports afterwards and install
only missing pure-Python requirements explicitly (or run without `--no-deps` after
verifying `pyproject_other.toml` has no torch pin — report whichever path was taken).

3. Install `sglang-plugin-FL` `v0.4.0` and FlagGems `v5.5.0` with `--no-deps`:

```bash
cd ~/flagos-sglang
git clone --depth 1 --branch v0.4.0 https://github.com/flagos-ai/sglang-plugin-FL.git
cd sglang-plugin-FL
python3 -m pip install --no-deps --no-build-isolation -e .
```

(FlagGems `v5.5.0` install — see `install-stack-flagos` Step 3.3 if needed.)

### Step 2C: (Optional) FlagGems-sglang v0.2.0 Library

Only install when a specific operator integration explicitly imports `flaggems_sglang`:

```bash
pip install -U "scikit-build-core>=0.11" pybind11 ninja cmake
git clone --depth 1 --branch v0.2.0 https://github.com/flagos-ai/FlagGems-sglang.git
cd FlagGems-sglang
# pyproject declares dependencies=["torch", ...]; use --no-deps to protect vendor torch
pip install --no-build-isolation --no-deps .
python3 -c "import flaggems_sglang; print(flaggems_sglang.__file__)"
```

### Step 3: Environment Variables and Attention Backend

Required / recommended launch environment:

```bash
export SGLANG_PLUGINS=sglang_fl            # explicit allowlist for general plugin
# export SGLANG_PLATFORM=sglang_fl         # optional when multiple platform plugins exist
export USE_FLAGGEMS=1
# Use platform YAML safety defaults — do NOT set SGLANG_FL_FLAGOS_BLACKLIST="" thinking
# it is harmless if an existing shell exported a broad blacklist; unset it explicitly:
unset SGLANG_FL_FLAGOS_BLACKLIST SGLANG_FL_FLAGOS_WHITELIST
```

Choose `ATTENTION_BACKEND` deliberately — in empty environments SGLang defaults to
`flashinfer` on CUDA-like devices, which **fails** when `flashinfer` is not installed:

- `ascend` — Ascend NPU (use on Ascend hardware)
- `triton` — built-in Triton attention; use only when platform's Triton/FlagTree and
  downstream call path are verified
- vendor-verified backend from platform notes

For FlagCX (only when installed and required):

```bash
export SGLANG_FL_DIST_BACKEND=flagcx     # or unset FLAGCX_PATH for default
export FLAGCX_PATH=/path/to/FlagCX
# FlagCX v0.15.0 install is from repo root: FLAGCX_ADAPTOR=<adaptor> pip install --no-build-isolation --no-deps .
```

### Step 4: Launch and Smoke Test

Always pass `--disable-piecewise-cuda-graph` — plugin README Known Issues states
FlagGems Triton kernels contain `logging.Logger` calls incompatible with `torch.compile`
(piecewise CUDA graph); regular CUDA graph works normally where supported.

```bash
export SGLANG_PLUGINS=sglang_fl
export ATTENTION_BACKEND=<verified_backend>

python3 -m sglang.launch_server \
    --model-path <MODEL_PATH> \
    --tp <TP_SIZE> \
    --port 30000 \
    --disable-piecewise-cuda-graph \
    > /tmp/sglang_fl_server.log 2>&1 &
echo $! > /tmp/sglang_fl_server.pid
```

Poll `/health` via HTTP status code until ready (timeout 300s), then send a chat request:

```bash
curl -sf -o /dev/null -w "%{http_code}\n" http://127.0.0.1:30000/health
curl -s http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"default","messages":[{"role":"user","content":"List the first 5 primes."}],"max_tokens":64,"temperature":0}'
```

Validate installation statically with the bundled script (JSON report; exit 0 = PASS):

```bash
python3 <SKILL_DIR>/scripts/validate_sglang_plugin.py --mode empty
```

Stop the server cleanly at the end of verification:

```bash
kill $(cat /tmp/sglang_fl_server.pid) 2>/dev/null || true
```

## Diagnostics and Precision Bisection

### Dispatch and ATen Logs

```bash
export SGLANG_FL_DISPATCH_LOG=/tmp/dispatch.log
export SGLANG_FLAGGEMS_RECORD=1 SGLANG_FLAGGEMS_LOG_PATH=/tmp/gems_aten.txt
```

After one inference request:
- `sort -u /tmp/dispatch.log` → check which backend handled `SiluAndMul`, `RMSNorm`, etc.
  (`flagos`, `vendor(...)`, `reference`). An empty log means general plugin hooks did
  not run (check `SGLANG_PLUGINS` / `SGLANG_PLATFORM` and entry points).
- `sort -u /tmp/gems_aten.txt` → shows which ATen ops were actually replaced by FlagGems.

### Bisection Order (Native → Layer 2 → Layer 1)

Keep `ATTENTION_BACKEND` and model settings identical across steps:

1. **Native baseline (no plugin general hooks):**
   `SGLANG_PLUGINS="__none__"` with `SGLANG_PLATFORM` unset (or vendor native platform).
2. **Only Layer 2 fused ops (disable ATen replacement):**
   `SGLANG_PLUGINS=sglang_fl USE_FLAGGEMS=0` (keep `SGLANG_FL_FLAGOS_BLACKLIST` unset).
3. **Per-op fused-op isolation:**
   `USE_FLAGGEMS=0 SGLANG_FL_PER_OP="silu_and_mul=flagos;rms_norm=reference"`.
4. **Only ATen replacement (disable Layer 2 OOT):**
   `SGLANG_FL_OOT_ENABLED=0` (`USE_FLAGGEMS=1`).

Note: `SGLANG_FL_DENY_VENDORS=cuda` is a **coverage audit switch** that removes vendor
fallback and is expected to cause `No available implementation` for uncovered ops —
do not set it as a normal serving default.

### Environment Variables Reference (Plugin v0.4.0)

| Variable | Default | Meaning |
|---|---|---|
| `SGLANG_FL_OOT_ENABLED` | `1` | Layer 2 fused-op dispatch master switch |
| `SGLANG_FL_PREFER` | `flagos` | Backend preference: `flagos` / `vendor` / `reference` |
| `SGLANG_FL_PER_OP` | — | Per-op priority, e.g. `rms_norm=vendor\|flagos` |
| `SGLANG_FL_FLAGOS_BLACKLIST` / `WHITELIST` | unset (YAML defaults) | Layer 1 ATen op exclusions/allowlist (mutually exclusive; leave blacklist unset to use platform YAML defaults) |
| `SGLANG_FL_OOT_BLACKLIST` / `WHITELIST` | unset | Layer 2 fused op exclusions/allowlist (mutually exclusive) |
| `USE_FLAGGEMS` | `1` | Layer 1 ATen replacement switch |
| `SGLANG_FL_DIST_BACKEND` | `nccl` (or `flagcx` if `FLAGCX_PATH` set) | Layer 3 comm backend: `nccl` / `hccl` / `flagcx` |
| `FLAGCX_PATH` | unset | FlagCX root path |
| `SGLANG_FL_CONFIG` | auto YAML | Custom dispatch YAML path |
| `SGLANG_FL_STRICT` | `0` | `1` disables fallback to next backend |

Note: `SGLANG_FL_PER_OP` uses `|` between alternatives (`rms_norm=vendor|flagos`); when
passing it inside double quotes in shell no escaping is needed, inside YAML/JSON escape as required.

## Examples

**Example 1: Quick NVIDIA verification on an existing SGLang 0.5.18 container**
1. Keep preinstalled torch/flashinfer.
2. Install plugin `v0.4.0` with `--no-deps`.
3. Run `validate_sglang_plugin.py --mode nvidia-cuda` → confirm `entry_points_registered: true`.
4. Launch with `--disable-piecewise-cuda-graph` and send a `/v1/chat/completions` request.

**Example 2: Ascend empty-mode output divergence**
1. Confirm native baseline with `SGLANG_PLUGINS="__none__"` and `ATTENTION_BACKEND=ascend`.
2. Enable plugin with `USE_FLAGGEMS=0` → if passes, issue is in Layer 1 ATen replacement.
3. Use `SGLANG_FL_FLAGOS_WHITELIST` (small set) or `SGLANG_FL_PER_OP` to find the specific op.

**Example 3: Distributed TP benchmark after functional pass**
Use `python -m sglang.bench_serving --backend sglang --port 30000 --dataset-name random-ids --random-input-len 4096 --random-output-len 1024 --max-concurrency 64 --num-prompts 64` (FEP-0141 pattern; run warmup first and verify all 64 requests complete).

## Troubleshooting

| Symptom | Likely cause & fix |
|---|---|
| `flashinfer` ImportError in empty mode | `ATTENTION_BACKEND` unset or `flashinfer`; set verified backend (`triton` or `ascend`). |
| Hang or compile error in torch.compile / piecewise graph | Launch without `--disable-piecewise-cuda-graph`. |
| `dispatch.log` empty | General plugin not loaded — check `SGLANG_PLUGINS` contains `sglang_fl` (or is unset/empty, not `__none__`), check `validate_sglang_plugin.py` entry points. |
| Both `WHITELIST` and `BLACKLIST` set | Plugin rejects or misbehaves — unset the one not wanted (mutually exclusive). |
| OOM at engine startup | Lower `--mem-fraction-static` (e.g. `0.5` default or lower) and check TP/device memory. |
| `No available implementation` | `SGLANG_FL_DENY_VENDORS` set (audit mode) or op missing both flagos and reference impl — unset deny list or configure fallback. |
