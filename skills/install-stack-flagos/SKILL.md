---
name: install-stack-flagos
description: |
  Install the FlagOS 2.3 multi-chip inference stack (vLLM 0.32.0 main line or 0.24.0,
  FlagTree 0.8.0, FlagGems v5.5.0, FlagCX v0.15.0, vllm-plugin-FL v0.5.0 or v0.3.1)
  inside a running accelerator container. Reuses matching preinstalled vLLM builds,
  selects verified FlagTree wheels from FlagOS PyPI, and validates imports and entry
  points. Use after gpu-container-setup-flagos or on a vendor-provided base image.
user-invokable: true
metadata:
  version: "2.3.0"
  category: "Deployment & Release"
  sub_category: "Stack Installation"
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


# Install FlagOS 2.3 Multi-Chip Software Stack

Install and verify the FlagOS 2.3 inference stack inside a running container, in
dependency order, with per-package validation and structured JSON reporting.

## Authoritative Version Baseline (FlagOS 2.3 GA)

Versions come from the community GA manifest
[`release/2.3/release-2.3.yaml`](https://github.com/flagos-ai/community/blob/main/release/2.3/release-2.3.yaml)
and FEP-0140 (vLLM-Plugin-FL multi-version release):

| Component | FlagOS 2.3 version | Notes |
|---|---|---|
| vLLM (main line) | `0.32.0` | NVIDIA: full official CUDA distribution. Non-NVIDIA: vendor wheel or `empty` source build. |
| vLLM (secondary line) | `0.24.0` | Only when explicitly requested; use plugin `v0.3.1` (0.28 was skipped in 2.3). |
| vllm-plugin-FL | tag `v0.5.0` (vLLM 0.32) / tag `v0.3.1` (vLLM 0.24) | Python package `vllm_fl`, pip dist `vllm-plugin-fl`. Always `--no-deps`. |
| FlagTree | git tag `0.8.0+triton3.6` (also `+triton3.5`, `+triton3.7`) | PyPI wheel version is `0.8.0` or `0.8.0+<vendor><triton>` — NOT `0.8.0+triton3.6`. |
| FlagGems | tag `v5.5.0` | Repo `flagos-ai/FlagGems`, pip dist `flag_gems` (pure wheel `5.5.0`). |
| FlagCX | tag `v0.15.0` | Optional on single-chip and default-NVIDIA (NCCL); required for FlagCX collectives / multi-chip comm. |

### Hard Rules

1. **Preserve a working container stack.** If the container already has the target
   base vLLM version and vendor PyTorch, **reuse vLLM** unless the user explicitly
   asks to reinstall. Never overwrite vendor `torch` or official NVIDIA vLLM CUDA
   extensions with an `empty` wheel or `pip` dependency resolution.
2. **Read the vendor deployment guide first when available.** Plugin v0.5.0 guides
   live at `https://github.com/flagos-ai/vllm-plugin-FL/tree/v0.5.0/docs/usage/`:
   `nvidia.md`, `ascend.md`, `metax.md`, `thead.md`, `iluvatar.md`, `enflame.md`,
   `musa.md`, `hygon.md`, `kunlunxin.md`, `amd.md`, `sunrise.md`, `tsingmicro.md`
   (Tsingmicro is eager-only on 0.32), `evas.md`. Vendor guide pins override generic commands here.
3. **Never run `pip install -r requirements.txt` in `vllm-plugin-FL`.** Tag `v0.5.0`
   has a `requirements/` directory (not `requirements.txt`), and plugin installation
   must use `--no-deps` so it cannot pull a different vLLM or torch.
4. **Never `cd plugin/torch` to install FlagCX.** Since FlagCX 0.13+/0.15, packaging
   is at the **repository root** (`plugin/torch/` no longer has `setup.py` or
   `pyproject.toml`).

## Skill Components

```
install-stack-flagos/
├── SKILL.md
├── scripts/
│   ├── detect_network.py           # Probe GitHub/PyPI -> JSON (github.prefix, pypi.index_flag)
│   ├── collect_env_info.py         # Python/glibc/arch/vendor/disk info (JSON)
│   ├── select_flagtree_wheel.py    # Query FlagOS PyPI -> verified flagtree==0.8.0... wheel
│   └── validate_packages.py        # Import-test packages + entry points + versions (JSON)
└── references/
    ├── vendor-mappings.md          # FlagCX v0.15.0 make flags, adaptors, wheel suffixes
    └── network-mirrors.md          # JSON fields and mirror rules
```

## Prerequisites

- A running Docker container with PyTorch + accelerator access
  (from `/gpu-container-setup-flagos` or a vendor release image).
- Container name, GPU vendor, and target vLLM line (default `0.32.0`, optional `0.24.0`).

## Execution Flow

### Step 0: Resolve Container, Vendor and vLLM Line

Verify the container is running and collect its environment:

```bash
docker inspect --format='{{.State.Status}}' <CONTAINER> | grep -q running
docker cp <SKILL_DIR>/scripts/collect_env_info.py <CONTAINER>:/tmp/
docker exec <CONTAINER> python3 /tmp/collect_env_info.py
```

Parse the JSON fields `vendor`, `python_version`, `arch`, `glibc_version`, and
`disk_free_gb` (require >= 10 GB free; ask user if lower). If `vendor` is `unknown`
and not supplied by the user, ask the user. Normalize vendor aliases using
`references/vendor-mappings.md` (e.g. `hygon` -> `hcu`, `musa` -> `mthreads`).

Select target line:
- Default: `VLLM_TARGET=0.32.0`, `PLUGIN_TAG=v0.5.0`
- Secondary (only on explicit request): `VLLM_TARGET=0.24.0`, `PLUGIN_TAG=v0.3.1`

### Step 1: Detect Network and Export JSON Fields

Run `detect_network.py` inside the container and export its actual JSON fields:

```bash
docker cp <SKILL_DIR>/scripts/detect_network.py <CONTAINER>:/tmp/
NET_JSON=$(docker exec <CONTAINER> python3 /tmp/detect_network.py)
export GITHUB_PREFIX=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["github"]["prefix"])' "$NET_JSON")
export PIP_INDEX=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["pypi"]["index_flag"])' "$NET_JSON")
```

`GITHUB_PREFIX` is `https://github.com` (or mirror prefix without trailing slash);
`PIP_INDEX` is empty or `-i https://pypi.tuna.tsinghua.edu.cn/simple`. Both are
**shell variables in your current shell** — pass their expanded values into
`docker exec` commands explicitly (do not rely on them being set inside the container).

### Step 2: Ensure Build Backend Dependencies (No Torch Changes)

Plugin and FlagCX builds use `--no-build-isolation`. Install only build backends
(never let pip install or upgrade `torch` during this step):

```bash
docker exec <CONTAINER> python3 -m pip install ${PIP_INDEX} \
  "setuptools>=77.0.3,<81.0.0" "setuptools-scm>=8.0" wheel packaging \
  "scikit-build-core==0.11" pybind11 ninja cmake
```

If a vendor image pins a different setuptools for its SDK and breaks, restore the
vendor pin and install with build isolation (omit `--no-build-isolation`, keep `--no-deps`).

### Step 3: Install Packages

Order: **vLLM → FlagTree → FlagGems → FlagCX (if needed) → vllm-plugin-FL**.

#### 3.1: vLLM (reuse by default)

Check what is already installed inside the container:

```bash
docker exec <CONTAINER> python3 -c \
  "import importlib.metadata as m; print(m.version('vllm'))" 2>/dev/null || true
```

- If the base version (`0.32.0` or `0.24.0+...` with matching base) already matches
  `VLLM_TARGET`, **skip vLLM installation and record `reused: true`**.
- Otherwise:
  - **NVIDIA (0.32.0):** install the full official CUDA distribution `vllm==0.32.0`
    (or use official base image `vllm/vllm-openai:v0.32.0-cu129` / vendor CI image
    `harbor.baai.ac.cn/plugin/vllm-plugin-fl:v0.32.0-cuda-ci`). Never use an `empty`
    build on NVIDIA.
  - **Non-NVIDIA:** prefer the vendor prebuilt wheel from the platform guide, or build
    `empty` vLLM from the exact upstream tag with `--no-deps`:

```bash
docker exec <CONTAINER> bash -c '
set -e
git clone --depth 1 --branch v0.32.0 https://github.com/vllm-project/vllm.git /tmp/vllm-src
cd /tmp/vllm-src
VLLM_TARGET_DEVICE=empty python3 -m pip install --no-build-isolation --no-deps .
'
```

Replace `v0.32.0` with `v0.24.0` when `VLLM_TARGET=0.24.0`. Use `GITHUB_PREFIX` for
the clone URL if GitHub mirror is needed. **GATE:** if vLLM cannot be installed and
imported → report FAIL and stop.

#### 3.2: FlagTree 0.8.0 (wheel)

Run on the host (or inside container — pure stdlib), passing the **container's**
`python_version` and `arch` from Step 0:

```bash
python3 <SKILL_DIR>/scripts/select_flagtree_wheel.py \
  --vendor <VENDOR> --python <PY_VER> --arch <ARCH> --version 0.8.0
```

If `status == "FOUND"`:
1. Uninstall stock Triton distributions that would shadow FlagTree (`triton`,
   `triton-ascend`; only uninstall once per container).
2. Install the exact wheel from JSON field `install_cmd` inside the container
   (it pins `flagtree==<exact_version>`, the FlagOS PyPI index and `--no-deps`).
3. Verify `python3 -c "import triton; print(triton.__version__, triton.__file__)"`.

If `status == "NOT_FOUND"`, do **not** substitute a random vendor suffix. Check the
vendor image's preinstalled compiler or build FlagTree from source tag
`0.8.0+triton<3.5|3.6>` with `FLAGTREE_BACKEND=<flagtree_backend>` per
`https://github.com/flagos-ai/FlagTree/tree/0.8.0+triton3.6`. If no compatible
FlagTree can be installed, record failure (pipeline may continue to PARTIAL only
if user accepts).

#### 3.3: FlagGems v5.5.0

Clone from `flagos-ai/FlagGems` (NOT the old `FlagOpen` org) at tag `v5.5.0` and
install with `--no-deps` so vendor `torch` and FlagTree are not replaced:

```bash
docker exec <CONTAINER> bash -c '
set -e
git clone --depth 1 --branch v5.5.0 <GITHUB_PREFIX>/flagos-ai/FlagGems.git /tmp/FlagGems
cd /tmp/FlagGems
python3 -m pip install --no-build-isolation --no-deps .
python3 -c "import flag_gems; print(flag_gems.__version__)"
'
```

> **Caution:** FlagGems v5.5.0 optional extras such as `[ascend-cann900]` or
> `[nvidia-cuda128]` pin specific older FlagTree wheels (0.6.x/0.7.x). Do **not**
> install those extras over a FlagOS 2.3 FlagTree 0.8.0 environment unless the
> vendor guide explicitly specifies them.
>
> For explicit vLLM fused operators on vLLM 0.32, the GA release also ships
> **FlagGems-vllm `v0.3.0`** — follow
> `https://github.com/flagos-ai/vllm-plugin-FL/blob/v0.5.0/docs/flaggems-vllm.md`
> (keep general ATen registration in FlagGems).

#### 3.4: FlagCX v0.15.0 (conditional / optional)

Skip FlagCX on single-device runs or NVIDIA runs that keep NCCL. Install FlagCX when
the user requests FlagCX collectives / PD transfer, or when the vendor guide uses it
as the communication backend.

Look up `<MAKE_FLAG>` and `<ADAPTOR>` in `references/vendor-mappings.md` (canonical
values from FlagCX `v0.15.0` `plugin/torch/_build_config.py` — e.g. Iluvatar is
`USE_ILUVATAR`/`iluvatar`, Hygon is `USE_DU`/`du`, Kunlunxin is `USE_KUNLUNXIN`/`klx`).

Install from the **FlagCX repository root** (Option A — builds C++ library and
Python extension together; needs `setuptools_scm` from Step 2):

```bash
docker exec <CONTAINER> bash -c '
set -e
git clone --depth 1 --branch v0.15.0 <GITHUB_PREFIX>/flagos-ai/FlagCX.git /tmp/FlagCX
cd /tmp/FlagCX
git submodule update --init --recursive
FLAGCX_ADAPTOR=<ADAPTOR> <MAKE_FLAG>=1 \
  python3 -m pip install --no-build-isolation --no-deps .
python3 -c "import flagcx; print(flagcx.__file__)"
'
```

If `FLAGCX_TORCH_BACKEND=flagos` is required by a Torch-FL integration, note it is
supported only for adaptors `ascend`, `enflame`, `tsm` (FlagCX default is `vendor`).
Set `FLAGCX_PATH=/tmp/FlagCX` at runtime **only** when FlagCX is intended to be used.

#### 3.5: vllm-plugin-FL (tag v0.5.0 or v0.3.1)

Install Python-only by default (FEP-0140 standard):

```bash
docker exec <CONTAINER> bash -c '
set -e
git clone --depth 1 --branch v0.5.0 <GITHUB_PREFIX>/flagos-ai/vllm-plugin-FL.git /tmp/vllm-plugin-FL
cd /tmp/vllm-plugin-FL
VLLM_VENDOR= python3 -m pip install --no-build-isolation --no-deps -e .
export VLLM_PLUGINS=fl
python3 -c "import vllm_fl; from importlib.metadata import version; print(version(\"vllm-plugin-fl\"))"
'
```

Use tag `v0.3.1` for the `0.24.0` line. Only build native extension `vllm_fl._C`
when the platform guide requires it (for configurations on `empty` vLLM needing
native C++ support):

```bash
VLLM_VENDOR=cuda python3 -m pip install --no-build-isolation --no-deps -e .
python3 -c "import vllm_fl._C"
```

NVIDIA uses the Python-only install (its native ops come from official vLLM CUDA).
**GATE:** if `vllm-plugin-FL` install or import fails → exit skill with FAIL.

### Step 4: Validate All Packages

```bash
docker cp <SKILL_DIR>/scripts/validate_packages.py <CONTAINER>:/tmp/
docker exec <CONTAINER> python3 /tmp/validate_packages.py \
  --expected-vllm <0.32.0|0.24.0> --expected-plugin <0.5.0|0.3.1> --vendor <VENDOR>
# Add --require-flagcx only when FlagCX is part of the required stack.
```

Exit code 0 means the gate passed (vLLM version match + `vllm_fl` real import +
both `fl` entry points in `vllm.platform_plugins` and `vllm.general_plugins` +
plugin version match). FlagCX is not counted as mandatory unless `--require-flagcx`
is passed, so single-chip/Ascend/NCCL setups can reach `PASS`.

### Step 5: Runtime Environment

Persist runtime defaults only for shells started via login bashrc (or pass them per command):

```bash
docker exec <CONTAINER> bash -c "echo 'export VLLM_PLUGINS=fl' >> ~/.bashrc"
```

Key runtime variables on vLLM 0.32 / plugin v0.5.0:
- `VLLM_PLUGINS=fl` selects the FL plugin among installed plugins. **Unset (`VLLM_PLUGINS` absent)
  loads all installed plugins; `VLLM_PLUGINS=""` loads no plugins** (native vLLM baseline).
- `USE_FLAGGEMS=1` (default on) enables FlagGems; `USE_FLAGGEMS=0` disables ATen replacement.
- `VLLM_FL_PREFER` = `flagos` (default) | `vendor` | `reference`; `VLLM_FL_PREFER_ENABLED=false`
  disables FL dispatch entirely (do not use as a serving default).

### Step 6: Produce Final Report

Combine package results and `validate_packages.py` JSON:

```json
{
  "status": "PASS | PARTIAL | FAIL",
  "stage": "install-stack",
  "container": "<name>",
  "vendor": "<vendor>",
  "release": "FlagOS 2.3",
  "vllm_target": "0.32.0",
  "packages": {
    "vllm": {"status": "PASS", "version": "0.32.0", "reused": true},
    "flagtree": {"status": "PASS", "version": "0.8.0"},
    "flaggems": {"status": "PASS", "version": "5.5.0"},
    "flagcx": {"status": "PASS | SKIPPED", "version": "0.15.0"},
    "vllm_plugin_fl": {"status": "PASS", "version": "0.5.0"}
  },
  "flagcx_path": null,
  "gate_passed": true,
  "errors": []
}
```

- `PASS` — `gate_passed` is true and all required core packages (`flagtree`,
  `flaggems`, plus `flagcx` when required) pass.
- `PARTIAL` — gate passed but optional/non-gate component failed.
- `FAIL` — gate failed (vLLM or plugin version/import/registration mismatch).

## Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `vllm` imports CUDA `.so` failure on NPU/DCU | Official CUDA wheel was installed on a non-NVIDIA backend. Reinstall vendor wheel or `VLLM_TARGET_DEVICE=empty` vLLM from the right tag. |
| `vllm_plugin_fl` reports `version_match: false` | Installed an older `vllm-plugin-fl` wheel from PyPI index (hosted repo may only have 0.3.x). Build from tag `v0.5.0` (or `v0.3.1`). |
| Plugin not loaded in `vllm serve` | Check `VLLM_PLUGINS` is not `""` and entry points exist: `validate_packages.py`. |
| FlagCX `pip install` fails with missing `pyproject` in `plugin/torch` | Old instruction used — install from FlagCX repo root (see Step 3.4). |
| FlagCX build fails on `setuptools_scm` | Run Step 2 first (needed because of `--no-build-isolation`). |
| FlagTree wheel `NOT_FOUND` | Check exact `--python` and `--arch` from `collect_env_info.py`; use vendor prebuilt wheel/image or source tag fallback. |
| Model output diverges after installing FlagGems | Follow `model-verify-flagos` A/B runs and `VLLM_FL_FLAGOS_BLACKLIST` per-op isolation. |

## Timeout Rules

| Operation | Timeout |
|-----------|---------|
| pip install (prebuilt wheel) | 300s |
| pip build from source (vLLM empty / plugin / FlagCX) | 1200s |
| git clone | 180s |
| make / native compile | 900s |
| Network probe | 5s |
| Validation (import) | 30s |
