---
name: vllm-plugin-fl-setup-flagos
description: >
  Install and configure vllm-plugin-FL for FlagOS 2.3 hardware backends using the
  vLLM 0.32.0 + plugin v0.5.0 main line (or vLLM 0.24.0 + plugin v0.3.1 secondary line).
  Covers NVIDIA native CUDA, non-NVIDIA empty builds, FlagTree 0.8.0, FlagGems v5.5.0,
  optional FlagCX v0.15.0, runtime dispatch variables, and model verification. Use when
  setting up vllm-plugin-fl, configuring a specific chip backend, resolving runtime
  issues, or launching inference with the FL plugin.
argument-hint: "[backend]"
user-invocable: false
compatibility: "Linux, Python 3.10–3.13 (<3.14 per plugin pyproject), vLLM 0.32.0 (or 0.24.0), accelerator with vendor drivers"
metadata:
  version: "2.3.0"
  author: flagos-ai
  category: "Deployment & Release"
  sub_category: "Stack Installation"
  tags: [vllm, vllm-plugin-fl, flaggems, flagcx, setup, installation, flagos-2.3]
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

# vLLM-Plugin-FL Setup (FlagOS 2.3)

## Overview

vLLM-Plugin-FL extends vLLM to run model inference across heterogeneous accelerators
using FlagOS's unified stack (FlagGems operators, FlagTree compiler, and optional
FlagCX communication). It registers a vLLM platform plugin (`fl`) and general model
hooks via Python entry points.

This skill targets **FlagOS 2.3 GA** per the community manifest
`https://github.com/flagos-ai/community/blob/main/release/2.3/release-2.3.yaml` and
FEP-0140:

- **Main line:** vLLM `0.32.0` + `vllm-plugin-FL` tag `v0.5.0` (12 vendor backends
  listed in the plugin README support matrix plus EVAS extension platform).
- **Secondary line:** vLLM `0.24.0` + `vllm-plugin-FL` tag `v0.3.1` (0.28 was skipped).

### Version Rules

| Component | Version / Tag | Install rule |
|---|---|---|
| vLLM | `0.32.0` main / `0.24.0` secondary | NVIDIA uses **official full CUDA** distribution. Non-NVIDIA uses **vendor wheel** or **source `empty` build**. Never install an `empty` build on NVIDIA. |
| vllm-plugin-FL | `v0.5.0` / `v0.3.1` | `pip install --no-build-isolation --no-deps -e .` (no `requirements.txt` at these tags). |
| FlagTree | `0.8.0+triton3.6` (or `3.5` on Ascend) | PyPI wheel version is `0.8.0` (NVIDIA) or `0.8.0+<suffix>`; use `install-stack-flagos` wheel selector. |
| FlagGems | `v5.5.0` | Repo `flagos-ai/FlagGems`, `pip install --no-build-isolation --no-deps .`. |
| FlagGems-vllm | `v0.3.0` | For explicit fused ops on vLLM 0.32; follow plugin `docs/flaggems-vllm.md`. |
| FlagCX | `v0.15.0` | Optional; keep NCCL as default on NVIDIA unless FlagCX is explicitly required. |

## Installation Workflow

### Step 1: Identify Backend and Pick the Official Platform Guide

```bash
nvidia-smi          # NVIDIA
npu-smi info        # Huawei Ascend
mthreads-gmi        # Moore Threads
ixsmi               # Iluvatar
mx-smi              # MetaX
hy-smi              # Hygon DCU (du)
xpu-smi             # Kunlunxin
efsmi               # Enflame
```

Find the matching deployment guide in the plugin tag (`v0.5.0` for vLLM 0.32, `v0.3.1` for vLLM 0.24):
`https://github.com/flagos-ai/vllm-plugin-FL/blob/v0.5.0/docs/usage/<guide>.md`

| Vendor | Guide file | Reference doc in this skill |
|---|---|---|
| NVIDIA | `nvidia.md` | Inline below |
| Ascend | `ascend.md` | [references/npu.md](references/npu.md) |
| MetaX | `metax.md` | Official guide |
| T-Head (PPU) | `thead.md` | Official guide |
| Iluvatar | `iluvatar.md` | [references/iluvatar_gpu.md](references/iluvatar_gpu.md) |
| Enflame | `enflame.md` | Official guide |
| Moore Threads | `musa.md` | [references/mthreads_gpu.md](references/mthreads_gpu.md) |
| Hygon | `hygon.md` | FlagCX `USE_DU=1`, adaptor `du` |
| Kunlunxin | `kunlunxin.md` | FlagCX `USE_KUNLUNXIN=1`, adaptor `klx` |
| AMD | `amd.md` | New in 2.3; official guide |
| Sunrise | `sunrise.md` | Official guide |
| Tsingmicro | `tsingmicro.md` | Eager-only on 0.32; official guide |
| EVAS | `evas.md` | Official guide (extension platform) |

**Always prefer the vendor guide's image and preinstalled dependency versions.**
Keep preinstalled PyTorch, vendor SDK and native extensions intact.

### Step 2: Prepare vLLM (Reuse Compatible Install)

Verify the installed vLLM base version:

```bash
python3 -c "import importlib.metadata as m; print(m.version('vllm'))"
```

If it already matches `0.32.0` (including vendor suffixes such as `0.32.0+empty` or
`0.32.0+flagos`), **do not reinstall it**.

If missing or mismatched:

- **NVIDIA:** use full official CUDA vLLM `0.32.0` (e.g. base image `vllm/vllm-openai:v0.32.0-cu129`
  or vendor CI image `harbor.baai.ac.cn/plugin/vllm-plugin-fl:v0.32.0-cuda-ci`).
  Do not overwrite its native CUDA extensions with an `empty` package.
- **Non-NVIDIA:** install the vendor's prebuilt `0.32.0` wheel from the platform guide,
  or build upstream `v0.32.0` from source with the `empty` device target:

```bash
git clone --depth 1 -b v0.32.0 https://github.com/vllm-project/vllm.git
cd vllm
VLLM_TARGET_DEVICE=empty pip install -v --no-build-isolation --no-deps .
```

### Step 3: Install FlagTree 0.8.0 and FlagGems v5.5.0

Install FlagTree **before** FlagGems. Use a verified wheel from FlagOS PyPI matching
vendor, Python tag and CPU architecture (see `references/npu.md` for Ascend), or keep
the vendor image's preinstalled FlagTree:

```bash
# Example: NVIDIA cp312 x86_64 base wheel on FlagOS PyPI
python3 -m pip uninstall -y triton
python3 -m pip install "flagtree==0.8.0" --no-deps \
  --index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple \
  --trusted-host=resource.flagos.net
```

Do not install a second `triton` distribution over FlagTree afterwards.

Install FlagGems from its 2.3 tag (never `pip install` unpinned dependencies that
could replace torch or Triton):

```bash
pip install -U scikit-build-core==0.11 pybind11 ninja cmake
cd ~/flagos-workspace
git clone --depth 1 --branch v5.5.0 https://github.com/flagos-ai/FlagGems.git
cd FlagGems
pip install --no-build-isolation --no-deps .
python3 -c "import flag_gems; print(flag_gems.__version__)"
```

For vLLM 0.32 fused operator coverage, check `docs/flaggems-vllm.md` at plugin tag
`v0.5.0` for `FlagGems-vllm` (`v0.3.0` GA tag); it complements rather than replaces FlagGems.

### Step 4: Install vllm-plugin-FL

Clone the release tag explicitly — **do not** rely on a floating branch or README
branch examples like `0.5.0-dev` when targeting GA:

```bash
mkdir -p ~/flagos-workspace && cd ~/flagos-workspace
git clone --depth 1 --branch v0.5.0 https://github.com/flagos-ai/vllm-plugin-FL.git
cd vllm-plugin-FL

# Python-only installation (default; used by NVIDIA and FEP-0140 standard check)
VLLM_VENDOR= python3 -m pip install --no-build-isolation --no-deps -e .
```

Only when the platform guide requires native extension `vllm_fl._C` (for example
certain non-NVIDIA `empty`-vLLM graph/custom-op paths):

```bash
VLLM_VENDOR=cuda python3 -m pip install --no-build-isolation --no-deps -e .
python3 -c "import vllm_fl._C"
```

Verify import, version and entry points:

```bash
export VLLM_PLUGINS='fl'
python3 -c "import vllm_fl; from importlib.metadata import version; print(version('vllm-plugin-fl'))"
```

Notes:

- Tag `v0.5.0` has **no `requirements.txt`** (`requirements/` directory holds
  `cuda.txt`, `ascend.txt`, `iluvatar.txt`, `musa.txt` reference pins). Do not bulk-install
  them over a validated container; install only missing pure-Python packages explicitly.
- Enable the plugin explicitly with `export VLLM_PLUGINS='fl'`. Remember: leaving
  `VLLM_PLUGINS` unset loads all installed plugins, while `VLLM_PLUGINS=""` disables them.

### Step 5: (Optional) Install FlagCX v0.15.0

Skip for single-device verification, and leave unset on NVIDIA unless intentionally
using FlagCX. On Ascend, FlagCX is not needed for standard HCCL runs.

```bash
cd ~/flagos-workspace
git clone --depth 1 --branch v0.15.0 https://github.com/flagos-ai/FlagCX.git
cd FlagCX
git submodule update --init --recursive

# Pythonic build from repository ROOT (do not cd plugin/torch — no setup.py there).
# Choose adaptor from: nvidia, ascend, iluvatar, metax, musa, du (Hygon), klx (Kunlunxin),
# enflame, tsm (Tsingmicro), sunrise, ppu (T-Head), amd, cambricon.
FLAGCX_ADAPTOR=nvidia python3 -m pip install --no-build-isolation --no-deps .
export FLAGCX_PATH="$PWD"   # Set at runtime only when FlagCX is used
python3 -c "import flagcx; print('FlagCX installed')"
```

### Step 6: Runtime Configuration and Quick Test

1. Ask the user for a local model path (for example `/models/Qwen3-4B` or a 2.3 baseline model).
2. Set minimal environment for the FL plugin:

```bash
export VLLM_PLUGINS=fl
export USE_FLAGGEMS=1
# Optional dispatch policy (defaults are usually best first):
# export VLLM_FL_PREFER=flagos          # flagos | vendor | reference
# export VLLM_FL_FLAGOS_BLACKLIST=...   # temporary per-op isolation
```

3. Run offline inference. Parameterize `enforce_eager` by platform (Tsingmicro is
   eager-only on 0.32; follow vendor guide for Ascend/MUSA/Iluvatar graph settings):

```python
from vllm import LLM, SamplingParams
from vllm.platforms import current_platform

if __name__ == "__main__":
    llm = LLM(
        model="/path/to/model",
        max_num_batched_tokens=16384,
        enforce_eager=(current_platform.device_type in {"npu", "txda"}),
    )
    out = llm.generate(["Hello, my name is"], SamplingParams(max_tokens=32, temperature=0.0))
    print(out[0].outputs[0].text)
```

4. For service verification, start `vllm serve /path/to/model` with `VLLM_PLUGINS=fl`,
   check `curl http://127.0.0.1:8000/health` and send a `/v1/chat/completions` request.

## Troubleshooting

- **Plugin not loaded:** check `VLLM_PLUGINS` is not `""`, and run
  `python3 -c "from importlib.metadata import entry_points; print(list(entry_points(group='vllm.platform_plugins', name='fl')))"`.
- **Wrong plugin version:** `importlib.metadata.version('vllm-plugin-fl')` is not `0.5.0`
  (or `0.3.1`). You likely installed an older wheel from a package index — reinstall from tag.
- **`vllm._C` / custom-op import error on non-NVIDIA:** platform guide may require
  `VLLM_VENDOR=cuda` native plugin build; rebuild with `VLLM_VENDOR=cuda` (do not do this on NVIDIA).
- **FlagGems build or triton errors:** confirm FlagTree replaced stock `triton`
  (`python3 -m pip show flagtree`), and do not install stock `triton` afterwards.
- **FlagCX errors:** verify `FLAGCX_ADAPTOR` canonical name and `FLAGCX_PATH`; unset
  `FLAGCX_PATH` to return to vendor default collective library (NCCL/HCCL).
- **Incorrect output or crash on specific ops:** isolate with `VLLM_FL_FLAGOS_BLACKLIST`
  (or `USE_FLAGGEMS=0` for ATen layer comparison) and run `model-verify-flagos`.

## References

- [vLLM-Plugin-FL v0.5.0 README](https://github.com/flagos-ai/vllm-plugin-FL/tree/v0.5.0)
- [Plugin dispatch environment variables](https://github.com/flagos-ai/vllm-plugin-FL/blob/v0.5.0/vllm_fl/dispatch/README.md)
- [FlagOS 2.3 GA manifest](https://github.com/flagos-ai/community/blob/main/release/2.3/release-2.3.yaml)
- [FEP-0140](https://github.com/flagos-ai/community/blob/main/fep/sig-framework/0140-vllm-multi-version-platform-compatibility.md)
