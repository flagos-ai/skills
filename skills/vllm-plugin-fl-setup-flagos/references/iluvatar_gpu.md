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

# Iluvatar GPU Notes (FlagOS 2.3 / BI-V150 on vLLM 0.32.0)

Authoritative guide:
`https://github.com/flagos-ai/vllm-plugin-FL/blob/v0.5.0/docs/usage/iluvatar.md`

## Installation Differences from NVIDIA

1. Install non-NVIDIA `empty` or vendor prebuilt vLLM `0.32.0` (never official CUDA wheel).
2. FlagTree wheel for Iluvatar on FlagOS PyPI (2.3 GA `0.8.0` line):
   `flagtree==0.8.0+iluvatar3.6` (`cp312`, `linux_x86_64`). Keep the vendor image's
   preinstalled FlagTree/Triton if already pinned.
3. Install FlagGems `v5.5.0` with `--no-deps`, then `vllm-plugin-FL` tag `v0.5.0`
   with `VLLM_VENDOR= pip install --no-build-isolation --no-deps -e .` (or
   `VLLM_VENDOR=cuda` only if the Iluvatar guide requires `vllm_fl._C`).

## FlagCX (Optional)

FlagCX v0.15.0 renamed Iluvatar build variables and adaptor names:

| Item | Old (deprecated, do not use) | Current v0.15.0 value |
|---|---|---|
| Makefile flag | `USE_ILUVATAR_COREX=1` | `USE_ILUVATAR=1` |
| Python adaptor | `iluvatar_corex` | `iluvatar` |

Install from FlagCX v0.15.0 **repository root**:

```bash
git submodule update --init --recursive
FLAGCX_ADAPTOR=iluvatar USE_ILUVATAR=1 \
  python3 -m pip install --no-build-isolation --no-deps .
```

## Runtime Variables

Always enable the plugin explicitly:

```bash
export VLLM_PLUGINS=fl
```

Timeout overrides (`VLLM_ENGINE_ITERATION_TIMEOUT_S`, `VLLM_RPC_TIMEOUT`,
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`) and `VLLM_FL_FLAGOS_WHITELIST` from older
versions are **not** general defaults on vLLM 0.32 — apply them only if the current
Iluvatar guide or a specific failure reproduction requires them. Prefer standard
`VLLM_FL_FLAGOS_BLACKLIST` for excluding a verified problematic operator, and use
`enforce_eager` per the platform guide when debugging graph issues.
