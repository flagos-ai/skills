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

# Vendor Mappings for FlagOS 2.3 (FlagTree 0.8.0 + FlagCX v0.15.0)

All FlagCX values below are taken from `FlagCX@v0.15.0` `Makefile`,
`plugin/torch/_build_config.py` and `docs/getting_started.md`. FlagTree wheel
suffixes are verified against the `flagtree` simple index on FlagOS PyPI.

## Vendor / FlagTree / FlagCX Mapping Table

| Canonical skill vendor | Common aliases | FlagTree wheel local part (`0.8.0+...`) | FlagTree Triton | FlagCX make flag | FlagCX `FLAGCX_ADAPTOR` | Plugin `docs/usage/` guide |
|---|---|---|---|---|---|---|
| `nvidia` | `cuda` | *(base wheel, no suffix)* | 3.6 | `USE_NVIDIA=1` | `nvidia` | `nvidia.md` |
| `ascend` | `npu` | `ascend3.5` | 3.5 | `USE_ASCEND=1` | `ascend` | `ascend.md` |
| `iluvatar` | — | `iluvatar3.6` | 3.6 | `USE_ILUVATAR=1` | `iluvatar` | `iluvatar.md` |
| `metax` | — | `metax3.6` | 3.6 | `USE_METAX=1` | `metax` | `metax.md` |
| `mthreads` | `musa` | `mthreads3.6` | 3.6 | `USE_MUSA=1` | `musa` | `musa.md` |
| `hcu` | `hygon`, `du` | `hcu3.6` | 3.6 | `USE_DU=1` | `du` | `hygon.md` |
| `enflame` | `gcu` | `enflame3.6` | 3.6 | `USE_ENFLAME=1` | `enflame` | `enflame.md` |
| `kunlunxin` | `xpu`, `klx` | `xpu3.6` | 3.6 | `USE_KUNLUNXIN=1` | `klx` | `kunlunxin.md` |
| `ppu` | `thead`, `t-head` | `ppu3.6` | 3.6 | `USE_PPU=1` | `ppu` | `thead.md` |
| `tsingmicro` | `tsm` | `tsingmicro3.6` (or `tsingmicro3.7` on cp312) | 3.6 / 3.7 | `USE_TSM=1` | `tsm` | `tsingmicro.md` (eager only) |
| `amd` | `rocm` | `amd3.6` | 3.6 | `USE_AMD=1` | `amd` | `amd.md` |
| `sunrise` | — | `sunrise3.6` | 3.6 | `USE_SUNRISE=1` | `sunrise` | `sunrise.md` |
| `evas` | — | `evas3.6` | 3.6 | *(build via vendor guide; not in FlagCX v0.15.0 Makefile)* | *(not a FlagCX adaptor in v0.15.0)* | `evas.md` |
| `cambricon` | — | *(vendor Triton `+mlu...`, not flagtree 0.8.0 GA tag)* | 3.2 / 3.4 vendor | `USE_CAMBRICON=1` | `cambricon` | Not in plugin v0.5.0 matrix |

### Deprecated Spellings (Do Not Use in New Instructions)

FlagCX v0.15.0 keeps these only as deprecated aliases with warnings:

- `USE_ILUVATAR_COREX` → use `USE_ILUVATAR` instead.
- `FLAGCX_ADAPTOR=iluvatar_corex` → use `iluvatar` instead.
- `hcu` is a **FlagTree wheel suffix**; for FlagCX use `du`, not `hcu`.

## FlagCX Install Notes (v0.15.0)

- Pythonic install (recommended, Option A from `docs/getting_started.md`): run
  `FLAGCX_ADAPTOR=<adaptor> python3 -m pip install --no-build-isolation --no-deps .`
  from the **repository root** after `git submodule update --init --recursive`.
  Root `setup.py` invokes the Makefile and builds the Python extension.
- Pure C++ build (Option B): `make <USE_XXX>=1 -j$(nproc)` produces
  `build/lib/libflagcx.so`; set `FLAGCX_PATH` to the checkout root at runtime only
  when FlagCX is used.
- Optional `FLAGCX_TORCH_BACKEND=flagos` (Torch-FL backend instead of vendor torch
  binding) is supported **only** for adaptors `ascend`, `enflame`, `tsm`.
  Default is `FLAGCX_TORCH_BACKEND=vendor`.
- Bitcode for TLE device APIs is opt-in via `FLAGCX_BITCODE_ARCH` (e.g. `sm_90` for
  NVIDIA Hopper, `Ascend910_9382` for Ascend, `xpu3` for Kunlunxin). Do not enable it
  in generic inference installs.

## Source Repositories and Tags (FlagOS 2.3 GA)

| Package | Git repository | Tag / branch | Pip distribution |
|---|---|---|---|
| vLLM (0.32 main) | `vllm-project/vllm` | `v0.32.0` (or official CUDA wheel) | `vllm` |
| vLLM (0.24 secondary) | `vllm-project/vllm` | `v0.24.0` | `vllm` |
| FlagTree | `flagos-ai/FlagTree` | `0.8.0+triton3.6` (`+triton3.5`, `+triton3.7`) | `flagtree` (wheel `0.8.0...`) |
| FlagGems | `flagos-ai/FlagGems` | `v5.5.0` | `flag_gems` (`5.5.0`) |
| FlagGems-vllm | `flagos-ai/FlagGems-vllm` | `v0.3.0` | see repo docs |
| FlagCX | `flagos-ai/FlagCX` | `v0.15.0` | `flagcx` |
| vllm-plugin-FL (0.32) | `flagos-ai/vllm-plugin-FL` | `v0.5.0` | `vllm-plugin-fl` (`vllm_fl`) |
| vllm-plugin-FL (0.24) | `flagos-ai/vllm-plugin-FL` | `v0.3.1` | `vllm-plugin-fl` (`vllm_fl`) |

## Gate Logic

- **Gate (must pass):** vLLM import + base version match, `vllm_fl` import +
  `fl` entry points in both `vllm.platform_plugins` and `vllm.general_plugins` +
  plugin version match.
- **Core stack for `PASS`:** gate + `flag_gems` + FlagTree (`triton` import backed by
  installed `flagtree` dist) — plus FlagCX only when `--require-flagcx` is set.
- **PARTIAL:** gate passes but FlagTree or FlagGems (or explicitly required FlagCX) fails.
