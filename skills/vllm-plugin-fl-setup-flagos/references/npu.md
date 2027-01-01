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

# Ascend NPU Notes (FlagOS 2.3 / vLLM 0.32.0)

Authoritative guide:
`https://github.com/flagos-ai/vllm-plugin-FL/blob/v0.5.0/docs/usage/ascend.md`

## 2.3 Baseline Facts

- Plugin v0.5.0 documents **Ascend 910C** as supported on vLLM `0.32.0`; specific
  model/graph combinations are bounded by the guide's validation matrix.
- Non-NVIDIA vLLM uses the **`empty` build** (`VLLM_TARGET_DEVICE=empty`) or vendor
  prebuilt vLLM package — never the official PyPI CUDA wheel.
- FlagTree on Ascend uses **Triton 3.5** (`triton_v3.5.x` line). The FlagOS 2.3 GA
  manifest entry is git tag `0.8.0+triton3.5`, and the published wheel on FlagOS PyPI
  is `flagtree==0.8.0+ascend3.5` (cp311/cp312, `linux_aarch64`).
- Install FlagTree **before** FlagGems. Do not let pip install stock `triton` or
  `triton-ascend` over FlagTree.

## FlagTree Installation (Wheel)

Use `install-stack-flagos/scripts/select_flagtree_wheel.py --vendor ascend --python <3.11|3.12> --arch aarch64`
or explicitly:

```bash
python3 -m pip uninstall -y triton triton-ascend
python3 -m pip install --no-deps "flagtree==0.8.0+ascend3.5" \
  --index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple \
  --trusted-host=resource.flagos.net
```

Verify:

```bash
python3 -c "import triton; import importlib.metadata as m; print(m.version('flagtree'), triton.__version__)"
```

Note: older plugin README sections mention `0.6.2a1+ascend3.5` for specific
branch CI setups — prefer the FlagOS 2.3 GA release line (`0.8.0`) and the exact
pins in `docs/usage/ascend.md` for the tested container image.

## FlagGems and Communication

- FlagGems tag `v5.5.0`, installed with `pip install --no-build-isolation --no-deps .`.
- Standard Ascend runs use HCCL via CANN; **do not** install FlagCX unless the platform
  guide or FlagCX collectives are explicitly required. If FlagCX is built, use
  `USE_ASCEND=1` and `FLAGCX_ADAPTOR=ascend` at FlagCX v0.15.0 repository root.
- Ascend `flagos` torch backend for FlagCX (`FLAGCX_TORCH_BACKEND=flagos`) is supported
  in FlagCX v0.15.0, but requires Torch-FL (`torch_fl`) and explicit headers/libs — follow
  vendor guide rather than enabling it by default.

## Serving and Graph Modes

```bash
export VLLM_PLUGINS=fl
export USE_FLAGGEMS=1
```

- For eager mode, pass `enforce_eager=True` (`--enforce-eager`).
- For native NPU graph capture/replay, follow `docs/usage/ascend.md` and the linked
  graph guide in `vllm-plugin-FL` at tag `v0.5.0`; the README notes `FULL_DECODE_ONLY`
  graph mode uses specific component combinations and may require `USE_FLAGGEMS=0`
  for that validated configuration — follow the guide's exact recipe, and validate
  with graph evidence (never substitute eager pass for graph acceptance).
