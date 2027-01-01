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

# Moore Threads (MUSA) Notes (FlagOS 2.3 / MUSA S5000 on vLLM 0.32.0)

Authoritative guide:
`https://github.com/flagos-ai/vllm-plugin-FL/blob/v0.5.0/docs/usage/musa.md`

## Installation Notes

1. Keep the vendor image's PyTorch (`torch_musa`), MUSA SDK and MCCL/mudnn versions.
2. Install non-NVIDIA `empty` or vendor vLLM `0.32.0`.
3. FlagTree on Moore Threads uses suffix `mthreads3.6` on FlagOS PyPI:
   `flagtree==0.8.0+mthreads3.6` (`cp310`, `linux_x86_64` in the published GA index).
   Match container Python and CPU architecture before installing.
4. Install FlagGems `v5.5.0` (`--no-deps`) and plugin tag `v0.5.0` with
   `VLLM_VENDOR= pip install --no-build-isolation --no-deps -e .`.
   Plugin `__init__` handles MUSA accelerator compatibility shims at platform
   registration time.

## FlagCX (Optional)

In FlagCX v0.15.0, Moore Threads uses:

- Make flag: `USE_MUSA=1`
- `FLAGCX_ADAPTOR=musa` (not `mthreads`)

Install from repository root:
`FLAGCX_ADAPTOR=musa USE_MUSA=1 python3 -m pip install --no-build-isolation --no-deps .`

## Runtime Environment

```bash
export VLLM_PLUGINS=fl
export USE_FLAGGEMS=1
```

The plugin README on v0.32 states MUSA preserves upstream runner selection through
the torch.cuda -> torch.musa shim. Do not hardcode `block_size=64` or `TORCH_SDPA`
overrides from older releases unless the MUSA guide at tag `v0.5.0` specifies them.
Set `FLAGCX_PATH` only when FlagCX collectives are intended; otherwise leave it unset
so vendor communication defaults apply.
