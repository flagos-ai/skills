---
name: ggml-fl-setup-flagos
description: >
  Build, load and validate ggml-fl (ggml-flagos) v0.1.0 on FlagOS 2.3 as an out-of-tree
  llama.cpp ggml backend via GGML_BACKEND_PATH. Covers host-test builds, SpacemiT K3
  (riscv64, SPERT 0.7.2, GCC 15 IME2) builds and FEP-0084 accuracy/serving acceptance
  gates, WIP Iluvatar BI-V150 boundaries and link-hygiene checks. Trigger phrases:
  llama.cpp 国产芯片后端, 端侧大模型推理适配, 进迭时空 K3 推理, SpacemiT K3 llama.cpp, edge LLM inference
  backend, GGML_BACKEND_PATH.
user-invokable: true
metadata:
  version: "2.3.0"
  category: "Multi-Chip Backend Onboarding"
  sub_category: "Edge & llama.cpp Backend"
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

# ggml-fl Out-of-Tree llama.cpp Backend (FlagOS 2.3)

`ggml-fl` (repository URL `https://github.com/flagos-ai/ggml-fl`, redirects to/from
`ggml-flagos`, CMake project name `ggml-flagos`) provides a **shared L0 runtime core
backend (`libggml-flagos.so`)** plus isolated `dlopen` vendor provider plugins
(`libflagos-provider-<vendor>.so`) for **unmodified upstream `llama.cpp`**. Stock
`llama.cpp` binaries load it via `GGML_BACKEND_PATH` with zero patches to `llama.cpp`.

## GA Pin vs FEP Text — Resolve This Before Building

At FlagOS 2.3 GA (`release/2.3/release-2.3.yaml`):

| Source | What it says | How to use it |
|---|---|---|
| GA manifest (`release-2.3.yaml`) | `ggml-fl` tag **`v0.1.0`**, target commit `93045a26b7a7564917ee95d22ef26019d30b7296` | **Authoritative checkout for GA 2.3 skills.** |
| `ggml-fl@v0.1.0` `CMakeLists.txt` and README | Pins llama.cpp release **`b13186`** (`FLAGOS_LLAMA_UI_VERSION "b13186"`, submodule commit `d3178706c44cca43ac5f4c37b60715f9aa254938`); outputs **`libggml-flagos.so`** and `libflagos-provider-*.so` | Use these exact file names and submodule pin. |
| FEP-0084 prose (`fep/sig-edge/0084-llama_cpp_integration_poc.md`) | Mentions `libggml-fl.so`, llama.cpp `v1.2.0 (b13368)` and build revision `097c826` | Describes post-tag `main` updates (Dec 24 rename to `ggml-fl` + llama.cpp `v1.2.0` pin). Do NOT mix `097c826` build dirs or `libggml-fl.so` expectations into a `v0.1.0` build. |

Other GA manifest / FEP-0084 rules:
- FEP-0084 status `Implemented`, owners **`@badle0`, `@kevinzs2048`**, SIG `sig-edge`.
- **Packaging:** native shared libraries loaded by `llama.cpp` — **no Python wheel is shipped**.
  `llama.cpp` submodule must be initialized (`git clone --recurse-submodules` or
  `git submodule update --init`), or pass `-DFLAGOS_LLAMA_CPP_DIR=/path/to/llama.cpp` (must be `b13186`).
- **Container deployment:** host supplies K3 driver, SPERT and TCM libraries, and GGUF model.

## Hardware Scope and Acceptance Reality (Read Carefully)

1. **FlagOS 2.3 hardware testing covered cloud SpacemiT K3 ONLY.**
   - The Iluvatar BI-V150 CoreX provider is **WIP**: on 2.3 it was checked on the host with
     a `PROT_NONE` mock CoreX driver that catches host dereferences of device memory.
     BI-V150 hardware was **outside** the 2.3 round.
   - Any BI-V150 throughput numbers in README (historical runs with CoreX 4.5.0,
     `flag_gems==5.3.5`, etc.) are historical hardware measurements, **not** 2.3 GA acceptance.
2. **FEP-0084 Non-Goals (outside 2.3 scope):** multi-user capacity, Qwen4 workloads
   (note Qwen4 model classes appear in experimental README tables — FEP non-goal governs
   release scope), and BI-V150 hardware qualification. Do not report these as 2.3 qualified.
3. K3 acceptance environments: independent QA ran `v0.1.0rc` at `906bf64` with SPERT 0.7.2
   and llama.cpp `b13186` — 37 cases passed (3 passed on rerun after a streaming slot-check
   test-harness correction; no product code changed). The 37-case result applies to that RC,
   not automatically to arbitrary post-tag commits.

## Architecture Invariant: Zero Vendor SDKs in the Core

`libggml-flagos.so` must NOT link vendor SDK/driver libraries. Vendor runtimes
(`libspert` on K3, CoreX `libcuda.so` on Iluvatar — Iluvatar provider links `libcuda.so`
only, zero `libcublas`/`libcudart`) live strictly behind the C11 `dlopen` provider ABI
(ABI v4 for SpacemiT). Use this skill's script to check `ldd` link hygiene, sibling
provider discovery and stock `llama-bench --list-devices` device visibility.

```bash
python3 scripts/check_ggml_fl_backend.py --build-dir build-host
# With an explicit device assertion and operator smoke:
python3 scripts/check_ggml_fl_backend.py \
  --build-dir build-host --expect-device 'FlagOS:SpacemiT:0' --test-op ADD
```

## Step 1: Host-Test Build (No Accelerator Needed — Linux or macOS)

Proves core, `dlopen` loader, op dispatch and mock/simulated providers end to end:

```bash
git clone --recurse-submodules --branch v0.1.0 https://github.com/flagos-ai/ggml-fl.git
cd ggml-fl

cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release \
  -DGGML_FLAGOS_SPACEMIT=ON  -DFLAGOS_SPACEMIT_HOST_TEST_DEVICE=ON \
  -DGGML_FLAGOS_ILUVATAR=ON  -DFLAGOS_ILUVATAR_HOST_TEST_DEVICE=ON
cmake --build build-host -j --target \
  ggml-flagos flagos-checks test-backend-ops llama-bench

# macOS only: add -DGGML_METAL=OFF -DGGML_BLAS=OFF to isolate simulated FlagOS devices.
(cd build-host && ctest -L flagos --no-tests=error --output-on-failure)

GGML_BACKEND_PATH="$PWD/build-host/bin/libggml-flagos.so" \
  ./build-host/bin/llama-bench --list-devices

GGML_BACKEND_PATH="$PWD/build-host/bin/libggml-flagos.so" \
  ./build-host/bin/test-backend-ops test -b FlagOS:SpacemiT:0 -o ADD
```

The backend locates sibling `libflagos-provider-*.{so,dylib}` plugins automatically
beside itself (`GGML_FLAGOS_PROVIDER_PATH` overrides globally;
`GGML_FLAGOS_SPACEMIT_PROVIDER_PATH` / `GGML_FLAGOS_ILUVATAR_PROVIDER_PATH` per provider).

## Step 2: Build and Run on SpacemiT K3 (`riscv64`)

### Requirements

- GCC **>= 15** with SpacemiT IME2 instructions:
  `-march=rv64gcv_zfh_zvfh_zba_zicbop_xsmtvdotii` (set the toolchain/CFLAGS as in `TESTING.md`
  section 2 using SHA-only checkout path for reproducibility).
- **SpacemiT `spine-runtime` 0.7.2** (`libspert`) for FlagOS 2.3 (earlier tests used `0.6.3` —
  record which version you used). Default path assumed `$HOME/spine-runtime.riscv64.0.7.2`;
  override with `-DFLAGOS_SPACEMIT_SPERT_DIR=<prefix>` (e.g. `/usr/local`).
- **Conflict prohibition:** never combine `GGML_FLAGOS_SPACEMIT=ON` with
  `GGML_CPU_RISCV64_SPACEMIT=ON` in the same build — both claim K3 TCM resources.
- Use SHA-only checkout path from `TESTING.md` section 2 when reproducing formal acceptance
  (avoid shallow branch drift in submodules; AppArmor exception may be needed for some
  container prototypes per FEP validation notes — report host policy requirements explicitly).

### Build

```bash
cmake -S . -B build-spacemit -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_FLAGOS_SPACEMIT=ON -DGGML_FLAGOS_ILUVATAR=OFF \
  -DFLAGOS_SPACEMIT_SPERT_DIR="$HOME/spine-runtime.riscv64.0.7.2"
cmake --build build-spacemit --target \
  ggml-flagos flagos-provider-spacemit \
  flagos-checks \
  test-backend-ops llama-bench llama-completion llama-perplexity llama-server
```

### Quick Smoke

```bash
export GGML_BACKEND_PATH="$PWD/build-spacemit/bin/libggml-flagos.so"
bin=./build-spacemit/bin

"$bin/llama-bench" --list-devices            # expect FlagOS:SpacemiT:0
python3 ggml-flagos/providers/spacemit/tools/spacemit_check.py \
  --build-dir build-spacemit --quick

# CPU fallback sanity (K3 disabled via env; should still generate via CPU):
FLAGOS_SPACEMIT_DISABLE=1 "$bin/llama-completion" \
  -m /path/to/Qwen3-4B-Q4_0.gguf -t 8 -no-cnv -p "The capital of France is" -n 8 -lv 4
```

## Step 3: FEP-0084 Formal Acceptance Gates (SpacemiT K3)

1. **Device discovery and CPU fallback:** `FlagOS:SpacemiT:0` in device list; all `--quick`
   checks pass; with `FLAGOS_SPACEMIT_DISABLE=1`, generation succeeds on CPU (verify log).
2. **Model accuracy vs same-board CPU** (`Qwen3-4B Q4_0` and `Qwen3.6-35B-A3B UD-Q4_K_M`):

```bash
python3 ggml-flagos/providers/spacemit/tools/spacemit_check.py \
  --build-dir build-spacemit --model /path/to/Qwen3-4B-Q4_0.gguf \
  --ppl-text /path/to/corpus --fast-ppl
# For 35B MoE, the FEP acceptance command adds --lazy-mmap --skip-cache --skip-server
```

   - Require a passing `ACCEPTANCE` summary and verify layer / KV cache placement on K3.
   - **Perplexity increase vs CPU:** flag warning above **+2%**, fail above **+5%**.
     (GA 4-chunk `Q4_K_M` run had a +2.82% PPL warning — a warning, not a pass to hide; report it.)
   - **Mean KL divergence:** record above 0.01, fail above **0.05**.
   - Report PP128 and TG32 throughput **separately** on backend and CPU (`llama-bench`
     matched settings: same threads `-t 8`, Flash Attention settings, microbatch,
     `-lm none` for 4B / lazy mmap for 35B as specified).
   - Known 2.3 K3 limits from README: 4B `c=4` slots were functional only (concurrent
     throughput unmeasured); 35B acceptance runs skipped cache/server checks and single-slot
     35B measurements only covered two short requests at d0 (no prompt-length sweep or
     concurrent throughput). At 4096 cached tokens + 110 new tokens, both 4B variants
     exceeded the 1 s first-data target (~1.30–1.42 s TTFT medians). Report these caveats.
3. **Single-slot recovery after client disconnect:**

```bash
out=$(mktemp -d "$PWD/build-spacemit/cancel-XXXXXXXX")
python3 ggml-flagos/providers/spacemit/tools/spacemit_ttft.py \
  --build-dir build-spacemit --model /path/to/Qwen3-4B-Q4_0.gguf \
  --out-dir "$out" --ime-build "$out/no-ime" --cases cancel --quick
```

   In `$out/ttft.jsonl` require `error=null` and `finished_before_close=false` for each
   disconnect, then HTTP 200 and `as_asked=true` for each follow-up request.

## Step 4: Weight-Repack Accuracy Gotchas on K3 (Not All Repacking Is Lossless!)

FlagOS 2.3 K3 defaults repack weights at load time for IME2 kernels — several are **lossy**:

- `Q4_K` 3-D MoE experts: lossless `q4_k_native_32x256` (`FLAGOS_SPACEMIT_Q4_K_LAYOUT=native`
  default). `Q4_K` **2-D dense weights use lossy `Q41Block<32,32,2>`** by default
  (`FLAGOS_SPACEMIT_DENSE_Q4_K` default `f16` route).
- `Q4_1`: lossless for 2-D when `N%32==0, K%32==0` and 3-D when `K%256==0`, otherwise
  can fall back to lossy `q4_1_q8_0_32x32` (or legacy `q8` route).
- `Q5_K` uses lossy integer zero-point conversion by default.
- **`F32` 2-D MoE router weights (`*ffn_gate_inp*.weight` excluding `shexp`) are quantized
  to `Q8_0` at load by default** (lossy!). Set `FLAGOS_SPACEMIT_ROUTER=f32` to keep plain F32
  when isolating accuracy/PPL regressions.

When PPL/KLD gates regress, isolate quantization/layout variables (`FLAGOS_SPACEMIT_ROUTER=f32`,
`FLAGOS_SPACEMIT_Q4_K_LAYOUT=q41` vs `native`, `GGML_FLAGOS_KERNEL_VARIANTS=0` portable scalar
reference kernels, `GGML_FLAGOS_DISABLE_OPS=FLASH_ATTN_EXT` to leave ops on CPU, and
`GGML_FLAGOS_SYNC_LAUNCH=1` synchronous single-step debugging).

## Step 5: Iluvatar BI-V150 Provider (WIP — Label Clearly)

CoreX SDK default `/usr/local/corex` (README tested 4.5.0; override `-DFLAGOS_ILUVATAR_COREX_DIR`).
Plugin links `libcuda.so` only. Requires an AOT FlagGems (`_iluvatar`) + optional FlagGems-vllm
`.cubin` bundle compiled offline via FlagTree `triton.compile` (`compile_kernels.py` — note
README's Iluvatar AOT environment example lists historical `flag_gems==5.4.0` /
`flagtree==0.7.1a1+iluvatar3.6` runtime pins from CoreX 4.5.0 containers, whereas FlagOS 2.3 GA
FlagGems is `v5.5.0`; record exact `flag_gems` and FlagTree versions and re-run `--verify`
of the kernel bundle when compiling on GA stack). Run with `GGML_FLAGOS_KERNEL_DIR` pointing
to the bundle root (`manifest.json` `schema_version: 2`) and `--expect-device FlagOS:Iluvatar:0`
only on real hardware tests you performed. Note `GGML_FLAGOS_OP_STATS` enables per-step
`cuEvent` timing on Iluvatar which **disables CoreX graph capture** — do not measure graph
replay performance with `GGML_FLAGOS_OP_STATS=1`.

## Install and Debug Switches

```bash
# Install only FlagOS backend libs + sibling provider plugins + public headers:
cmake --install build-spacemit/ggml-flagos --prefix /opt/ggml-fl
# Or install llama.cpp and ggml-flagos together (configure with -DLLAMA_TESTS_INSTALL=OFF first):
cmake --install build-spacemit --prefix /opt/ggml-fl
```

| Variable | Use for debugging |
|---|---|
| `GGML_FLAGOS_DISABLE_OPS=OP1,OP2` | Refuse named ops (e.g. `FLASH_ATTN_EXT`) so `ggml_backend_sched` keeps them on `ggml-cpu`. |
| `GGML_FLAGOS_TRACE_LAUNCH=1` | Log each dispatched step and launch status (attach to issue reports). |
| `GGML_FLAGOS_SYNC_LAUNCH=1` | Synchronize every step to isolate async/race failures. |
| `GGML_FLAGOS_STATS=1` (or path) | Per-graph JSON counters (`graph_captures`, `graph_replays`) at exit. |
| `FLAGOS_SPACEMIT_DISABLE=1` / `FLAGOS_ILUVATAR_DISABLE=1` | Disable provider at probe time for A/B isolation. |
| `GGML_FLAGOS_PLAN=none` | Disable 1-slot compiled graph plan caching (`uid-trust` default). |

## Example

Run the host-test build from Step 1, then this skill's checker:

```bash
python3 scripts/check_ggml_fl_backend.py \
  --lib build-host/bin/libggml-flagos.so \
  --binary build-host/bin/llama-bench \
  --expect-device 'FlagOS:SpacemiT:0'
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `libggml-flagos.so` missing or named `libggml-fl.so` expected | Checkout tag `v0.1.0` outputs `libggml-flagos.so`; FEP prose `libggml-fl.so` is post-tag `main`. |
| `llama-bench --list-devices` shows no `FlagOS:*` device | Check `GGML_BACKEND_PATH` absolute path, sibling `libflagos-provider-*.so` next to core `.so`, or provider disabled by `*_DISABLE=1`. |
| Core `ldd` shows `libcuda` / `libspert` | Architecture violation: core must link zero vendor SDKs. Rebuild clean from GA tag; do not link provider sources into core. |
| K3 build uses wrong runtime / TCM conflict | Check `GGML_CPU_RISCV64_SPACEMIT` is OFF, SPERT is 0.7.2, GCC >= 15 with IME2 flag. |
| PPL > 5% or KLD > 0.05 fail | Check lossy router Q8_0 repack (`FLAGOS_SPACEMIT_ROUTER=f32`), disable suspect ops via `GGML_FLAGOS_DISABLE_OPS` and compare with `GGML_FLAGOS_KERNEL_VARIANTS=0`. |
