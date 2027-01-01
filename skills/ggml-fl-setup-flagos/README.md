# ggml-fl-setup-flagos

FlagOS 2.3 skill for **ggml-fl `v0.1.0`** (`ggml-flagos`) — the out-of-tree ggml backend
for unmodified `llama.cpp` loaded through `GGML_BACKEND_PATH`.

- `SKILL.md` — GA tag vs post-tag FEP naming reconciliation (`libggml-flagos.so`,
  llama.cpp `b13186`), host-test CMake build, SpacemiT K3 SPERT 0.7.2 / GCC 15 build,
  FEP-0084 PPL/KLD/disconnect acceptance gates, WIP Iluvatar scope, lossy weight repack
  gotchas, and runtime debug switches.
- `scripts/check_ggml_fl_backend.py` — `ldd` link-hygiene check (core links zero vendor
  SDKs), sibling provider discovery, `llama-bench --list-devices` check, optional `test-backend-ops` smoke.

```bash
python3 scripts/check_ggml_fl_backend.py --build-dir build-host --expect-device 'FlagOS:SpacemiT:0' --test-op ADD
```
