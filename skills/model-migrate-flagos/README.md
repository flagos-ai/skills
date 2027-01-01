# model-migrate-flagos

`model-migrate-flagos` enables and verifies models on **vllm-plugin-FL** for **FlagOS 2.3**.

## Target Baselines

- **Main line (default):** vLLM `0.32.0` + `vllm-plugin-FL` tag `v0.5.0`
- **Secondary line (explicit request):** vLLM `0.24.0` + `vllm-plugin-FL` tag `v0.3.1`

## What Changed from the 0.13.0 Skill

Earlier versions locked onto vLLM `0.13.0`, copied upstream model files into `vllm_fl/models/`
and applied a fixed 0.13.0 patch catalog. In FlagOS 2.3 (`vllm-plugin-FL v0.5.0`):
- Native vLLM 0.32.0 / Transformers 5 models are **not duplicated** in the plugin — this skill
  follows an **upstream-native-first** Track A (dispatch / operator / vendor-hook adaptation)
  and reserves Track B minimal subclasses for genuine FL model overrides.
- Native baseline is isolated with `VLLM_PLUGINS=""` (plugin side `VLLM_PLUGINS=fl`). Previously
  `serve.sh` hardcoded `VLLM_FL_PREFER_ENABLED=false` on the local side, comparing native vs native.
- Removed unsafe automatic `nvidia-smi ... | xargs kill -9` GPU-clearing instructions.
- Upstream reference is cloned at the exact release tag (`v0.32.0` / `v0.24.0`), not floating master.
- Benchmarking uses `vllm bench serve` (FEP-0140 pattern) on a self-cleaning temporary server;
  `validate_migration.py` works against the target vLLM (`--expected-vllm`).

The old P1–P13 0.13.0 patch catalog is kept in `references/compatibility-patches.md` **only as a
clearly marked historical archive** for legacy maintenance.

## Directory Contents

- `SKILL.md` — entry workflow, track decision table and troubleshooting
- `references/procedure.md` — 11-step enablement and verification procedure
- `references/operational-rules.md` — GPU safety, isolation and debugging rules
- `references/compatibility-patches.md` — 2.3 notes + archived 0.13.0 patch catalog
- `scripts/` — `validate_migration.py`, `serve.sh`, `benchmark.sh`, `request.sh`,
  `e2e_eval.py`, `e2e_remote_serve.sh`, config and prompt templates

## Validation

```bash
python3 scripts/validate_skills.py skills/model-migrate-flagos
bash -n skills/model-migrate-flagos/scripts/*.sh
python3 skills/model-migrate-flagos/scripts/validate_migration.py --help
```

Live model enablement still requires matching accelerator hardware, vendor runtime and weights;
bind reported results to image digest, component tags and platform guide pins.
