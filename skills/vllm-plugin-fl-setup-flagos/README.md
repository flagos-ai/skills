# vllm-plugin-fl-setup-flagos: vLLM-Plugin-FL Setup Skill

[中文版](README_zh.md)

`vllm-plugin-fl-setup-flagos` sets up **vllm-plugin-FL** on FlagOS **2.3** release
versions across multiple accelerator backends.

## FlagOS 2.3 Baseline

- **Main line:** vLLM `0.32.0` + `vllm-plugin-FL` tag `v0.5.0`
- **Secondary line:** vLLM `0.24.0` + `vllm-plugin-FL` tag `v0.3.1`
- **Operators / compiler / comm:** FlagGems `v5.5.0`, FlagTree `0.8.0` (`+triton3.5` on
  Ascend, `+triton3.6` for most others), optional FlagCX `v0.15.0`, and
  FlagGems-vllm `v0.3.0` for explicit fused operators on vLLM 0.32.

## What Changed from Earlier Skill Versions

- Replaced the vLLM `0.13.0` pin with the FlagOS 2.3 dual-line release baseline.
- Plugin install uses `--no-deps` and no longer runs `pip install -r requirements.txt`
  (which does not exist at `v0.5.0`).
- FlagTree references moved from `0.4.x` to verified `0.8.0` wheels on FlagOS PyPI.
- FlagCX moved to `v0.15.0` root-level `pip install` with canonical adaptors
  (`iluvatar` instead of deprecated `iluvatar_corex`, `du` for Hygon, etc.).
- Added pointers to all platform guides in `vllm-plugin-FL/docs/usage/` and
  documented `VLLM_PLUGINS=""` (native baseline) vs `VLLM_PLUGINS=fl` semantics.

## Files

- `SKILL.md` — main installation, configuration and verification workflow
- `references/npu.md` — Ascend 2.3 notes
- `references/iluvatar_gpu.md` — Iluvatar 2.3 notes
- `references/mthreads_gpu.md` — Moore Threads (MUSA) 2.3 notes

## Validation

From the repository root:

```bash
python3 scripts/validate_skills.py skills/vllm-plugin-fl-setup-flagos
```

Actual model startup and graph-mode coverage depend on the chip, model and vendor
image; always cross-check the matching `docs/usage/<vendor>.md` guide at tag `v0.5.0`.
