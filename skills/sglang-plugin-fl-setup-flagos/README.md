# sglang-plugin-fl-setup-flagos

Agent skill for installing, configuring and verifying **sglang-plugin-FL** on
**FlagOS 2.3** (`SGLang 0.5.18` + `sglang-plugin-FL v0.4.0`).

## Why This Skill Exists

FlagOS 2.3 GA ships SGLang 0.5.18 with `sglang-plugin-FL` `v0.4.0` (FEP-0141, 10 vendor
backends), but the central `flagos-ai/skills` repository previously only had vLLM
deployment skills. This skill fills the SGLang deployment and verification gap.

## Highlights

- Accurate SGLang 0.5.18 plugin loading semantics from source (`SGLANG_PLUGINS`
  allowlist vs `SGLANG_PLATFORM` platform plugin and dist exclusion).
- Covers both standard NVIDIA CUDA and non-NVIDIA `srt_empty` modes, with `--no-deps`
  rules to protect vendor PyTorch and FlagGems versions.
- Explicit `ATTENTION_BACKEND` guidance and `--disable-piecewise-cuda-graph` known-issue handling.
- Dispatch log / ATen replacement log inspection and a 4-step precision bisection order.
- Bundled `scripts/validate_sglang_plugin.py` (JSON report + env var consistency checks).

## Files

- `SKILL.md` — workflow, environment reference, examples and troubleshooting
- `scripts/validate_sglang_plugin.py` — read-only installation and env validator

## Validation

From the repository root:

```bash
python3 scripts/validate_skills.py skills/sglang-plugin-fl-setup-flagos
python3 skills/sglang-plugin-fl-setup-flagos/scripts/validate_sglang_plugin.py
```
