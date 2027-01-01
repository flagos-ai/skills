# FlagOS Skills

> **English** | [中文](README_zh.md)

> AI coding skills for the FlagOS multi-chip software ecosystem.

## Install with skills.sh (Recommended)

```bash
# Install all FlagOS skills into your AI coding agents (Claude Code, Cursor, Codex, etc.)
npx skills add flagos-ai/skills --all
```

>
> **Note on `--all` and nested templates:** `skills` currently discovers 12 skills plus one nested `template-skill` inside `skill-creator-flagos`. To install only specific skills, use `npx skills add flagos-ai/skills --skill model-migrate-flagos --skill vllm-plugin-fl-setup-flagos` (repeat `--skill` per skill).

Run `npx skills add flagos-ai/skills --list` to see every available skill first. Once installed, ask your agent directly, for example: "Use FlagOS to adapt this model to Ascend" ("用 FlagOS 把这个模型适配到 Ascend").

## Why FlagOS Skills?

FlagOS is a multi-chip AI system software stack that enables models to run across diverse domestic and international AI chips (GPUs, NPUs, etc.) through unified abstractions, compiler/toolchain support, and operator libraries.

Adapting a model to a new AI chip is not just a build problem: kernel behavior, backend plugins, Triton/FlagTree compatibility, memory limits, and serving flags all vary by vendor. These skills codify field-tested, repeatable procedures so AI agents avoid common pitfalls instead of improvising from scratch.

## What's Inside (FlagOS 2.3)

### Model Enablement & Serving
- **`model-migrate-flagos`** — End-to-end multi-chip model migration and adaptation workflow. Covers model analysis, operator coverage checks, kernel/operator mapping, vLLM / SGLang plugin adaptation (`vllm-plugin-FL` v0.5.0 / vLLM 0.32.0, SGLang 0.5.18), compatibility patching, serving configuration, and accuracy/performance verification on target chips (Ascend, Hygon, MetaX, Iluvatar, T-Head, Kunlunxin, Enflame, Moore Threads, Muxi, Cambricon, NVIDIA, AMD, etc.).
- **`vllm-plugin-fl-setup-flagos`** — Install, configure, and verify the FlagOS vLLM plugin (`vllm-plugin-FL`) for multi-chip inference, including platform detection, `VLLM_PLUGINS` isolation from native backends, and common startup troubleshooting.

### Operator & Compiler Development
- **`flaggems-pr-submit-flagos`** — Submit operators or operator modifications to FlagGems following FlagOS 2.3 / FlagGems v5.5.0 contribution and CI rules.
- **`flaggems-pr-review-flagos`** — Review FlagGems operator PRs systematically (correctness, accuracy tests, performance benchmarks, anti-patterns, CI compliance).
- **`flaggems-operator-impl-flagos`** — Implement new Triton/FlagGems operators for multi-chip backends using KernelGen and FlagGems conventions.

### Environment, Verification & Performance
- **`install-stack-flagos`** — Install and validate the FlagOS 2.3 multi-chip software stack (FlagGems, FlagTree, FlagCX, vLLM plugins, Torch-FL, etc.) on a target chip environment.
- **`flagrelease-entrance-flagos`** — Entry point and orchestration for the FlagRelease model-release pipeline (container/env check → model verify → performance benchmark → model card / release artifacts).
- **`model-verify-flagos`** — Verify model inference correctness and multi-chip consistency on FlagOS (offline inference and serving modes, error classification, cross-chip comparison).
- **`perf-test-flagos`** — Run standardized model performance benchmarks across chips and generate structured reports for FlagRelease.

### Skill Authoring
- **`skill-creator-flagos`** — Create new FlagOS-compatible skills following repository conventions and validation rules.

## Repository Layout

```
skills/
  <skill-name>-flagos/
    SKILL.md              # Required: YAML frontmatter (name, description) + instructions
    scripts/              # Optional: executable helper scripts
    references/           # Optional: detailed reference docs loaded on demand
    README.md             # Recommended: human-readable overview
    LICENSE.txt           # Recommended: Apache-2.0 license
scripts/
  validate_skills.py      # Skill structure, naming, and link validator
  generate_skills_catalog.py
  update_skills_catalog.py
.claude-plugin/           # Claude Code plugin & marketplace manifests
.cursor-plugin/           # Cursor plugin manifest
.github/                  # CI workflows and labeler configuration
```

## Contributing

1. Read `AGENTS.md` and the `skill-creator-flagos` skill before creating a new skill.
2. Every skill directory and frontmatter `name` must be kebab-case and end with `-flagos`.
3. Keep descriptions under 1024 characters and include trigger scenarios (Chinese and English keywords help discovery in multi-lingual teams).
4. Run validation locally before opening a PR:

   ```bash
   python scripts/validate_skills.py
   python scripts/validate_plugin_manifests.py
   ```

5. For new skills, add label rules to `.github/labeler.yml` and update the `skills` path list in `.cursor-plugin/marketplace.json` if needed.

## License

Apache License 2.0. See individual skill `LICENSE.txt` files and repository license files for details.
