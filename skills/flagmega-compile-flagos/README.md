# flagmega-compile-flagos

FlagOS 2.3 GA skill for compiling, verifying and running models with **FlagMega `v0.1.0`**
on the FlagTree 0.8.0 TLE stack.

- `SKILL.md` — GA pins, FlagTree-first installation, compile → artifact verify → run
  loop, stop/edit/resume, handoff to upstream `flagmega-developer`, and FEP-0163 open items.
- `scripts/check_flagmega_env.py` — stdlib environment check (Python `<3.13`, FlagTree/triton,
  `flagmega` dist version, GA CLI subcommands) plus `--cli-smoke` no-GPU IR verify/inspect test.
- `references/acceptance-and-guardrails.md` — exact GA CLI flags, commit pins and JSON/exit contracts.

```bash
python3 scripts/check_flagmega_env.py --cli-smoke
python3 scripts/validate_skills.py skills/flagmega-compile-flagos   # from skills repo root
```
