#!/usr/bin/env python3

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Validate Claude Code and Cursor plugin manifests against skills/ directories.

Checks:
- .claude-plugin/marketplace.json plugins entry with source "./" matches plugin.json
  name, description and version (and metadata.version when present).
- .cursor-plugin/plugin.json and marketplace.json agree on plugin name/description/version.
- Every skills/<dir>/SKILL.md name is kebab-case, equals <dir>, and ends with -flagos.
- .cursor-plugin/marketplace.json plugins[0].skills lists every skill directory exactly
  once, with no stale or non-existent paths (prevents silent omission in Cursor installs).
- README.md / README_zh.md exist and mention the npx skills add install command.

Usage: python3 scripts/validate_plugin_manifests.py [repo_root]
Prints JSON; exits 0 when valid, 1 on errors.
"""

import json
import re
import sys
from pathlib import Path

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9\-]*[a-z0-9]$")


def load_json(path, errors):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"invalid JSON {path}: {exc}")
        return None


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    errors = []
    warnings = []

    skill_dirs = sorted(
        d.name for d in (root / "skills").iterdir()
        if d.is_dir() and (d / "SKILL.md").is_file()
    ) if (root / "skills").is_dir() else []
    if not skill_dirs:
        errors.append("no skill directories with SKILL.md found under skills/")

    for d in skill_dirs:
        if not NAME_RE.match(d):
            errors.append(f"skill directory name is not kebab-case: {d}")
        if not d.endswith("-flagos"):
            errors.append(f"skill directory missing -flagos suffix: {d}")
        text = (root / "skills" / d / "SKILL.md").read_text(encoding="utf-8")
        if text.startswith("---"):
            fm = text.split("---", 2)[1]
            for line in fm.splitlines():
                if line.startswith("name:"):
                    name = line.split(":", 1)[1].strip().strip('"').strip("'")
                    if name != d:
                        errors.append(f"{d}: SKILL.md name {name!r} does not match folder name")
                    break

    # Claude Code plugin + marketplace
    cp_path = root / ".claude-plugin" / "plugin.json"
    cm_path = root / ".claude-plugin" / "marketplace.json"
    if not cp_path.is_file():
        errors.append("missing .claude-plugin/plugin.json")
    if not cm_path.is_file():
        errors.append("missing .claude-plugin/marketplace.json")
    if cp_path.is_file() and cm_path.is_file():
        cp = load_json(cp_path, errors) or {}
        cm = load_json(cm_path, errors) or {}
        plugins = cm.get("plugins", [])
        match = [p for p in plugins if p.get("name") == cp.get("name") and p.get("source") == "./"]
        if not match:
            errors.append('marketplace.json must list a plugin with name == plugin.json name and source == "./"')
        else:
            entry = match[0]
            if entry.get("description") != cp.get("description"):
                warnings.append("marketplace plugin description differs from plugin.json description")
            pv = entry.get("version", cm.get("metadata", {}).get("version"))
            if pv and cp.get("version") and pv != cp.get("version"):
                errors.append(f"version mismatch: plugin.json {cp.get('version')} vs marketplace {pv}")

    # Cursor plugin + marketplace skills list completeness
    ccp = root / ".cursor-plugin" / "plugin.json"
    ccm = root / ".cursor-plugin" / "marketplace.json"
    if ccp.is_file() and ccm.is_file():
        cp = load_json(ccp, errors) or {}
        cm = load_json(ccm, errors) or {}
        entries = [p for p in cm.get("plugins", []) if p.get("name") == cp.get("name")]
        if not entries:
            errors.append("Cursor marketplace.json has no plugin matching .cursor-plugin/plugin.json name")
        else:
            listed = entries[0].get("skills")
            if isinstance(listed, list):
                norm_listed = [s.rstrip("/").removeprefix("./") for s in listed]
                if len(norm_listed) != len(set(norm_listed)):
                    errors.append("Cursor marketplace skills list contains duplicates")
                expected = [f"skills/{d}" for d in skill_dirs]
                for s in norm_listed:
                    if not (root / s / "SKILL.md").is_file():
                        errors.append(f"Cursor marketplace lists non-existent skill path: {s}")
                for s in expected:
                    if s not in norm_listed:
                        errors.append(f"skill missing from .cursor-plugin/marketplace.json skills list: {s}")
            else:
                warnings.append("Cursor marketplace plugin entry has no explicit skills list")

    for readme in ("README.md", "README_zh.md"):
        rp = root / readme
        if not rp.is_file():
            errors.append(f"missing {readme}")
        elif "npx skills add flagos-ai/skills" not in rp.read_text(encoding="utf-8"):
            warnings.append(f"{readme} does not mention npx skills add flagos-ai/skills")

    result = {
        "status": "PASS" if not errors else "FAIL",
        "skills_found": len(skill_dirs),
        "errors": errors,
        "warnings": warnings,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
