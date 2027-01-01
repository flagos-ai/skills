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


"""Deterministic post-migration checks for vllm-plugin-FL on FlagOS 2.3.

Usage:
    python3 validate_migration.py <plugin_folder> <model_file> [config_file] [init_file]
        [--expected-vllm 0.32.0] [--legacy-013]

Positional arguments are backward compatible. Checks syntax, local relative
imports, vllm_fl module references, model registration across vllm_fl sources,
and config bridge basics. Does not flag modern vLLM APIs as "0.13.0-missing"
unless --legacy-0.13 is explicitly passed.

Exit codes: 0 = no issues, 1 = issues found, 2 = usage error.
"""

import argparse
import ast
import importlib.util
import sys
from pathlib import Path

LEGACY_013_MISSING_APIS = [
    "_mark_tower_model",
    "_mark_language_model",
    "MambaStateCopyFunc",
    "MambaStateCopyFuncCalculator",
    "get_mamba_state_copy_func",
]


def check_syntax(filepath):
    try:
        return ast.parse(Path(filepath).read_text(encoding="utf-8"), filename=str(filepath)), []
    except SyntaxError as e:
        return None, [f"[SYNTAX] {filepath}:{e.lineno}: {e.msg}"]


def check_imports(tree, filepath, warnings):
    issues = []
    base_dir = Path(filepath).resolve().parent
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level and node.level > 0:
            if node.module:
                mod_path = base_dir / node.module.replace(".", "/")
                found = (mod_path.with_suffix(".py")).is_file() or (mod_path / "__init__.py").is_file()
                if not found:
                    # Non-__init__ relative imports from other modules in vllm_fl
                    issues.append(
                        f"[IMPORT] Unresolved relative module '{node.module}' at {filepath}:{node.lineno} "
                        f"(expected {mod_path})"
                    )
            else:
                for alias in node.names:
                    mod_path = base_dir / alias.name
                    if not (mod_path.with_suffix(".py").is_file() or (mod_path / "__init__.py").is_file()):
                        warnings.append(
                            f"[IMPORT] Relative 'from . import {alias.name}' at line {node.lineno} has no local module "
                            "(verify it refers to a package symbol or attribute)"
                        )
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("vllm_fl."):
            try:
                spec = importlib.util.find_spec(node.module)
                if spec is None:
                    issues.append(f"[IMPORT] Module not found: {node.module} (line {node.lineno})")
            except Exception as e:
                warnings.append(f"[IMPORT] Could not resolve spec for {node.module}: {e}")
    return issues


def check_config(config_file):
    issues = []
    tree, errs = check_syntax(config_file)
    issues.extend(errs)
    if tree is not None:
        text = Path(config_file).read_text(encoding="utf-8")
        if "model_type" not in text:
            issues.append(f"[CONFIG] No 'model_type' defined in {config_file}")
        if "PretrainedConfig" not in text:
            issues.append(f"[CONFIG] Config does not subclass PretrainedConfig in {config_file}")
    return issues


def check_registration(plugin_root, model_file, model_tree):
    issues = []
    warnings = []
    defined_classes = [n.name for n in model_tree.body if isinstance(n, ast.ClassDef)]
    model_stem = Path(model_file).stem

    all_src = []
    model_abs = Path(model_file).resolve()
    for py in (plugin_root / "vllm_fl").rglob("*.py"):
        if py.resolve() == model_abs:
            continue
        try:
            all_src.append(py.read_text(encoding="utf-8"))
        except OSError:
            continue
    joined = "\n".join(all_src)

    referenced_classes = [c for c in defined_classes if c in joined]
    if defined_classes and not referenced_classes and model_stem not in joined:
        issues.append(
            f"[REGISTER] Model module '{model_stem}' / classes {defined_classes} are not referenced anywhere "
            "under vllm_fl/ — add ModelRegistry.register_model(...) in register_model() (or vendor module)"
        )
    for c in referenced_classes:
        if f"vllm_fl.models.{model_stem}:{c}" not in joined and model_stem not in joined:
            warnings.append(f"[REGISTER] Class '{c}' mentioned, but path vllm_fl.models.{model_stem}:{c} not found — verify import path")
    return issues, warnings


def check_cleanliness(filepath):
    warnings = []
    for i, line in enumerate(Path(filepath).read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if stripped == "except:":
            warnings.append(f"[CLEAN] Bare 'except:' at {filepath}:{i} — catch specific exceptions")
    return warnings


def main():
    parser = argparse.ArgumentParser(description="Validate FL model migration")
    parser.add_argument("plugin_folder")
    parser.add_argument("model_file")
    parser.add_argument("config_file", nargs="?", default=None)
    parser.add_argument("init_file", nargs="?", default=None)
    parser.add_argument("--expected-vllm", default=None, help="Target vLLM base version (default: installed version)")
    parser.add_argument("--legacy-013", action="store_true", help="Enable legacy vLLM 0.13.0 missing-API lint rules")
    args = parser.parse_args()

    plugin_root = Path(args.plugin_folder).resolve()
    model_file = Path(args.model_file).resolve()
    if not (plugin_root / "vllm_fl").is_dir():
        print(f"[FILE] Not a vllm-plugin-FL checkout: {plugin_root}")
        return 2
    if not model_file.is_file():
        print(f"[FILE] Model file not found: {model_file}")
        return 1

    expected_vllm = args.expected_vllm
    if not expected_vllm:
        try:
            from importlib.metadata import version
            expected_vllm = version("vllm").split("+")[0]
        except Exception:
            expected_vllm = "unknown"

    issues = []
    warnings = []
    print(f"Validating migration against plugin={plugin_root}, target vLLM={expected_vllm}")

    tree, errs = check_syntax(model_file)
    issues.extend(errs)
    if tree is not None:
        issues.extend(check_imports(tree, model_file, warnings))
        r_issues, r_warnings = check_registration(plugin_root, model_file, tree)
        issues.extend(r_issues)
        warnings.extend(r_warnings)

    if args.config_file and Path(args.config_file).is_file():
        issues.extend(check_config(args.config_file))

    warnings.extend(check_cleanliness(model_file))

    if args.legacy_013:
        for line_no, line in enumerate(model_file.read_text(encoding="utf-8").splitlines(), 1):
            for api in LEGACY_013_MISSING_APIS:
                if api in line and not line.lstrip().startswith("#"):
                    issues.append(f"[API] Legacy 0.13.0-missing API '{api}' at line {line_no}")

    if issues:
        print(f"ISSUES ({len(issues)}):")
        for i in issues:
            print(f"  {i}")
    if warnings:
        print(f"WARNINGS ({len(warnings)}):")
        for w in warnings:
            print(f"  {w}")
    if not issues:
        print("ALL CHECKS PASSED (no blocking issues)")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
