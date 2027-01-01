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

"""Run the 7 required FlagGems v5.5.0 CI gates (rule-check.yaml) for an operator PR.

This script orchestrates the official scripts in tools/ci_checks/ of a FlagGems
checkout instead of reimplementing CI rules locally.

Two modes:
  1. PR diff mode (mirrors GitHub pull_request CI exactly):
       python3 check_ci_v55.py --repo-dir /path/to/FlagGems --base <base_sha> --head <head_sha>
  2. Local operator mode (works on an uncommitted working tree or exported tarball):
       python3 check_ci_v55.py --repo-dir /path/to/FlagGems --ops add,add_
       python3 check_ci_v55.py --repo-dir /path/to/FlagGems --operators '["add"]'

Exit code 0 iff all 7 required gates pass (same set aggregated by CI's
"Verify required checks passed" job). Warning-only CI checks are also run for
information and never fail the gate (pass --strict-warnings to fail on them).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def find_repo_root(start: Path) -> Path:
    cur = start.resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "tools" / "ci_checks" / "check_operators_yaml.py").is_file():
            return candidate
    raise SystemExit(
        "ERROR: Could not locate FlagGems checkout (tools/ci_checks/check_operators_yaml.py). "
        "Pass --repo-dir pointing to FlagGems v5.5.0."
    )


def run_cmd(cmd, cwd, env=None):
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=300)
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode, combined


def derive_from_git(repo: Path, base: str, head: str):
    with tempfile.NamedTemporaryFile("w+", suffix=".txt", delete=False) as tf:
        gh_out = tf.name
    try:
        env = dict(os.environ, GITHUB_OUTPUT=gh_out)
        rc, out = run_cmd(
            [sys.executable, "tools/ci_checks/derive_changed_operators.py", "--base", base, "--head", head],
            cwd=repo,
            env=env,
        )
        if rc != 0:
            raise SystemExit(f"derive_changed_operators.py failed (rc={rc}):\n{out}")
        outputs = {}
        for line in Path(gh_out).read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                outputs[k] = v
    finally:
        os.unlink(gh_out)

    operators = json.loads(outputs.get("changed_operators", "[]"))
    files = json.loads(outputs.get("changed_files", "[]"))
    rc, diff_out = run_cmd(
        ["git", "diff", "--name-only", "--diff-filter=d", f"{base}...{head}", "--", "*.py"],
        cwd=repo,
    )
    py_files = diff_out.splitlines() if rc == 0 else []
    has_changes = outputs.get("has_changes", "true") == "true" and bool(operators)
    return operators, files, py_files, has_changes


def derive_local(repo: Path, ops, extra_files=None):
    # Local whole-file fallback check covers the main operator file only; vendor
    # backend overrides are checked line-by-line via PR diff mode (--base).
    py_files = []
    for op in ops:
        main_op = repo / "src" / "flag_gems" / "ops" / f"{op}.py"
        if "/" not in op and "*" not in op and main_op.is_file():
            py_files.append(str(main_op.relative_to(repo)))
    for f in extra_files or []:
        if f.endswith(".py") and (repo / f).is_file():
            py_files.append(f)
    test_files = [f"tests/test_{op}.py" for op in ops]
    return sorted(set(py_files)), test_files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-dir", default=".", help="FlagGems repository root (default: auto-detect from cwd)")
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument("--ops", help="Comma-separated operator ids for local mode (e.g. add,add_)")
    mode.add_argument("--operators", help="JSON list of operator ids for local mode")
    parser.add_argument("--files", default="", help="Optional comma-separated extra changed .py files for local mode")
    parser.add_argument("--base", default=None, help="PR base commit SHA (enables git diff mode with --head)")
    parser.add_argument("--head", default="HEAD", help="PR head commit SHA (default: HEAD)")
    parser.add_argument("--strict-warnings", action="store_true", help="Fail if warning-only CI checks fail")
    parser.add_argument("--skip-warnings", action="store_true", help="Skip warning-only CI checks")
    args = parser.parse_args()

    repo = find_repo_root(Path(args.repo_dir))

    if args.base:
        operators, files, py_list, has_changes = derive_from_git(repo, args.base, args.head)
        ops_json = json.dumps(operators)
    else:
        if args.ops:
            operators = [x.strip() for x in args.ops.split(",") if x.strip()]
        elif args.operators:
            operators = json.loads(args.operators)
        else:
            parser.error("Specify --ops / --operators for local mode, or --base for PR diff mode")
        ops_json = json.dumps(operators)
        extra = [f.strip() for f in args.files.split(",") if f.strip()]
        py_list, files = derive_local(repo, operators, extra)
        has_changes = bool(operators)

    # 7 required gates in .github/workflows/rule-check.yaml ("Verify required checks passed").
    gates = [
        ("check-operators-yaml", "Check operators.yaml",
         ["check_operators_yaml.py", "--operators", ops_json] + (["--base", args.base] if args.base else [])),
        ("check-init-exports", "Check __init__.py exports and registry",
         ["check_init_exports.py"]),
        ("check-backend-imports", "Check vendor backend imports against shared code",
         ["check_backend_imports.py"]),
        ("check-kernelgen-tests", "Check changed test files for use_gems",
         ["check_kernelgen_tests.py"] + (["--changed-files", json.dumps(files), "--base", args.base, "--head", args.head]
                                        if args.base else ["--operators", ops_json])),
        ("check-operator-markers", "Check operator test files and markers",
         ["check_operator_markers.py", "--operators", ops_json]),
        ("check-aten-operators", "Check aten operator names",
         ["check_aten_operators.py", "--operators", ops_json]),
    ]

    results = []
    if not has_changes and args.base:
        # In CI these steps are skipped when has_changes == 'false' (treated as passing).
        for gid, name, argv in gates:
            if gid in ("check-init-exports", "check-backend-imports"):
                rc, out = run_cmd([sys.executable, f"tools/ci_checks/{argv[0]}", *argv[1:]], cwd=repo)
            else:
                rc, out = 0, "skipped (has_changes=false in CI)"
            results.append({"id": gid, "name": name, "returncode": rc, "status": "PASS" if rc == 0 else "FAIL", "output_tail": out[-1500:]})
    else:
        for gid, name, argv in gates:
            rc, out = run_cmd([sys.executable, f"tools/ci_checks/{argv[0]}", *argv[1:]], cwd=repo)
            results.append({"id": gid, "name": name, "returncode": rc, "status": "PASS" if rc == 0 else "FAIL", "output_tail": out[-1500:]})

    # 7th required gate: check_no_torch_fallback.py
    fb_args = ["check_no_torch_fallback.py"]
    if args.base:
        fb_args += ["--base", args.base, "--head", args.head, *py_list]
    else:
        fb_args += ["--root", ".", *py_list]
    if py_list:
        rc, out = run_cmd([sys.executable, f"tools/ci_checks/{fb_args[0]}", *fb_args[1:]], cwd=repo)
    else:
        rc, out = 0, "No changed Python files."
    results.append({
        "id": "check-no-torch-fallback",
        "name": "Check no torch compute calls in operator code",
        "returncode": rc,
        "status": "PASS" if rc == 0 else "FAIL",
        "output_tail": out[-1500:],
    })

    warning_results = []
    if not args.skip_warnings and operators and has_changes:
        for script in ("check_api_logs.py", "check_performance_reference.py"):
            rc, out = run_cmd([sys.executable, f"tools/ci_checks/{script}", "--operators", ops_json], cwd=repo)
            warning_results.append({"script": script, "returncode": rc, "output_tail": out[-1000:]})

    req_failed = [r["id"] for r in results if r["returncode"] != 0]
    warn_failed = [w["script"] for w in warning_results if w["returncode"] != 0]
    passed = not req_failed and (not warn_failed or not args.strict_warnings)

    report = {
        "status": "PASS" if passed else "FAIL",
        "mode": "git-diff" if args.base else "local-ops",
        "repo_dir": str(repo),
        "operators": operators,
        "required_checks_failed": req_failed,
        "required_checks": results,
        "warning_only_checks": warning_results,
        "notes": [
            "Aligned with FlagGems v5.5.0 .github/workflows/rule-check.yaml (7 required gates).",
            "In PR diff mode (--base), newly added operator IDs in conf/operators.yaml must declare stages >= 5.6.",
            "operators.yaml labels do NOT have to contain 'KernelGen' (verified by check_operators_yaml.py).",
            "KernelGen header comment position is not a required CI gate; official check_operator_markers.py governs test markers.",
            "check_no_torch_fallback.py checks added lines in diff mode (opt out per line with '# allow-torch-compute'); local mode scans full operator files.",
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
