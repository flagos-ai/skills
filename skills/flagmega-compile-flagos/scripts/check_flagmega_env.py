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

"""Check a FlagOS 2.3 FlagMega environment and optionally run a no-GPU IR smoke test.

Run inside the target environment (host or container). Pure stdlib; does not import
torch at module import time. Outputs a JSON report on stdout.
"""

import argparse
import importlib
import importlib.metadata as metadata
import json
import os
import subprocess
import sys
import tempfile

GA_EXPECTED_PLUGIN_VERSION = "0.1.0"
GA_TARGETS = [
    "nvidia-sm90",
    "nvidia-sm89",
    "nvidia-sm120",
    "amd-gfx1100",
    "amd-gfx1201",
    "iluvatar-bi-v150",
]
# Commands documented at FlagMega tag v0.1.0 (docs/reference/cli.md).
GA_CLI_COMMANDS = [
    "verify", "inspect", "schedule", "diff", "candidates", "select",
    "import", "stage", "compile", "resume", "replay",
    "artifact",
]
# Subcommands seen on post-v0.1.0 branches; informational only when present.
POST_GA_COMMANDS = ["serve", "opt", "query"]

SMOKE_IR = '''from flagmega import ir

builder = ir.IRBuilder(dialect="high_level", stage="imported")
tensor = ir.tensor_type("bfloat16", [1, 128])
x = builder.var("x", tensor, id="x")
y = builder.call("math.silu", [x], tensor, id="y")
builder.function("main", [x], [y])
ir.emit_module(builder.build(entry="main"), {path!r})
'''


def dist_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def find_cli():
    """Prefer the flagmega console script; fall back to python -m flagmega."""
    import shutil
    exe = shutil.which("flagmega")
    if exe:
        return [exe]
    return [sys.executable, "-m", "flagmega"]


def run_cli(cli, args, timeout=120, env=None):
    proc = subprocess.run(
        cli + args, capture_output=True, text=True, timeout=timeout, env=env
    )
    parsed = None
    out = proc.stdout.strip()
    if out.startswith("{"):
        try:
            parsed = json.loads(out)
        except json.JSONDecodeError:
            parsed = None
    return {
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-1500:],
        "stderr_tail": proc.stderr[-1500:],
        "json": parsed,
    }


def check_envelope(result, expected_command):
    payload = result.get("json")
    if not isinstance(payload, dict):
        return False, "stdout did not contain a JSON object"
    if payload.get("schema") != "flagmega.cli/v1":
        return False, f"unexpected schema: {payload.get('schema')!r}"
    if payload.get("ok") is not True:
        return False, f"CLI reported ok=false: {payload.get('error')}"
    return True, "ok"


def main():
    parser = argparse.ArgumentParser(description="Validate FlagMega FlagOS 2.3 environment")
    parser.add_argument("--expected-version", default=GA_EXPECTED_PLUGIN_VERSION)
    parser.add_argument("--skip-version-check", action="store_true",
                        help="Do not fail if flagmega dist version differs (e.g. dev checkout)")
    parser.add_argument("--cli-smoke", action="store_true",
                        help="Run no-GPU IR build + flagmega verify/inspect smoke test")
    args = parser.parse_args()

    report = {
        "stage": "flagmega-env-check",
        "release": "FlagOS 2.3",
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "python_ok": (3, 10) <= sys.version_info[:2] < (3, 13),
        "ga_expected_version": args.expected_version,
        "ga_targets": GA_TARGETS,
    }

    try:
        importlib.import_module("triton")
        report["triton"] = {
            "importable": True,
            "version": dist_version("flagtree") or getattr(importlib.import_module("triton"), "__version__", None),
            "flagtree_dist_version": dist_version("flagtree"),
        }
    except Exception as exc:
        report["triton"] = {"importable": False, "error": f"{type(exc).__name__}: {exc}"}

    fm_version = dist_version("flagmega")
    report["flagmega"] = {
        "dist_version": fm_version,
        "version_match": fm_version is not None and str(fm_version).split("+")[0] == args.expected_version,
    }
    try:
        importlib.import_module("flagmega")
        report["flagmega"]["importable"] = True
    except Exception as exc:
        report["flagmega"]["importable"] = False
        report["flagmega"]["error"] = f"{type(exc).__name__}: {exc}"

    cli = find_cli()
    report["cli_argv0"] = cli[0]
    try:
        full_help = subprocess.run(cli + ["--help"], capture_output=True, text=True, timeout=60)
        help_all = full_help.stdout + full_help.stderr
        report["cli_help"] = {"returncode": full_help.returncode}
        missing_cmds = [c for c in GA_CLI_COMMANDS if c not in help_all]
        report["cli_help"]["missing_ga_commands"] = missing_cmds
        report["post_ga_commands_present"] = [c for c in POST_GA_COMMANDS if c in help_all]
        report["cli_help"]["help_tail"] = help_all[-800:]
    except Exception as exc:
        report["cli_help"] = {"returncode": None, "error": f"{type(exc).__name__}: {exc}"}

    report["version_check_ok"] = args.skip_version_check or report["flagmega"]["version_match"]
    report["cli_ok"] = report["cli_help"].get("returncode") == 0 and not report["cli_help"].get("missing_ga_commands")

    if args.cli_smoke and report["flagmega"].get("importable") and report["cli_ok"]:
        with tempfile.TemporaryDirectory(prefix="flagmega-smoke-") as tmp:
            ir_path = os.path.join(tmp, "silu.py")
            with open(ir_path, "w", encoding="utf-8") as f:
                f.write(SMOKE_IR.format(path=ir_path))
            gen = subprocess.run([sys.executable, "-c", SMOKE_IR.format(path=ir_path)],
                                 capture_output=True, text=True, timeout=60)
            smoke = {"build_returncode": gen.returncode}
            if gen.returncode != 0:
                smoke["build_stderr_tail"] = gen.stderr[-1200:]
            else:
                v = run_cli(cli, ["verify", ir_path, "--json"], timeout=60)
                ok_v, msg_v = check_envelope(v, "verify") if v["returncode"] == 0 else (False, f"exit {v['returncode']}")
                smoke["verify"] = {"returncode": v["returncode"], "ok": ok_v, "detail": msg_v,
                                   "envelope": v["json"]}
                ins = run_cli(cli, ["inspect", ir_path, "--json"], timeout=60)
                ok_i, msg_i = check_envelope(ins, "inspect") if ins["returncode"] == 0 else (False, f"exit {ins['returncode']}")
                smoke["inspect"] = {"returncode": ins["returncode"], "ok": ok_i, "detail": msg_i}
            report["smoke"] = smoke
            report["smoke_ok"] = bool(smoke["build_returncode"] == 0 and smoke.get("verify", {}).get("ok") and smoke.get("inspect", {}).get("ok"))
    else:
        report["smoke_ok"] = None

    passed = bool(
        report["python_ok"]
        and report["triton"]["importable"]
        and report["flagmega"].get("importable")
        and report["version_check_ok"]
        and report["cli_ok"]
        and report["smoke_ok"] is not False
    )
    report["status"] = "PASS" if passed else "FAIL"
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
