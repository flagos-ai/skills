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

"""
Validate installed FlagOS 2.3 packages and produce a structured JSON report.
Run INSIDE the container.
"""

import argparse
import importlib
import json
import sys
from importlib import metadata

EXPECTED_PLUGIN_BY_VLLM = {
    "0.32.0": "0.5.0",
    "0.24.0": "0.3.1",
}


def dist_version(dist_name):
    try:
        return metadata.version(dist_name)
    except metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def check_import(module_name, dist_name=None):
    """Import module for real; returns dict with importable, version, error."""
    dist_name = dist_name or module_name
    version = dist_version(dist_name)
    try:
        mod = importlib.import_module(module_name)
        if not version:
            version = getattr(mod, "__version__", None)
        return {"importable": True, "version": version}
    except Exception as e:
        return {"importable": False, "version": version, "error": f"{type(e).__name__}: {e}"}


def check_vllm(expected_vllm):
    result = check_import("vllm", "vllm")
    ver = result.get("version")
    result["expected_version"] = expected_vllm
    result["version_match"] = bool(
        ver and expected_vllm and str(ver).split("+")[0] == expected_vllm
    )
    return result


def check_flagtree():
    """FlagTree provides the triton module; verify flagtree dist and triton import."""
    result = check_import("triton", "flagtree")
    result["flagtree_version"] = dist_version("flagtree")
    try:
        mod = importlib.import_module("triton")
        result["triton_version"] = getattr(mod, "__version__", None)
        result["triton_path"] = str(getattr(mod, "__file__", ""))
    except Exception as e:
        result["triton_error"] = f"{type(e).__name__}: {e}"
    result["is_flagtree"] = result.get("flagtree_version") is not None and result["importable"]
    return result


def check_flaggems():
    return check_import("flag_gems", "flag_gems")


def check_flagcx():
    result = check_import("flagcx", "flagcx")
    if not result.get("version"):
        result["version"] = dist_version("flagcx")
    return result


def select_eps(eps, group, name):
    """Select entry points compatibly across Python 3.10-3.13 (no .get())."""
    if hasattr(eps, "select"):
        return list(eps.select(group=group, name=name))
    return [e for e in eps.get(group, []) if e.name == name]


def check_vllm_plugin_fl(expected_plugin):
    result = {"importable": False, "registered": False}
    imp = check_import("vllm_fl", "vllm-plugin-fl")
    result["importable"] = imp["importable"]
    result["version"] = imp.get("version")
    if not imp["importable"]:
        result["error"] = imp.get("error")
        return result

    ver = result.get("version")
    result["expected_version"] = expected_plugin
    result["version_match"] = bool(ver and expected_plugin and str(ver).split("+")[0] == expected_plugin)

    try:
        eps = metadata.entry_points()
        platform_eps = select_eps(eps, "vllm.platform_plugins", "fl")
        general_eps = select_eps(eps, "vllm.general_plugins", "fl")
        result["registered"] = bool(platform_eps and general_eps)
        result["platform_plugins"] = len(platform_eps)
        result["general_plugins"] = len(general_eps)
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
    return result


def main():
    parser = argparse.ArgumentParser(description="Validate FlagOS packages")
    parser.add_argument("--expected-vllm", default="0.32.0", help="Expected base vLLM version (0.32.0 or 0.24.0)")
    parser.add_argument("--expected-plugin", default=None, help="Expected vllm-plugin-FL version")
    parser.add_argument("--vendor", default="unknown", help="Vendor key (informational)")
    parser.add_argument("--require-flagcx", action="store_true", help="Count FlagCX import in PASS status")
    args = parser.parse_args()

    expected_plugin = args.expected_plugin or EXPECTED_PLUGIN_BY_VLLM.get(args.expected_vllm, "0.5.0")
    report = {
        "vendor": args.vendor,
        "vllm": check_vllm(args.expected_vllm),
        "flagtree": check_flagtree(),
        "flaggems": check_flaggems(),
        "flagcx": check_flagcx(),
        "vllm_plugin_fl": check_vllm_plugin_fl(expected_plugin),
    }

    gate_ok = bool(
        report["vllm"]["importable"]
        and report["vllm"]["version_match"]
        and report["vllm_plugin_fl"]["importable"]
        and report["vllm_plugin_fl"]["registered"]
        and report["vllm_plugin_fl"]["version_match"]
    )
    core_ok = bool(
        gate_ok
        and report["flaggems"]["importable"]
        and report["flagtree"]["importable"]
        and report["flagtree"]["is_flagtree"]
        and (report["flagcx"]["importable"] or not args.require_flagcx)
    )
    status = "PASS" if core_ok else ("PARTIAL" if gate_ok else "FAIL")

    report["status"] = status
    report["gate_passed"] = gate_ok
    report["overall"] = {"status": status, "gate_passed": gate_ok}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if gate_ok else 1


if __name__ == "__main__":
    sys.exit(main())
