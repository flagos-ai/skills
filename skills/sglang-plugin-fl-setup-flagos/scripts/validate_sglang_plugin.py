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

"""Validate sglang-plugin-FL (FlagOS 2.3: SGLang 0.5.18 + plugin v0.4.0) installation.

Run inside the target container. Read-only; imports packages and checks entry
points and environment variable consistency. Outputs JSON to stdout.
"""

import argparse
import importlib.util
import json
import os
import sys
from importlib import metadata

EXPECTED_SGLANG = "0.5.18"
EXPECTED_PLUGIN_DIST = "sglang_fl"


def dist_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def select_eps(eps, group, name):
    if hasattr(eps, "select"):
        return list(eps.select(group=group, name=name))
    return [e for e in eps.get(group, []) if e.name == name]


def check_module(module_name, dist_name):
    ver = dist_version(dist_name)
    try:
        __import__(module_name)
        return {"importable": True, "version": ver or dist_version(module_name)}
    except Exception as e:
        return {
            "importable": False,
            "version": ver,
            "error": f"{type(e).__name__}: {e}",
        }


def check_env_consistency(env):
    """Pure function checking plugin env var rules. Returns (errors, warnings)."""
    errors = []
    warnings = []

    if env.get("SGLANG_FL_FLAGOS_WHITELIST") and env.get("SGLANG_FL_FLAGOS_BLACKLIST"):
        errors.append("SGLANG_FL_FLAGOS_WHITELIST and SGLANG_FL_FLAGOS_BLACKLIST are mutually exclusive")
    if env.get("SGLANG_FL_OOT_WHITELIST") and env.get("SGLANG_FL_OOT_BLACKLIST"):
        errors.append("SGLANG_FL_OOT_WHITELIST and SGLANG_FL_OOT_BLACKLIST are mutually exclusive")

    plugins = env.get("SGLANG_PLUGINS", "")
    platform = env.get("SGLANG_PLATFORM", "")
    if plugins == "__none__" and platform == "sglang_fl":
        warnings.append(
            "SGLANG_PLUGINS='__none__' disables sglang_fl general hooks, but "
            "SGLANG_PLATFORM='sglang_fl' still selects its platform plugin — use "
            "SGLANG_PLATFORM= or the vendor platform for a clean native baseline."
        )
    if plugins and plugins != "__none__":
        names = [x.strip() for x in plugins.split(",") if x.strip()]
        if platform == "sglang_fl" and "sglang_fl" not in names:
            warnings.append("SGLANG_PLATFORM=sglang_fl selected but SGLANG_PLUGINS does not include sglang_fl")

    att = env.get("ATTENTION_BACKEND", "")
    if att == "flashinfer" and importlib.util.find_spec("flashinfer") is None:
        warnings.append("ATTENTION_BACKEND=flashinfer but flashinfer is not installed (common failure in empty builds)")

    if env.get("FLAGCX_PATH") and env.get("SGLANG_FL_DIST_BACKEND") not in (None, "", "flagcx"):
        warnings.append("FLAGCX_PATH is set but SGLANG_FL_DIST_BACKEND overrides it; check intended comm backend")

    return errors, warnings


def main():
    parser = argparse.ArgumentParser(description="Validate sglang-plugin-FL installation")
    parser.add_argument("--mode", choices=["auto", "nvidia-cuda", "empty"], default="auto")
    args = parser.parse_args()

    sglang_mod = check_module("sglang", "sglang")
    sglang_ver = sglang_mod.get("version")
    sglang_base = str(sglang_ver).split("+")[0] if sglang_ver else None
    sglang_ok = sglang_mod["importable"] and sglang_base == EXPECTED_SGLANG

    plugin_ver = dist_version(EXPECTED_PLUGIN_DIST)
    plugin_base = str(plugin_ver).split("+")[0] if plugin_ver else None
    try:
        __import__("sglang_fl")
        plugin_import = {"importable": True, "version": plugin_ver}
    except Exception as e:
        plugin_import = {"importable": False, "version": plugin_ver, "error": f"{type(e).__name__}: {e}"}

    try:
        eps = metadata.entry_points()
        platform_eps = select_eps(eps, "sglang.srt.platforms", "sglang_fl")
        general_eps = select_eps(eps, "sglang.srt.plugins", "sglang_fl")
    except Exception as e:
        platform_eps, general_eps = [], []
        plugin_import["entry_point_error"] = f"{type(e).__name__}: {e}"

    ep_registered = bool(platform_eps and general_eps)

    flag_gems = check_module("flag_gems", "flag_gems")
    flagtree_ver = dist_version("flagtree")
    has_flashinfer = importlib.util.find_spec("flashinfer") is not None

    env_errors, env_warnings = check_env_consistency(dict(os.environ))

    gate_ok = bool(sglang_ok and plugin_import["importable"] and ep_registered and flag_gems["importable"])
    ready_ok = bool(gate_ok and not env_errors)
    status = "PASS" if ready_ok else ("PARTIAL" if gate_ok else "FAIL")

    report = {
        "status": status,
        "gate_passed": gate_ok,
        "mode": args.mode,
        "sglang": {**sglang_mod, "base_version": sglang_base, "expected": EXPECTED_SGLANG, "version_match": sglang_base == EXPECTED_SGLANG},
        "sglang_plugin_fl": {
            **plugin_import,
            "expected_version": "0.4.0",
            "version_match": plugin_base == "0.4.0",
            "platform_entry_point": len(platform_eps),
            "general_entry_point": len(general_eps),
            "entry_points_registered": ep_registered,
        },
        "flag_gems": flag_gems,
        "flagtree_version": flagtree_ver,
        "flashinfer_installed": has_flashinfer,
        "env_errors": env_errors,
        "env_warnings": env_warnings,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
