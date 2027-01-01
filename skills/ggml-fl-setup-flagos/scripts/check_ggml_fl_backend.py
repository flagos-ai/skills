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

"""Verify ggml-fl / ggml-flagos backend link hygiene and stock llama.cpp loading.

Checks that libggml-flagos.so exists, links zero vendor SDK libraries (via ldd on
Linux), has sibling provider plugins (unless explicitly skipped), and that stock
llama-bench --list-devices run with GGML_BACKEND_PATH lists the expected device.
Optionally runs test-backend-ops test for one operator. Outputs JSON.
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys

# Substrings that must not appear in core's ldd dependency list (C11 dlopen boundary).
FORBIDDEN_CORE_LDD_PATTERNS = [
    r"libcuda\.so",
    r"libcublas",
    r"libcudart",
    r"libspert",
    r"libhip",
    r"libmusa",
    r"libascend",
]


def run(cmd, env=None, timeout=120):
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        return {"returncode": r.returncode, "stdout": r.stdout[-4000:], "stderr": r.stderr[-4000:]}
    except Exception as exc:
        return {"returncode": None, "error": f"{type(exc).__name__}: {exc}"}


def find_lib(build_dir, explicit):
    if explicit:
        return os.path.abspath(explicit) if os.path.isfile(explicit) else None
    for cand in (
        os.path.join(build_dir, "bin", "libggml-flagos.so"),
        os.path.join(build_dir, "ggml-flagos", "libggml-flagos.so"),
        os.path.join(build_dir, "libggml-flagos.so"),
        os.path.join(build_dir, "bin", "libggml-flagos.dylib"),
    ):
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    matches = glob.glob(os.path.join(build_dir, "**", "libggml-flagos.so"), recursive=True)
    return os.path.abspath(matches[0]) if matches else None


def main():
    parser = argparse.ArgumentParser(description="Check ggml-flagos backend loading and link hygiene")
    parser.add_argument("--build-dir", default="build-host")
    parser.add_argument("--lib", default=None, help="Explicit path to libggml-flagos.so")
    parser.add_argument("--binary", default=None, help="Path to stock llama-bench binary")
    parser.add_argument("--expect-device", action="append", default=[],
                        help="Device name expected in --list-devices (repeatable), e.g. FlagOS:SpacemiT:0")
    parser.add_argument("--test-op", default=None, help="Optional op to run via test-backend-ops (e.g. ADD)")
    parser.add_argument("--test-backend", default=None, help="Backend name for -b (default from first expected device or FlagOS:SpacemiT:0)")
    parser.add_argument("--allow-vendor-deps", action="store_true", help="Only for debugging non-standard builds")
    args = parser.parse_args()

    lib = find_lib(args.build_dir, args.lib)
    report = {"stage": "ggml-fl-backend-check", "lib": lib}
    errors = []
    warnings = []
    if not lib:
        report["status"] = "FAIL"
        report["errors"] = ["libggml-flagos.so not found — build with GGML_FLAGOS=ON BUILD_SHARED_LIBS=ON GGML_BACKEND_DL=ON"]
        print(json.dumps(report, indent=2))
        return 1

    # 1. ldd link-hygiene check on core library (Linux)
    ldd_path = shutil.which("ldd")
    lib_dir = os.path.dirname(lib)
    if ldd_path and lib.endswith(".so"):
        r = subprocess.run([ldd_path, lib], capture_output=True, text=True, timeout=30, env={**os.environ, "LD_LIBRARY_PATH": lib_dir + ":" + os.environ.get("LD_LIBRARY_PATH", "")})
        ldd_out = r.stdout + r.stderr
        report["ldd"] = ldd_out
        hits = []
        for pat in FORBIDDEN_CORE_LDD_PATTERNS:
            hits.extend(line.strip() for line in ldd_out.splitlines() if re.search(pat, line))
        report["vendor_deps_in_core"] = hits
        if hits and not args.allow_vendor_deps:
            errors.append(f"core library links vendor SDK libraries (violates dlopen boundary): {hits}")
        if "not found" in ldd_out:
            warnings.append("ldd reported 'not found' for one or more shared libraries — check LD_LIBRARY_PATH / driver libs")
    else:
        report["ldd"] = "skipped (non-.so or ldd unavailable)"

    # 2. Sibling provider plugins
    parent_dir = lib_dir
    providers = sorted(glob.glob(os.path.join(parent_dir, "libflagos-provider-*.so")) +
                       glob.glob(os.path.join(parent_dir, "libflagos-provider-*.dylib")))
    report["provider_plugins"] = providers
    if not providers:
        warnings.append("no sibling libflagos-provider-*.so found beside core library — set GGML_FLAGOS_PROVIDER_PATH if providers live elsewhere")

    # 3. Stock llama-bench --list-devices via GGML_BACKEND_PATH
    binary = args.binary or os.path.join(args.build_dir, "bin", "llama-bench")
    if not os.path.isfile(binary):
        binary = shutil.which("llama-bench")
    report["binary"] = binary
    env = dict(os.environ)
    env["GGML_BACKEND_PATH"] = lib
    if binary and os.path.isfile(binary):
        res = run([binary, "--list-devices"], env=env, timeout=60)
        text = res["stdout"] + res["stderr"]
        report["list_devices"] = res
        for dev in args.expect_device:
            if dev not in text:
                errors.append(f"expected device {dev!r} not found in --list-devices output")
    else:
        report["list_devices"] = {"skipped": "llama-bench binary not found"}
        warnings.append("llama-bench not found — skipped GGML_BACKEND_PATH device enumeration")

    # 4. Optional test-backend-ops single-op check
    if args.test_op:
        tbo = os.path.join(args.build_dir, "bin", "test-backend-ops")
        backend_name = args.test_backend or (args.expect_device[0] if args.expect_device else "FlagOS:SpacemiT:0")
        if os.path.isfile(tbo):
            tbo_res = run([tbo, "test", "-b", backend_name, "-o", args.test_op], env=env, timeout=300)
            report["test_backend_ops"] = tbo_res
            if tbo_res["returncode"] != 0:
                errors.append(f"test-backend-ops {args.test_op} on {backend_name} failed (rc={tbo_res['returncode']})")
        else:
            errors.append(f"test-backend-ops not found at {tbo}")

    report["warnings"] = warnings
    report["errors"] = errors
    report["status"] = "PASS" if not errors else "FAIL"
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
