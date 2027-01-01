#!/usr/bin/env python3

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the "License".
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Select a FlagOS 2.3 FlagTree 0.8.0 wheel from the FlagOS PyPI simple index.

Run on the host or inside the container (pure stdlib). Selects by vendor
suffix, exact Python tag and architecture from real index entries — never
substitutes a different backend variant silently.

Usage:
    python3 select_flagtree_wheel.py --vendor ascend --python 3.12 --arch aarch64
    python3 select_flagtree_wheel.py --vendor nvidia --python 3.12 --triton 3.6
"""

import argparse
import html
import json
import platform
import re
import sys
import urllib.request

FLAGOS_PYPI_BASE = "https://resource.flagos.net/repository/flagos-pypi-hosted/simple"
FLAGOS_PYPI_ARGS = (
    "--index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple "
    "--trusted-host=resource.flagos.net --no-deps"
)
DEFAULT_VERSION = "0.8.0"

# Canonical vendor -> (wheel local-version suffix prefix, default triton line,
# FLAGTREE_BACKEND for source fallback).
# Verified against FlagOS 2.3 GA manifest and published flagtree 0.8.0 wheels.
VENDOR_MAP = {
    "nvidia": ("", "3.6", None),
    "cuda": ("", "3.6", None),
    "ascend": ("ascend", "3.5", "ascend"),
    "npu": ("ascend", "3.5", "ascend"),
    "iluvatar": ("iluvatar", "3.6", "iluvatar"),
    "metax": ("metax", "3.6", "metax"),
    "mthreads": ("mthreads", "3.6", "mthreads"),
    "musa": ("mthreads", "3.6", "mthreads"),
    "hcu": ("hcu", "3.6", "hcu"),
    "hygon": ("hcu", "3.6", "hcu"),
    "du": ("hcu", "3.6", "hcu"),
    "enflame": ("enflame", "3.6", "enflame"),
    "gcu": ("enflame", "3.6", "enflame"),
    "kunlunxin": ("xpu", "3.6", "xpu"),
    "xpu": ("xpu", "3.6", "xpu"),
    "klx": ("xpu", "3.6", "xpu"),
    "ppu": ("ppu", "3.6", "ppu"),
    "thead": ("ppu", "3.6", "ppu"),
    "t-head": ("ppu", "3.6", "ppu"),
    "tsingmicro": ("tsingmicro", "3.6", "tsingmicro"),
    "tsm": ("tsingmicro", "3.6", "tsingmicro"),
    "amd": ("amd", "3.6", "amd"),
    "rocm": ("amd", "3.6", "amd"),
    "sunrise": ("sunrise", "3.6", "sunrise"),
    "evas": ("evas", "3.6", "evas"),
    "tileir": ("tileir", "3.6", "tileir"),
}

# Snapshot of GA 0.8.0 wheels verified on FlagOS PyPI (used only when index fetch fails).
FALLBACK_WHEELS = [
    "flagtree-0.8.0-cp312-cp312-linux_x86_64.whl",
    "flagtree-0.8.0+amd3.6-cp312-cp312-linux_x86_64.whl",
    "flagtree-0.8.0+ascend3.5-cp311-cp311-linux_aarch64.whl",
    "flagtree-0.8.0+ascend3.5-cp312-cp312-linux_aarch64.whl",
    "flagtree-0.8.0+enflame3.6-cp312-cp312-linux_x86_64.whl",
    "flagtree-0.8.0+evas3.6-cp310-cp310-linux_x86_64.whl",
    "flagtree-0.8.0+hcu3.6-cp310-cp310-linux_x86_64.whl",
    "flagtree-0.8.0+iluvatar3.6-cp312-cp312-linux_x86_64.whl",
    "flagtree-0.8.0+metax3.6-cp312-cp312-linux_x86_64.whl",
    "flagtree-0.8.0+mthreads3.6-cp310-cp310-linux_x86_64.whl",
    "flagtree-0.8.0+ppu3.6-cp312-cp312-linux_x86_64.whl",
    "flagtree-0.8.0+sunrise3.6-cp310-cp310-linux_x86_64.whl",
    "flagtree-0.8.0+tsingmicro3.6-cp310-cp310-linux_x86_64.whl",
    "flagtree-0.8.0+tsingmicro3.7-cp312-cp312-linux_x86_64.whl",
    "flagtree-0.8.0+xpu3.6-cp310-cp310-linux_x86_64.whl",
]


def normalize_arch(arch):
    a = (arch or platform.machine()).lower()
    if a in ("x86_64", "amd64"):
        return "x86_64"
    if a in ("aarch64", "arm64"):
        return "aarch64"
    return a


def parse_index_filenames(html_text):
    """Extract wheel filenames from a PEP 503 simple index HTML page."""
    names = re.findall(r"<a\b[^>]*>([^<]+)</a>", html_text, flags=re.IGNORECASE)
    return [html.unescape(n.strip()) for n in names if n.strip().endswith(".whl")]


def fetch_index_filenames(index_url, timeout=15):
    url = index_url.rstrip("/") + "/flagtree/"
    req = urllib.request.Request(url, headers={"User-Agent": "flagos-skill-wheel-selector/2.3"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return parse_index_filenames(resp.read().decode("utf-8", errors="replace"))


def wheel_matches(filename, version, py_ver, arch, vendor_info, triton_line, allow_triton_fallback):
    local_stem, _, _ = vendor_info
    py_tag = "cp" + py_ver.replace(".", "")
    parts = filename[:-4].split("-")
    if len(parts) != 5 or parts[0] != "flagtree":
        return False
    _, ver, ptag, _, plat = parts
    if ptag != py_tag or not plat.endswith("linux_" + arch):
        return False
    if not local_stem:
        # Base NVIDIA wheel has no local version segment.
        return ver == version
    if "+" not in ver:
        return False
    local = ver.split("+", 1)[1]
    if not local.startswith(local_stem):
        return False
    if triton_line:
        return local == f"{local_stem}{triton_line}" or allow_triton_fallback
    return True


def select_wheel(vendor, python_ver, arch, version=DEFAULT_VERSION, triton=None, index_url=FLAGOS_PYPI_BASE):
    vkey = vendor.lower()
    if vkey not in VENDOR_MAP:
        return {"status": "NOT_FOUND", "error": f"Unsupported vendor: {vendor}", "known_vendors": sorted(set(VENDOR_MAP))}
    vendor_info = VENDOR_MAP[vkey]
    effective_triton = triton or vendor_info[1]
    norm_arch = normalize_arch(arch)

    source = "flagos-pypi-index"
    warning = None
    try:
        filenames = fetch_index_filenames(index_url)
    except Exception as exc:
        filenames = FALLBACK_WHEELS
        source = "embedded-2.3-snapshot"
        warning = f"Index fetch failed ({type(exc).__name__}: {exc}); using embedded 0.8.0 snapshot."

    # For tsingmicro, suffix prefix ends with '.' so match local triton version separately.
    allow_fallback = triton is None and vkey in ("tsingmicro", "tsm")

    def matches(tl, fb):
        return [
            fn for fn in filenames
            if wheel_matches(fn, version, python_ver, norm_arch, vendor_info, tl, fb)
        ]

    candidates = matches(effective_triton, False)
    if not candidates and allow_fallback:
        candidates = matches(None, True)

    base = {
        "vendor": vkey,
        "python_version": python_ver,
        "arch": norm_arch,
        "release_version": version,
        "triton_line": effective_triton,
        "flagtree_backend": vendor_info[2],
        "source": source,
    }
    if warning:
        base["warning"] = warning

    if not candidates:
        vendor_wheels = [
            fn for fn in filenames
            if fn.startswith("flagtree-" + version + "+")
            and (not vendor_info[0] or vendor_info[0].rstrip(".") in fn)
        ] if vendor_info[0] else [fn for fn in filenames if fn.startswith(f"flagtree-{version}-")]
        base.update({
            "status": "NOT_FOUND",
            "specifier": None,
            "available_matching_vendor": sorted(vendor_wheels),
            "suggestion": (
                "No prebuilt FlagTree 0.8.0 wheel for this vendor/python/arch combination. "
                "Use a wheel from the vendor image, or build from source tag "
                f"{version}+triton{effective_triton} with FLAGTREE_BACKEND="
                f"{vendor_info[2] or '<unset on nvidia>'}."
            ),
        })
        return base

    # Prefer base/stable tags deterministically (e.g. tsingmicro3.6 before 3.7).
    candidates.sort(key=lambda fn: (triton is None and "+tsingmicro3.7-" in fn, fn))
    chosen = candidates[0]
    ver_str = chosen.split("-")[1]
    specifier = f"flagtree=={ver_str}"
    install_cmd = f"python3 -m pip install {specifier} {FLAGOS_PYPI_ARGS}"
    base.update({
        "status": "FOUND",
        "wheel": chosen,
        "specifier": specifier,
        "version": ver_str,
        "pip_args": FLAGOS_PYPI_ARGS,
        "install_cmd": install_cmd,
    })
    return base


def main():
    parser = argparse.ArgumentParser(description="Select FlagOS 2.3 FlagTree wheel")
    parser.add_argument("--vendor", required=True, help="GPU/NPU vendor (e.g. nvidia, ascend, hcu, mthreads)")
    parser.add_argument("--python", default=f"{sys.version_info.major}.{sys.version_info.minor}", help="Python version")
    parser.add_argument("--glibc", default=None, help="glibc version (informational)")
    parser.add_argument("--arch", default=platform.machine(), help="CPU architecture (x86_64 or aarch64)")
    parser.add_argument("--version", default=DEFAULT_VERSION, help="FlagTree release version (default 0.8.0)")
    parser.add_argument("--triton", default=None, choices=["3.5", "3.6", "3.7"], help="Triton ABI line")
    parser.add_argument("--index-url", default=FLAGOS_PYPI_BASE, help="PEP 503 index base URL")
    args = parser.parse_args()

    result = select_wheel(args.vendor, args.python, args.arch, args.version, args.triton, args.index_url)
    if args.glibc:
        result["glibc"] = args.glibc
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "FOUND" else 1


if __name__ == "__main__":
    sys.exit(main())
