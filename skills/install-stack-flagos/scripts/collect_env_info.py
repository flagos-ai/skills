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
Collect environment info needed for package installation decisions.
Run INSIDE the container. Outputs JSON with python version, glibc version,
architecture, and GPU vendor (if detectable).
"""

import glob
import json
import os
import platform
import shutil
import subprocess
import sys

# Order mirrors FlagCX plugin/torch/_build_config.py _PLATFORM_COMMANDS:
# specific vendor tools before CUDA-compatible tools such as rocm-smi/nvidia-smi.
CLI_VENDOR_CHECKS = [
    ("ixsmi", "iluvatar"),
    ("cnmon", "cambricon"),
    ("mx-smi", "metax"),
    ("hy-smi", "hcu"),
    ("xpu-smi", "kunlunxin"),
    ("mthreads-gmi", "mthreads"),
    ("npu-smi", "ascend"),
    ("tsm_smi", "tsingmicro"),
    ("efsmi", "enflame"),
    ("rocm-smi", "amd"),
    ("ppu-smi", "ppu"),
    ("nvidia-smi", "nvidia"),
    ("pt-smi", "sunrise"),
]


def get_python_version():
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def get_glibc_version():
    try:
        result = subprocess.run(
            ["ldd", "--version"], capture_output=True, text=True, timeout=5
        )
        output = result.stdout + result.stderr
        for line in output.split("\n"):
            if "ldd" in line.lower() or "glibc" in line.lower():
                parts = line.strip().split()
                for part in reversed(parts):
                    try:
                        float(part)
                        return part
                    except ValueError:
                        continue
    except Exception:
        pass
    return None


def detect_vendor():
    """Detect accelerator vendor using vendor CLI tools in priority order."""
    for cmd, vendor in CLI_VENDOR_CHECKS:
        if shutil.which(cmd) is None:
            continue
        try:
            r = subprocess.run([cmd, "--help"] if cmd == "ixsmi" else [cmd],
                               capture_output=True, text=True, timeout=5)
            # CLI presence is enough for mapping; some tools need root args and return non-zero.
            if r.returncode == 0 or r.stdout.strip() or r.stderr.strip():
                return vendor
        except Exception:
            continue

    # Hygon DTK installations without hy-smi on PATH
    if glob.glob("/opt/dtk-*/bin/rocm-smi") or glob.glob("/opt/dtk/bin/rocm-smi"):
        return "hcu"
    if "/opt/dtk" in " ".join(glob.glob("/opt/dtk*")):
        return "hcu"

    if shutil.which("rocminfo") or glob.glob("/opt/rocm*/bin/rocminfo"):
        return "amd"

    # Torch device fallback for environments still without vendor CLI tools on PATH
    try:
        import torch
        if hasattr(torch, "npu") and torch.npu.is_available():
            return "ascend"
        if hasattr(torch, "musa") and torch.musa.is_available():
            return "mthreads"
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0).lower()
            if "hygon" in name or "dcu" in name or "bw" in name:
                return "hcu"
            return "nvidia"
    except Exception:
        pass

    return "unknown"


def get_disk_free_gb(path="/"):
    try:
        st = os.statvfs(path)
        return round(st.f_bavail * st.f_frsize / (1024**3), 1)
    except Exception:
        return None


def main():
    result = {
        "python_version": get_python_version(),
        "glibc_version": get_glibc_version(),
        "arch": platform.machine(),
        "vendor": detect_vendor(),
        "disk_free_gb": get_disk_free_gb(),
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
