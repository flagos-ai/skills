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

"""Start vllm serve, check HTTP /health status 200, send requests, and clean up.

Run INSIDE the container. Writes structured JSON to --output and server logs to
--log-file. Terminates the server process group on exit.
"""

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request


def http_status(url, timeout=5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception:
        return None, ""


def post_json(url, payload, timeout=60):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description="vLLM serve mode verification")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--health-timeout", type=int, default=300)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--output", required=True, help="JSON output file path")
    parser.add_argument("--log-file", default="/tmp/vllm_serve_verify.log")
    args = parser.parse_args()

    result = {
        "phase": "serve",
        "status": "FAIL",
        "model": args.model,
        "port": args.port,
        "health_ok": False,
        "outputs": [],
        "output_sample": "",
        "error": "",
        "log_tail": "",
    }
    cmd = [
        "vllm", "serve", args.model,
        "--port", str(args.port),
        "--tensor-parallel-size", str(args.tp),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
    ]
    if args.trust_remote_code:
        cmd.append("--trust-remote-code")
    if args.enforce_eager:
        cmd.append("--enforce-eager")
    if args.max_model_len:
        cmd.extend(["--max-model-len", str(args.max_model_len)])

    proc = None
    base_url = f"http://127.0.0.1:{args.port}"
    with contextlib.ExitStack() as stack:
        log_f = stack.enter_context(open(args.log_file, "w", encoding="utf-8"))
        try:
            proc = subprocess.Popen(
                cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True
            )
            deadline = time.time() + args.health_timeout
            while time.time() < deadline:
                if proc.poll() is not None:
                    result["error"] = f"vllm serve exited early with code {proc.returncode}"
                    break
                code, _ = http_status(base_url + "/health", timeout=3)
                # vLLM /health returns HTTP 200 with an empty body — check status only.
                if code == 200:
                    result["health_ok"] = True
                    break
                time.sleep(2)

            if result["health_ok"]:
                code, models_raw = http_status(base_url + "/v1/models", timeout=10)
                served_model = args.model
                if code == 200 and models_raw:
                    with contextlib.suppress(Exception):
                        served_model = json.loads(models_raw)["data"][0]["id"]
                for prompt in ("Hello, my name is", "Give one short fact about Beijing."):
                    _, body = post_json(
                        base_url + "/v1/completions",
                        {
                            "model": served_model,
                            "prompt": prompt,
                            "max_tokens": 32,
                            "temperature": 0.0,
                        },
                        timeout=90,
                    )
                    text = body.get("choices", [{}])[0].get("text", "")
                    result["outputs"].append({"prompt": prompt, "text": text})
                texts = [o["text"] for o in result["outputs"]]
                result["output_sample"] = texts[0][:500] if texts else ""
                if all(t.strip() for t in texts):
                    result["status"] = "PASS"
                else:
                    result["error"] = "Serve request returned empty text"
            elif not result["error"]:
                result["error"] = f"Server not healthy after {args.health_timeout}s"
        except Exception as e:
            result["status"] = "FAIL"
            result["error"] = f"{type(e).__name__}: {e}"
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=20)
                except Exception:
                    with contextlib.suppress(Exception):
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        proc.wait(timeout=10)

    try:
        with open(args.log_file, encoding="utf-8", errors="replace") as f:
            result["log_tail"] = f.read()[-3000:]
    except OSError:
        pass

    out_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"serve status={result['status']} written to {out_path}", file=sys.stderr)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
