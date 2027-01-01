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
Run a single benchmark profile via `vllm bench serve` and output JSON to stdout.
Compatible with vLLM 0.32 (FlagOS 2.3) — prefers --save-result JSON metrics with
stdout regex fallback. Prints ONLY the final JSON object to stdout.
"""

import argparse
import contextlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile

JSON_TO_METRIC_KEYS = {
    "request_throughput": "throughput_req_s",
    "output_throughput": "throughput_tok_s",
    "mean_ttft_ms": "ttft_mean_ms",
    "median_ttft_ms": "ttft_p50_ms",
    "p99_ttft_ms": "ttft_p99_ms",
    "mean_tpot_ms": "tpot_mean_ms",
    "median_tpot_ms": "tpot_p50_ms",
    "p99_tpot_ms": "tpot_p99_ms",
    "mean_e2el_ms": "latency_mean_ms",
    "median_e2el_ms": "latency_p50_ms",
    "p99_e2el_ms": "latency_p99_ms",
    "total_input_tokens": "total_input_tokens",
    "total_output_tokens": "total_output_tokens",
    "completed": "completed_requests",
    "failed": "failed_requests",
}


def parse_bench_output(text):
    """Fallback stdout parser for vLLM 0.32 and older formats."""
    metrics = {}
    patterns = {
        "throughput_req_s": r"Request throughput \(req/s\):\s*([\d.]+)",
        "throughput_tok_s": r"Output token throughput \(tok/s\):\s*([\d.]+)",
        "ttft_mean_ms": r"Mean TTFT \(ms\):\s*([\d.]+)",
        "ttft_p50_ms": r"Median TTFT \(ms\):\s*([\d.]+)",
        "ttft_p99_ms": r"P99 TTFT \(ms\):\s*([\d.]+)",
        "tpot_mean_ms": r"Mean TPOT \(ms\):\s*([\d.]+)",
        "tpot_p50_ms": r"Median TPOT \(ms\):\s*([\d.]+)",
        "tpot_p99_ms": r"P99 TPOT \(ms\):\s*([\d.]+)",
        "latency_mean_ms": r"Mean (?:E2EL|latency) \(ms\):\s*([\d.]+)",
        "latency_p50_ms": r"(?:Median|Mean P50) (?:E2EL|latency) \(ms\):\s*([\d.]+)",
        "latency_p99_ms": r"P99 (?:E2EL|latency) \(ms\):\s*([\d.]+)",
        "total_input_tokens": r"Total input tokens:\s*(\d+)",
        "total_output_tokens": r"Total generated tokens:\s*(\d+)",
        "completed_requests": r"Successful requests:\s*(\d+)",
        "failed_requests": r"Failed requests:\s*(\d+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            val = match.group(1)
            metrics[key] = float(val) if "." in val else int(val)
    return metrics


def parse_result_json(data):
    metrics = {}
    for src_key, dst_key in JSON_TO_METRIC_KEYS.items():
        if data.get(src_key) is not None:
            metrics[dst_key] = data[src_key]
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Run single benchmark profile")
    parser.add_argument("--model", required=True, help="Model name (as served by vllm)")
    parser.add_argument("--tokenizer", required=True, help="Tokenizer path")
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--output-len", type=int, required=True)
    parser.add_argument("--num-prompts", type=int, required=True)
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-concurrency", type=int, default=None)
    parser.add_argument("--num-warmups", type=int, default=4)
    parser.add_argument("--result-dir", default=None, help="Directory for benchmark artifacts")
    parser.add_argument("--extra-args", default="", help="Extra CLI args string (shlex-parsed)")
    args = parser.parse_args()

    result = {
        "name": args.profile_name,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "num_prompts": args.num_prompts,
        "status": "FAIL",
        "metrics": {},
        "error": None,
        "raw_output": None,
    }

    out_dir = args.result_dir or tempfile.mkdtemp(prefix=f"vllm-bench-{args.profile_name}-")
    os.makedirs(out_dir, exist_ok=True)
    result_file = os.path.join(out_dir, f"{args.profile_name}-bench-result.json")

    cmd = [
        "vllm", "bench", "serve",
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--backend", "openai-chat",
        "--model", args.model,
        "--tokenizer", args.tokenizer,
        "--dataset-name", "random",
        "--endpoint", "/v1/chat/completions",
        "--ignore-eos",
        "--trust-remote-code",
        "--random-input-len", str(args.input_len),
        "--random-output-len", str(args.output_len),
        "--num-prompts", str(args.num_prompts),
        "--num-warmups", str(args.num_warmups),
        "--percentile-metrics", "ttft,tpot,e2el",
        "--save-result",
        "--result-dir", out_dir,
        "--result-filename", os.path.basename(result_file),
    ]
    if args.max_concurrency is not None:
        cmd.extend(["--max-concurrency", str(args.max_concurrency)])
    if args.extra_args:
        cmd.extend(shlex.split(args.extra_args))

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        output = proc.stdout + proc.stderr
        result["raw_output"] = output[-2000:]

        if proc.returncode != 0:
            result["error"] = f"vllm bench serve exited with code {proc.returncode}"
            print(json.dumps(result))
            return 1

        metrics = {}
        if os.path.isfile(result_file):
            with open(result_file, encoding="utf-8") as f, contextlib.suppress(json.JSONDecodeError):
                metrics = parse_result_json(json.load(f))

        if not metrics:
            metrics = parse_bench_output(output)
        result["metrics"] = metrics

        completed = metrics.get("completed_requests")
        failed = metrics.get("failed_requests", 0)
        if completed is None or completed != args.num_prompts or failed != 0:
            result["error"] = (
                f"Incomplete requests: completed={completed}/{args.num_prompts}, failed={failed}"
            )
        elif "throughput_req_s" not in metrics and "throughput_tok_s" not in metrics:
            result["error"] = "Benchmark finished but throughput metrics were not parsed"
        else:
            result["status"] = "PASS"
    except subprocess.TimeoutExpired:
        result["error"] = "Benchmark timed out after 900s"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"

    print(json.dumps(result))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
