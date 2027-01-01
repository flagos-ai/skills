#!/usr/bin/env python3

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run offline vLLM inference and write a clean JSON result file.

Run INSIDE the container. Writes JSON to --output (never mixes vLLM logs into JSON).
Exit code 0 on PASS, 1 on FAIL.
"""

import argparse
import json
import os
import sys
import time
import traceback


def main():
    parser = argparse.ArgumentParser(description="Offline vLLM inference smoke check")
    parser.add_argument("--model", required=True, help="Model path or HF/ModelScope ID")
    parser.add_argument("--tp", type=int, default=1, help="tensor_parallel_size")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--output", required=True, help="JSON output file path (inside container)")
    args = parser.parse_args()

    result = {
        "phase": "offline",
        "status": "FAIL",
        "model": args.model,
        "tp": args.tp,
        "vllm_plugins": os.environ.get("VLLM_PLUGINS", "<unset>"),
        "use_flaggems": os.environ.get("USE_FLAGGEMS", "<unset>"),
        "flagcx_path": os.environ.get("FLAGCX_PATH", "<unset>"),
        "outputs": [],
        "output_sample": "",
        "error": "",
        "traceback": "",
    }
    start = time.time()
    llm = None
    try:
        from vllm import LLM, SamplingParams

        kwargs = {
            "model": args.model,
            "tensor_parallel_size": args.tp,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "trust_remote_code": args.trust_remote_code,
            "enforce_eager": args.enforce_eager,
        }
        if args.max_model_len:
            kwargs["max_model_len"] = args.max_model_len

        llm = LLM(**kwargs)
        prompts = ["Hello, my name is", "Give one short fact about Beijing."]
        outputs = llm.generate(
            prompts,
            SamplingParams(max_tokens=args.max_tokens, temperature=0.0),
        )
        texts = [o.outputs[0].text for o in outputs]
        result["outputs"] = [
            {"prompt": p, "text": t} for p, t in zip(prompts, texts)
        ]
        result["output_sample"] = texts[0][:500] if texts else ""
        non_empty = any(t and t.strip() for t in texts)
        result["status"] = "PASS" if non_empty else "FAIL"
        if not non_empty:
            result["error"] = "All generations were empty"
    except Exception as exc:
        result["status"] = "FAIL"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-4000:]
    finally:
        result["duration_s"] = round(time.time() - start, 2)
        llm = None
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel
            destroy_model_parallel()
        except Exception:
            pass

    out_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, out_path)

    print(f"offline status={result['status']} written to {out_path}", file=sys.stderr)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
