<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->


# Benchmark Profiles and Metric Mapping

Default 5-profile matrix for FlagOS 2.3 (`vllm bench serve`, SGLang profiles are separate).

## Default Profiles

| Profile | Input Len | Output Len | Num Prompts | Default Max Concurrency | Purpose |
|---|---|---|---|---|---|
| `short_prefill_short_decode` | 256 | 128 | 100 | 32 | Latency-sensitive chat |
| `long_prefill_short_decode` | 4096 | 128 | 100 | 32 | Summarization / RAG prefill |
| `short_prefill_long_decode` | 256 | 1024 | 100 | 32 | Long-form decode |
| `long_prefill_long_decode` | 4096 | 1024 | 100 | 32 | Heavy workload |
| `high_concurrency` | 1024 | 512 | 500 | 64 | Throughput under load |

## Command Template

`run_benchmark.py` builds the following vLLM 0.32-compatible command:

```bash
vllm bench serve \
    --host 127.0.0.1 --port 8000 \
    --backend openai-chat --endpoint /v1/chat/completions \
    --model <served_model_id> --tokenizer <model_path> \
    --dataset-name random --ignore-eos --trust-remote-code \
    --random-input-len <INPUT_LEN> --random-output-len <OUTPUT_LEN> \
    --num-prompts <NUM_PROMPTS> --num-warmups 4 \
    --max-concurrency <MAX_CONCURRENCY> \
    --percentile-metrics ttft,tpot,e2el \
    --save-result --result-dir <OUT_DIR> --result-filename <profile>-bench-result.json
```

Notes for vLLM 0.32:

- `--percentile-metrics ttft,tpot,e2el` is explicit because vLLM's default is
  `ttft,tpot,itl` — without `e2el`, E2EL percentile lines are not printed (and only
  present in saved JSON if computed). Explicit flag covers both JSON and text output.
- For completions endpoint benchmarking, pass
  `--extra-args "--backend openai --endpoint /v1/completions"` (note `shlex.split` is
  used so quoted values in extra args are preserved).

## Metric Mapping

| Skill metric key | Saved JSON field (vLLM 0.32) | Stdout line label |
|---|---|---|
| `throughput_req_s` | `request_throughput` | `Request throughput (req/s)` |
| `throughput_tok_s` | `output_throughput` | `Output token throughput (tok/s)` |
| `ttft_mean_ms` / `ttft_p99_ms` | `mean_ttft_ms` / `p99_ttft_ms` | `Mean TTFT (ms)` / `P99 TTFT (ms)` |
| `tpot_mean_ms` / `tpot_p99_ms` | `mean_tpot_ms` / `p99_tpot_ms` | `Mean TPOT (ms)` / `P99 TPOT (ms)` |
| `latency_mean_ms` / `latency_p99_ms` | `mean_e2el_ms` / `p99_e2el_ms` | `Mean E2EL (ms)` / `P99 E2EL (ms)` |
| `completed_requests` | `completed` | `Successful requests` |

A profile passes only when `completed == num_prompts`, `failed == 0`, return code is 0
and throughput is present.

## Customization

- `--max-concurrency` on `run_all_benchmarks.py` overrides concurrency for all 5 profiles.
- `--extra-args` forwards additional `vllm bench serve` flags (e.g. `--request-rate 8`,
  `--seed 0`, `--temperature 0`).
- Keep model weights, precision, TP, concurrency and random lengths fixed when comparing
  native vs FL or release-to-release performance (see FEP-0140 benchmark guidance).
