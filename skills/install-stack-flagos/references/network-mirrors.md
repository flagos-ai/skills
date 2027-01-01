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

# Network & Mirror Configuration

When running in China mainland, direct access to GitHub and PyPI may be slow or
blocked. Use `scripts/detect_network.py` inside the container to detect network
reachability.

## Detection JSON Schema

`scripts/detect_network.py` prints a nested JSON object — read these exact keys
(there are no top-level `GITHUB_PREFIX` or `PIP_INDEX` keys in the JSON):

```json
{
  "github": {
    "direct_reachable": true,
    "use_mirror": false,
    "prefix": "https://github.com"
  },
  "pypi": {
    "direct_reachable": true,
    "use_mirror": false,
    "index_flag": ""
  }
}
```

Extract into host shell variables before running `docker exec`:

```bash
export GITHUB_PREFIX=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["github"]["prefix"])' "$NET_JSON")
export PIP_INDEX=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["pypi"]["index_flag"])' "$NET_JSON")
```

## GitHub Prefix

| Scenario | `github.prefix` value |
|----------|----------------------|
| Direct OK | `https://github.com` |
| Mirror needed | `https://ghfast.top/https://github.com` |

Usage: `git clone ${GITHUB_PREFIX}/<org>/<repo>` (works for `flagos-ai` and `vllm-project`).

## PyPI Index Flag

| Scenario | `pypi.index_flag` value |
|----------|------------------------|
| Direct OK | *(empty string)* |
| Mirror needed | `-i https://pypi.tuna.tsinghua.edu.cn/simple` |

Usage: `python3 -m pip install ${PIP_INDEX} <build-tool-package>`.

## FlagOS PyPI (for FlagTree wheels)

Always use the FlagOS hosted PyPI simple index for FlagTree 0.8.0 wheels, regardless
of public PyPI mirror choice (`select_flagtree_wheel.py` already outputs full `pip_args`):

```text
--index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple --trusted-host=resource.flagos.net --no-deps
```

Note: the FlagOS hosted index contains FlagTree and `flag_gems` wheels, but does
**not** currently host vLLM 0.32 wheels or `vllm-plugin-fl` 0.5.0 wheels — install
those from official/vendor wheels or pinned git tags.

## Rules

Every command that accesses GitHub or PyPI MUST:
1. Use the selected mirror/proxy prefix or pip index flag.
2. Have a timeout (no hanging on bad network).
3. Report whether a failure is network-related or a real build/package incompatibility.
