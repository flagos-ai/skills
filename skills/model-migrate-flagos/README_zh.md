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


# model-migrate-flagos：vLLM-Plugin-FL 模型迁移与使能技能

本技能用于在 **FlagOS 2.3** 的 **vllm-plugin-FL** 上使能并验证新模型或 Day0 模型。

## 目标基线

- **主线（默认）：** vLLM `0.32.0` + `vllm-plugin-FL` tag `v0.5.0`
- **副线（用户明确要求时）：** vLLM `0.24.0` + `vllm-plugin-FL` tag `v0.3.1`

## 相对旧版（vLLM 0.13.0）的核心升级

1. **上游原生优先，不再整文件照搬模型：** v0.5.0 明确“vLLM 0.32.0 与 Transformers 5 原生模型不在插件中重复实现”。
   - Track A（默认）：模型已在目标 vLLM 中原生支持时，只修改算子分发（dispatch）、FlagGems/FlagGems-vllm 算子覆盖、量化/OOT 或厂商补丁。
   - Track B（确需覆盖时）：最小化子类放在 `vllm_fl/models/`，在 `register_model()` 中按模型架构或特定厂商窄化注册。
2. **修正 E2E 假基线问题：** 旧版 `serve.sh` 在本地插件侧硬编码 `VLLM_FL_PREFER_ENABLED=false`，实际对比的是“原生 vs 原生”。现在原生基线统一 `VLLM_PLUGINS=""`，插件侧 `VLLM_PLUGINS=fl`。
3. **移除危险的自动清卡指令：** 删除 `nvidia-smi | xargs kill -9` 和批量 `pkill` 指引，改为查询占用、指定空闲卡或征求用户确认后仅按 PID 停止自有进程。
4. **上游源码固定 tag：** 克隆 `v0.32.0` / `v0.24.0` 精确 tag，不再拉取浮动 master。
5. **测试与压测对齐 2.3：** 接入官方 `tools/adaptation-gate-cases`、`tools/operator_profile` 和 FEP-0140 的 `vllm bench serve` 模式；`validate_migration.py` 默认按目标版本检查（不再拿 0.13 缺失 API 误报新接口）。

旧的 P1–P13 0.13.0 补丁目录保留在 `references/compatibility-patches.md` 中，仅作历史存档，顶部已加明确禁用警示。

## 文件结构

- `SKILL.md` — 入口说明、Track 决策表与故障排查
- `references/procedure.md` — 11 步迁移/使能与验证流程
- `references/operational-rules.md` — 资源安全、环境隔离与排障规则
- `references/compatibility-patches.md` — 2.3 兼容说明 + 0.13.0 历史补丁存档
- `scripts/` — 静态校验、起服、请求、压测与 E2E 对比脚本

## 本地校验

在仓库根目录执行：

```bash
python3 scripts/validate_skills.py skills/model-migrate-flagos
bash -n skills/model-migrate-flagos/scripts/*.sh
python3 skills/model-migrate-flagos/scripts/validate_migration.py --help
```
