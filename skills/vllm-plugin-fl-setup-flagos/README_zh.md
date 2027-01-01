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

# vllm-plugin-fl-setup-flagos：vLLM-Plugin-FL 环境搭建技能

`vllm-plugin-fl-setup-flagos` 用于在多种国产/主流加速卡后端上安装和配置 **vLLM-Plugin-FL**，
已升级到 **FlagOS 2.3 GA** 基线。

## FlagOS 2.3 版本基线

- **主线：** vLLM `0.32.0` + `vllm-plugin-FL` tag `v0.5.0`
- **副线：** vLLM `0.24.0` + `vllm-plugin-FL` tag `v0.3.1`（2.3 跳过 0.28）
- **配套组件：** FlagGems `v5.5.0`、FlagTree `0.8.0`（Ascend 为 triton3.5 后缀，主流其他后端为 triton3.6）、
  可选 FlagCX `v0.15.0`，以及 vLLM 0.32 显式融合算子所需的 FlagGems-vllm `v0.3.0`。

## 相比旧版的关键修正

- 移除过时的 vLLM `0.13.0` 锁定，改为 2.3 双版本线。
- 插件安装统一 `--no-deps`，不再执行 `pip install -r requirements.txt`（v0.5.0 tag 下该文件不存在）。
- FlagTree 从 `0.4.x` 升级为经 FlagOS PyPI 实际索引核对的 `0.8.0` wheel。
- FlagCX 升级为 `v0.15.0` 仓库根目录一键安装，使用规范 adaptor（如 `iluvatar`、`du`、`klx`、`tsm`）。
- 明确原生基线与插件基线的隔离方式：原生基线 `VLLM_PLUGINS=""`，插件基线 `VLLM_PLUGINS=fl`。
- 优先复用容器内已匹配的 vLLM 与 PyTorch，避免 pip 依赖解析覆盖厂商运行时。

## 文件说明

- `SKILL.md` — 安装、配置与推理验证主流程
- `references/npu.md` — 昇腾后端 2.3 补充说明
- `references/iluvatar_gpu.md` — 天数智芯后端 2.3 补充说明
- `references/mthreads_gpu.md` — 摩尔线程（MUSA）后端 2.3 补充说明

## 本地校验

在仓库根目录执行：

```bash
python3 scripts/validate_skills.py skills/vllm-plugin-fl-setup-flagos
```
