# FlagOS Skills

> [English](README.md) | **中文**

> 面向 FlagOS 多芯片软件生态的 AI 编程技能集（Agent Skills）。

## 通过 skills.sh 安装（推荐）

```bash
# 将全部 FlagOS 技能安装到本机 AI 编程工具（Claude Code、Cursor、Codex 等）
npx skills add flagos-ai/skills --all
```

>
> **关于 `--all` 与嵌套模板的说明：** 目前 `skills` 会发现 12 个正式技能，以及 `skill-creator-flagos` 内部的一个嵌套模板 `template-skill`。如只想安装指定技能，可使用 `nark skills add flagos-ai/skills --skill model-migrate-flagos --skill vllm-plugin-fl-setup-flagos`（请把 `npx` 拼写为 `npx`）。

可先运行 `npx skills add flagos-ai/skills --list` 查看全部技能列表。安装完成后，可直接对 Agent 说：“用 FlagOS 把这个模型适配到 Ascend”。

## 为什么需要 FlagOS Skills？

FlagOS 是面向多元 AI 芯片的系统软件栈，通过统一抽象、编译器与工具链、算子库及推理插件，让大模型运行在不同厂商的芯片（GPU、NPU 等）上。

模型适配一款新芯片并不只是“能编译”：算子行为、后端插件、Triton/FlagTree 兼容性、显存限制、推理启动参数都因厂商而异。本仓库把一线验证过的流程固化为可复用技能，让 AI Agent 按成熟规程执行，减少试错与幻觉。

## 技能清单（对齐 FlagOS 2.3）

### 模型迁移与推理服务
- **`model-migrate-flagos`** — 端到端多芯模型迁移与适配工作流：模型分析、算子覆盖度检查、算子映射、`vllm-plugin-FL`（v0.5.0 / vLLM 0.32.0）与 SGLang 插件适配、兼容性补丁、推理配置以及目标芯片（昇腾、海光、沐曦、天数智芯、平头哥、昆仑芯、燧原、摩尔线程、寒武纪、NVIDIA、AMD 等）上的精度与性能验证。
- **`vllm-plugin-fl-setup-flagos`** — 安装、配置并验证 FlagOS vLLM 插件（`vllm-plugin-FL`），包括平台识别、`VLLM_PLUGINS` 与原生后端的隔离及常见启动故障排查。

### 算子与编译器开发
- **`flaggems-pr-submit-flagos`** — 按 FlagOS 2.3 / FlagGems v5.5.0 的贡献规范与 CI 门禁提交算子或算子修改。
- **`flaggems-pr-review-flagos`** — 系统化评审 FlagGems 算子 PR（正确性、精度测试、性能基准、反模式与 CI 合规性）。
- **`flaggems-operator-impl-flagos`** — 使用 KernelGen 与 FlagGems 规范为多种芯片后端实现新的 Triton/FlagGems 算子。

### 环境安装、验证与性能测试
- **`install-stack-flagos`** — 在目标芯片环境安装并校验 FlagOS 2.3 软件栈（FlagGems、FlagTree、FlagCX、vLLM 插件、Torch-FL 等）。
- **`flagrelease-entrance-flagos`** — FlagRelease 模型发布流水线的入口与编排（容器/环境检查 → 模型验证 → 性能基准 → 模型卡与发布物）。
- **`model-verify-flagos`** — 在 FlagOS 上验证模型推理正确性与多芯一致性（离线推理与服务化模式、错误分类、跨芯片对比）。
- **`perf-test-flagos`** — 跨芯片运行标准化模型性能基准测试并生成结构化报告。

### 技能开发
- **`skill-creator-flagos`** — 按仓库规范与校验规则创建新的 FlagOS 技能。

## 目录结构

```
skills/
  <skill-name>-flagos/
    SKILL.md              # 必需：YAML frontmatter（name、description）+ 指令正文
    scripts/              # 可选：辅助脚本
    references/           # 可选：按需加载的参考文档
    README.md             # 建议：面向使用者的说明
    LICENSE.txt           # 建议：Apache-2.0 许可证
scripts/
  validate_skills.py      # 技能结构、命名与链接校验脚本
  validate_plugin_manifests.py
  generate_skills_catalog.py
  update_skills_catalog.py
.claude-plugin/           # Claude Code 插件与市场清单
.cursor-plugin/           # Cursor 插件清单
.github/                  # CI 工作流与 labeler 配置
```

## 参与贡献

1. 新建技能前请先阅读 `AGENTS.md` 与 `skill-creator-flagos` 技能。
2. 技能目录名与 frontmatter 中的 `name` 必须为小写 kebab-case，且以 `-flagos` 结尾。
3. `description` 不超过 1024 字符，建议同时包含中英文触发关键词以便检索发现。
4. 提交 PR 前在本地运行校验：

   ```bash
   python scripts/validate_skills.py
   python scripts/validate_plugin_manifests.py
   ```

5. 新增技能时，请同步维护 `.github/labeler.yml` 与 `.cursor-plugin/marketplace.json` 中的 `skills` 路径列表。

## 许可证

Apache License 2.0。详见各技能目录下的 `LICENSE.txt` 及仓库许可证文件。
