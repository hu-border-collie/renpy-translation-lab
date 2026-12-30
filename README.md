<img src="gui_qt/resources/branding/app-icon.png" alt="Ren'Py Translation Lab 图标" width="96" height="96">

# Ren'Py Translation Lab

面向视觉小说（以 Ren'Py 为主生产支持，底层具备 Engine Adapter 扩展架构）的翻译工作台：Gemini Batch 作业流、上下文增强、轻量 RAG 记忆层，以及写回前安全校验。

**最新稳定发行版是 v1.0.0；`main` 是后续开发线。** `main` 已包含尚未发布的改进，项目版本号会在下一次正式发行时统一更新；需要可复现的稳定版本请使用 `v1.0.0` tag。GUI 是普通用户的推荐入口；CLI 是 Agent、脚本、CI 与高级用户的自动化事实来源。正式交付为源码安装运行，暂无零配置安装包。版本变化见 [CHANGELOG.md](CHANGELOG.md)。

## 这是什么

- **GUI**（`python -m gui_qt`）：普通用户的推荐入口，覆盖项目准备、翻译、检查、问题处理和安全写回。
- **Batch CLI**（`gemini_translate_batch.py`）：Agent 与自动化主路径，覆盖 `build / submit / status / probe / download / check / apply / split / repair` 等。
- **统一翻译（GUI/CLI）**：先选主模型（ModelProfile），再选执行方式（同步 / Gemini Batch）；同一模型与凭据可切换策略而不复制配置。CLI 用 `gemini_translate_batch.py sync-start --profile <ID>` / `build --profile <ID>`，模型与阶段路由在 GUI「设置 → 模型与供应商」或 `profiles-*` 命令维护。
- **RPG Maker MV**：在已核对的核心与插件范围内，完成文本覆盖审阅后，可用 Gemini 直连 Batch 或耐久 Sync 写入独立副本。见 [MV 首期支持矩阵](docs/rpgmaker_mv_sync.md#首期支持矩阵)和[三场景原生验收报告](docs/plans/issue-567-a4-native-acceptance-2026-12-20.md)。
- **多项目后台队列与任务中心（Ren'Py）**：支持 `project-run-config` 单次隔离运行与 `queue-*` SQLite WAL 持久化后台队列；可在 GUI 项目列表多选入队，并在页眉「任务中心」（`Ctrl+Shift+Q`）跟踪预处理、串行耐久 Sync、批量检查与统一费用预算（全程不写回）。
- **同步 CLI**（`gemini_translate.py`，兼容入口）：保留可用，但不再持久化可恢复 run；新任务请使用耐久 `sync-start` → `check <RUN>` → `apply <RUN>`，详见 [同步翻译工作流](docs/sync_workflow.md)。
- **上下文**：glossary / macro setting、RAG（`context_engine/rag_memory.py`）、可选 Story Memory（`context_engine/story_memory.py`）。
- **共用 runtime**（`translator_runtime.py`）：配置、SDK、校验、响应解析与文件处理。
- **可选分析**（`extract_relations.py` / `relation_analyzer/`）：关系与语义分析。
- **可独立使用的 CLI**：不安装 GUI 依赖时，Agent、脚本和高级用户仍可完成全部核心工作流。

使用前请了解下方[支持范围](#支持范围)；实测证据按 [Provider Smoke Matrix](docs/provider_smoke_matrix.md)列明的环境和日期解释。

首次使用请按角色选择 [GUI 快速开始](docs/quickstart_gui.md) 或 [Agent / CLI 快速开始](docs/quickstart_agent.md)。完整 GUI 说明与写回安全边界见 [GUI 工作台](docs/gui_workbench.md)；修改仓库前请阅读 [AGENTS.md](AGENTS.md) 与 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 核心能力

- 扫描 `game/tl/<language>/`（默认 `schinese`），抽取待译条目并跳过 `old`（底层具备通用 Engine Adapter 架构，已交付 TyranoScript V600+ 原生 catalog 写回与审计验证）。
- 按配置预处理项目（脚本提取、`tl` 模板生成）。
- 构造带 glossary、macro setting、RAG 与可选 Story Memory 的请求。
- 完整 Batch 异步流程，以及 `check` / `apply` / `repair` 写回闸门（`apply` 默认只接受最近一次 `safe` check）。
- 订正、关键词候选提取，以及独立关系 / 语义分析工作流。
- Batch、同步翻译、订正与最终审校共享统一质量 finding schema（`quality_findings.jsonl` + `quality_gate`），机械规则集中维护在 `quality_review/translation_quality.py`。
- 支持大规模耐久运行预算自动评估与可恢复有限并发（`--max-in-flight` / `--allow-segmented-run`），以及 Ren'Py 多项目持久化后台队列（预处理、串行耐久 Sync 与显式检查，全程禁写回）。

## 快速开始

| 目标 | 从这里开始 |
|---|---|
| 通过图形界面完成第一次翻译 | [GUI 快速开始](docs/quickstart_gui.md) |
| 让 Agent 或脚本通过 CLI 操作 | [Agent / CLI 快速开始](docs/quickstart_agent.md) |
| 查完整 Batch 命令与恢复流程 | [Batch 工作流与安全检查](docs/batch_workflows.md) |
| 使用同步执行并审查后写回（支持完整项目耐久执行） | [同步翻译工作流](docs/sync_workflow.md) |
| 翻译 Twine／SugarCube 单文件 HTML | [SugarCube 的 CLI 入口](docs/quickstart_agent.md#sugarcube-单文件-html) · [GUI 操作](docs/gui_workbench.md#主流程) |
| 多项目后台队列与隔离运行（Ren'Py） | [CLI 队列与隔离运行](docs/quickstart_agent.md#renpy-持久化后台队列718) · [项目总表与 GUI 入队](docs/games_registry.md#图形界面) |
| 选择模型与执行方式、跑四类 smoke | [Provider / 执行策略 Smoke Matrix](docs/provider_smoke_matrix.md) |
| 修改本仓库代码或文档 | [AGENTS.md](AGENTS.md) → [CONTRIBUTING.md](CONTRIBUTING.md) |

### 选择模型与执行方式

1. **主模型（ModelProfile）**：在 GUI 左导航「翻译」页首选择；Provider 连接、模型、能力覆盖与阶段路由在「设置 → 模型与供应商」维护。
2. **执行方式（ExecutionStrategy）**：该 profile 支持「同步」或「Gemini Batch」；不支持的组合会禁用并给出缺失能力说明。
3. **CLI 对等**：`--profile` 选择本次运行的主模型（`sync-start --profile` / `build --profile`）；`profiles-show / profiles-validate / profiles-set-default / profiles-set-route` 用于查看与修改配置；`translate-preflight` 在不调用 Provider 的前提下预览条目、chunk、上下文来源、成本 / coverage / 已有质量摘要与风险。
4. **旧配置**：仍使用旧 `sync.*` / `batch.model` 的项目行为不变；迁移说明见 [模型配置迁移](docs/model_config_migration.md)。

### 安装基础环境

发行版可从 [GitHub Releases](https://github.com/hu-border-collie/renpy-translation-lab/releases) 下载 `source.zip` 并按随附 SHA-256 校验；也可克隆对应 tag。

```bash
git clone https://github.com/hu-border-collie/renpy-translation-lab.git
cd renpy-translation-lab
git checkout v1.0.0          # 使用最新稳定发行版；要跟随 main 时省略此行
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

GUI 还需安装可选依赖并从模块入口启动：

```powershell
python -m pip install -r requirements-gui.txt
python -m gui_qt
```

可复现安装与哈希锁见 [依赖输入与哈希锁](docs/dependencies.md)。无论使用 GUI 还是 CLI，都应先运行环境检查；Batch 只有最近一次 `check` 对当前结果给出 `writeback_gate.decision=allow` 时才允许 `apply`。

## 支持范围

本项目面向熟悉游戏目录、能够准备独立工作副本并按检查结果处理问题的使用者，正式交付方式是源码安装运行。
稳定 tag 的能力以该 tag 的手册为准；`main` 的引擎、入口和未验边界以[Engine Adapter](docs/engine_adapter.md)及专题手册为准。

- SugarCube 支持 Twine 2 导出的 **SugarCube 2.37.3** 单文件 HTML，覆盖静态正文与受支持的选项和分支。完成覆盖审阅后，可走耐久 Sync 或 Gemini Batch。GUI 在「翻译」页可进入 Batch 离线预检和分包管理。通过 `check` 并核对绑定预览后，`apply` 生成独立译版 HTML。 [SugarCube 工作流](docs/sync_workflow.md#sugarcube-单文件-html)
- 一键安装、零配置发行、完整游戏解包／重打包和 Excel／HTML 协作流不在当前交付范围。
- RAG、Story Memory 与 Project Analysis 是按需使用的上下文能力；现有工具和实验不等于完整自动图谱或超大项目多波次生产方案。
- 写回前的结构检查与译文语义、字体／排版、原生游玩分别验收。初译输出应经过机械检查和语义审阅后再交付。
- 开发中使用 AI 辅助；功能取舍、验证与集成由维护者负责，目前不承诺及时处理所有 issue 或长期兼容维护。

具体安装、凭据与数据发送边界见[安装与配置](docs/setup.md#数据与凭据边界)。
早期项目状态和烟测摘要保留在[历史项目说明](docs/archive/project_notes.md)，不作为当前支持清单。

## 文档

- [文档地图](docs/README.md)：按使用任务查安装、配置、GUI、翻译、上下文与用量手册。
- [架构概览](docs/architecture.md)与[代码路径索引](docs/code_paths.md)：修改代码时定位核心包、GUI 所有权和测试入口。
- [当前工作与技术合同](docs/plans/README.md)：查开放任务、条件候选和稳定合同；已收口实验与旧研究见[历史资料](docs/archive/README.md)。

## 安全提示

执行任何会修改项目文件的操作前，请先备份，并优先在副本上测试。Batch 的 `writeback_gate.decision=allow` 只表示当前结果满足结构性写回合同，不代表译文已经达到交付质量；`quality_gate` 会给出机械质量报警，写回后仍须处理报警并做人工/LLM 语义审校。不要把 API key、本地配置、私有游戏脚本、batch 结果或日志提交到公开仓库。数据与凭据细节见[安装与配置](docs/setup.md#数据与凭据边界)。
