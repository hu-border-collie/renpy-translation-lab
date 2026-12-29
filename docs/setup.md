# 安装与本地配置

RPG Maker MV 的自动识别、独立源／目标和核心／插件窗口配置见 [MV Batch / 耐久 Sync](rpgmaker_mv_sync.md)。GUI 选目录会识别 MV 并打开相应准备入口；CLI 缺少 `engine` 时也可按 `game_root` 识别，无 MV 标记时保持 Ren'Py 行为。MV 翻译可选择 Gemini Batch 或耐久 Sync，不适用下面的 Ren'Py prepare / TL 模板步骤。

文档地图：[docs/README.md](README.md)

本文档承接根目录 `README.md` 中会拖慢阅读节奏的本地配置、项目目录和 Ren'Py SDK 细节。

## 本地配置文件

工具级配置放在**工具仓库根目录**（与脚本同级；不会回退到上一级 `data/`）：

- `api_keys.example.json` -> `api_keys.json`
- `translator_config.example.json` -> `translator_config.json`

`game_root` / `workspace_root` 须显式配置；未配置时不会把工具父目录当成默认项目或工作区。GUI 用「创建 / 接入工作区…」预览并写入总表后，才会保存 `workspace_root`；CLI 可用 `python -m execution.games_registry --workspace <path> setup`。Batch 日志在工具根下的 `logs/`。

项目资产放在当前 `game_root`（通常就是游戏的 `work` 目录）：

- `glossary.example.json` -> `<game_root>/glossary.json`
- `macro_setting.example.md` -> `<game_root>/macro_setting.md`
- 模型调用后会生成 `<game_root>/translation_usage/usage_ledger.json`，这是按项目隔离的本地运行状态，不应提交；详见 [实际模型用量账本](model_usage_ledger.md)。

这些文件通常包含 API key、本地游戏路径、项目私有术语或剧情设定，不应提交到公开仓库。

说明：

- `api_keys.json` 保存 Gemini API Key；旧的 `batch_size/max_chars` 等字段仍兼容，但不再推荐写在这里。
- `translator_config.json` 保存**工具级**设置：可选 `workspace_root`（多项目工作区，须显式指定）、当前 `game_root`、模型、include 过滤、同步 / Batch 分块参数，以及 RAG / 原文索引 / 项目分析开关的**全局默认值**（当前项目尚未写过项目文件时使用）。可选 `model_catalog.gemini` / `model_catalog.gemini_embedding` 用于扩展内置模型列表；可选 `rotation` 控制 API Key / 模型轮换（见下文）。
- **按项目生效**的批量上下文开关见下一节 `project_context_settings.json`。
- `glossary.json` 通常包含项目私有术语；不存在时脚本会退回内置默认术语规则。`translator_config.json` 的 `glossary_file` 应指向当前项目的文件。
- `macro_setting.md` 往往包含剧情、角色口吻、世界观约束，可供 Batch 的 `batch.macro_setting_file` 使用。
- GUI 切换项目时会把上述两个路径同步到当前 `work` 目录；纯 CLI 使用者若保留相对路径，请确保仓库根目录没有同名旧资产，或直接填写绝对路径，避免加载到其他项目的文件。

### 数据与凭据边界

- `api_keys.json`、系统凭据管理器和环境变量都只是**本机凭据存储位置**。模型调用时，认证信息仍会发送到对应供应商端点。
- Gemini Batch / 同步请求会把待译文本、提示词以及启用的 glossary、macro、RAG、Source Index、Story Memory 或 Project Analysis 上下文发送给 Google。本项目没有自建中转服务。
- LiteLLM 同步请求会按所选 Provider / API Base 把同类内容发送给实际模型供应商；本项目不提供自建 LiteLLM 代理。
- `logs/`、本地模型用量账本和项目上下文 store 可能包含私有脚本片段或模型输出，应与游戏源文件按同一敏感级别保管。

免费与付费账号的数据使用、日志、训练和保留政策可能不同，也会随供应商更新。发送敏感或受许可约束的游戏文本前，应确认自己拥有必要权限，并核对供应商当前条款；Gemini 可参考 [Additional Terms](https://ai.google.dev/gemini-api/terms) 与 [Data Logging and Sharing](https://ai.google.dev/gemini-api/docs/logs-policy)，LiteLLM 以实际 Provider 的政策为准。

## 项目级上下文开关

批量 **启用 RAG**、**启用原文索引**、**build 时自动暖库**，以及项目分析的 **启用** / **用于翻译** 开关跟随**当前游戏 work 目录**，不写进全局配置以免切换项目互相覆盖。

路径：

```text
<game_root>/project_context_settings.json
```

示例：

```json
{
  "schema_version": 1,
  "batch_rag_enabled": true,
  "batch_source_index_enabled": true,
  "batch_rag_bootstrap_on_build": true,
  "batch_project_analysis_enabled": true,
  "batch_project_analysis_inject_published_brief": false,
  "sync_source_index_enabled": false,
  "sync_project_analysis_inject_published_brief": false
}
```

行为：

- GUI「设置 · 上下文」保存时写入该文件；加载时按当前 `game_root` 读取。
- CLI 的 `load_batch_settings` 会在解析 `translator_config.json` 后套用该文件。
- 文件不存在时：回退到 `translator_config.json` 里 `batch.rag.enabled` / `batch.source_index.enabled` / `batch.rag.bootstrap_on_build` / `batch.project_analysis.enabled` / `batch.project_analysis.inject_published_brief` / `sync.source_index.enabled` / `sync.project_analysis.inject_published_brief`。
- 实现见 `foundation/project_context_settings.py`。
- 如果你不想使用 `api_keys.json`，也可以改用环境变量 `GEMINI_API_KEY`、`GEMINI_API_KEY_2`、`GEMINI_API_KEY_3`。
- 如果你不想使用 `translator_config.json`，也可以至少通过 `GAME_ROOT` 或 `SA_GAME_ROOT` 指向目标 `work` 目录。
- 也可以把 `.env.example` 复制为 `.env`，填写后供本地 shell/启动器加载；`.env` 只用于本机私有配置，不应提交。
- `.env` 不是必需文件；当前脚本不会自动加载 `.env`，默认复制并填写 `api_keys.json` / `translator_config.json` 即可使用。

## 游戏目录

脚本默认假设 `game_root` 指向某个游戏的 `work` 目录，典型结构如下：

```text
Game_Example/
├─ original/
├─ work/
│  └─ game/
│     └─ tl/
│        └─ <language>/   # 默认 schinese
└─ build/
```

当前版本的**模型生成目标只支持简体中文**（`generation.target_language=schinese`，可省略）。`tl_subdir` 与 `prepare.language` 只选择 Ren'Py 的 **TL 目录 / 模板语言**，不会让模型改翻日语或其他语言。自定义目录名（例如 `game/tl/japanese`）仍然可用，但写入的仍是简中译文；`doctor` 会提示目录语言与生成目标不同。

若把 `generation.target_language` 设为非 `schinese` 的值，Sync / Batch / 订正 / 关键词 / A/B 会在调用模型前以 `generation_target.unsupported` 失败。`generate-template` 仍按 `prepare.language` 调用 Ren'Py。

`doctor`、`build` 与 `generate-template` 会分别打印目录语言与生成目标，便于确认配置。

推荐先使用 Ren'Py SDK 生成标准 `tl/<language>` 模板。启用 `prepare` 后，工具会从选定的源 game 目录准备脚本，并调用 Ren'Py 生成或刷新模板。`prepare.source_game_dir` 留空时会自动选择，优先尝试含脚本或 RPA 的 `work/game`。相对路径以当前 work 为基准，示例配置使用 `../original/game` 优先选取原始副本。自动模板生成需要 Ren'Py SDK 或目标游戏自带的 Ren'Py launcher。如果已经有可用 TL 文件，缺少 SDK 时仍可直接处理现有 TL。

推荐用目标行保留原文的模板，之后再把目标行或 `new` 行替换成中文。不要用 Ren'Py 的 `--empty` 作为首选生成方式。若模板里已经是空目标（`e ""` / `new ""`）但上一行注释原文或 `old` 行仍有可译原文，扫描会把它们识别为待译并写回该空目标，而不会把空白项计为已完成。没有原文证据、或原文本身为空的目标既不是待译也不是已译。

**信任边界：** `translator_config.json` 是**可执行的本地配置**，不只是数据文件。`prepare.unpack_command` / `prepare.template_command` 会在准备阶段在本机运行。推荐使用 **argv 列表**；shell 字符串命令默认拒绝，只有显式设置 `prepare.allow_shell_commands: true` 后才允许（doctor / GUI 会标高风险）。不要加载来源不明的项目配置。

可以通过 `translator_config.json` 或环境变量 `RENPY_SDK_DIR` 指定 SDK 位置。**不会在加载配置或 prepare 时自动扫描磁盘**；只有用户主动操作才会搜索其它目录。

GUI **设置 → 项目 → Ren'Py SDK 目录** 提供：

- **查找 SDK**（主动）：仅在**已选工作区**与**当前项目**目录下扫描 `renpy-*-sdk` / SDK 入口 `renpy.py`（不扫描工具安装目录的上一级）；找到后写入配置字段（多结果时选择）
- **浏览…**（主动）：手动选择目录
- **下载推荐 SDK…**（主动确认）：仅从官方 `renpy.org` 下载本工具维护的固定推荐版 **8.5.3**；展示版本、URL、预计大小与 SHA-256；下载到临时文件校验后再安全解压。默认目标为 `<workspace>/renpy-8.5.3-sdk/`（可改）。失败不会破坏已初始化工作区

CLI：

```powershell
python -m execution.renpy_sdk_install show
python -m execution.renpy_sdk_install install --workspace path\to\RenPy_Workspace
# 默认目标：<workspace>/renpy-8.5.3-sdk/
# 省略 --workspace 时，默认目标为 <当前工作目录>/renpy-8.5.3-sdk/
# 可选：--target path\to\renpy-8.5.3-sdk --no-persist-config
```

字段留空则 `prepare.renpy_sdk_dir` 为空，需要 SDK 的模板生成会提示配置。示例：

```json
{
  "game_root": "C:/games/Game_Example/work",
  "tl_subdir": "game/tl/schinese",
  "prepare": {
    "enabled": true,
    "generate_template": true,
    "refresh_existing_template": true,
    "language": "schinese",
    "renpy_sdk_dir": "C:/RenPy/renpy-8.5.3-sdk",
    "template_command": [
      "{python_exe}",
      "{launcher_py}",
      "{base_dir}",
      "translate",
      "{language}"
    ],
    "allow_shell_commands": false
  }
}
```

如果还没有 `work/` 工作目录，但项目根下已有 `original/game`，可以先初始化 work 副本：

```bash
python gemini_translate_batch.py bootstrap-work
```

该命令仅在 `work/` 不存在或为空时执行，会把 `original/game` 全量复制到 `work/game/`。它不会生成 TL 模板，也不会调用 Gemini。若 `game_root` 当时指向项目根目录，命令结束后会尝试把 `translator_config.json` 里的 `game_root` 更新为 `work/`；使用 `--no-update-game-root` 可跳过这一步。

如果已有第三方汉化或非标准 TL 文件，建议先跑诊断：

```bash
python gemini_translate_batch.py doctor
```

`doctor` 只检查配置、SDK/launcher 和 TL 文件形态，不调用 Gemini，也不会写回 `.rpy`。当检测到缺少 `work/` 或 TL 模板时，它还会在 `Recommendations` 段提示先运行 `bootstrap-work` 或 `generate-template`。

## 运行模式

运行模式：同步执行与 Gemini Batch 都是一等入口，可在「模型与供应商」或 CLI `--profile` / ExecutionStrategy 中选择；旧配置（无 `model_routing`）保持原有默认行为不变。同步模式可显式选择 Gemini 原生调用或可选 LiteLLM 后端。同步模式的 `backend/model/chunk_size/max_source_chars/max_output_tokens/timeout_seconds/context_before/context_after/macro_setting_file` 和可选 RAG 滚动记忆都通过 `translator_config.json` 的 `sync` 配置读取。`timeout_seconds` 默认 120，允许 5–600 秒，表示单次模型请求上限而非整次任务总时限，并统一用于同步翻译、项目分析、关键词、订正、修补和 A/B 对比。LiteLLM 未安装或未启用时，不影响 Gemini Batch、doctor 或 GUI 启动。

`context_before`（默认 30）与 `context_after`（默认 10）是同步初译的局部前后文预算，与 Batch 默认对齐；上下文取当前文件的对白顺序，包含已译邻句。逐句独立的 translate 块不会被当成场景边界；多行翻译块或显式路线/场景标记仍会截断。同一请求里夹在待译句中间的已译邻句会进入 `CONTEXT BETWEEN`。`macro_setting_file`（默认 `macro_setting.md`，相对当前 work）存在时会把项目风格设定注入同步提示词；文件内容变化会反映到 manifest 指纹，旧预览将无法写回。

同步翻译、订正和关键词请求使用统一的命名对象合同（`translations` / `revisions` / `candidates`），并在 Provider 返回后统一校验 ID、字段与非空内容。已有裸数组结果仍可读取；新请求只生成命名对象。Gemini 原生使用 JSON schema；LiteLLM 根据显式 Provider 能力选择 strict JSON schema、JSON object 或 prompt-only JSON，所有策略最后都经过同一校验。缺失或无效 ID 只做定点重试，最终完整率与未解决项写入运行 manifest。完整行为见 [同步翻译工作流 · 模型结果合同与定点重试](sync_workflow.md#模型结果合同与定点重试)。

### 自定义 OpenAI 兼容 Provider（LiteLLM 同步）

LiteLLM 没有内置的 OpenCode Go 等第三方 OpenAI 兼容端点。任何提供 OpenAI 兼容 API 的服务（OpenCode Go、各类中转站、本地 vLLM / LocalAI 网关等）都可以通过 `sync.custom_litellm_providers` 注册，无需修改代码：

```json
{
  "sync": {
    "backend": "litellm",
    "model": "opencode-go/gpt-4o-mini",
    "custom_litellm_providers": [
      {
        "id": "opencode-go",
        "label": "OpenCode Go",
        "base_url": "https://opencode.ai/zen/go/v1",
        "models_url": "https://opencode.ai/zen/go/v1/models",
        "api_key_env": "OPENCODE_GO_API_KEY",
        "requires_key": true
      }
    ]
  }
}
```

字段说明：

| 项 | 必填 | 说明 |
|----|------|------|
| `id` | 是 | 模型前缀与密钥存储用户名；只能包含小写字母、数字、`-`、`_`，且不能与 LiteLLM 已知 provider 前缀（如 `openai`、`anthropic`、`deepseek` 等）冲突 |
| `label` | 否 | GUI 显示名称；留空使用 `id` |
| `base_url` | 是 | OpenAI 兼容端点（http/https），例如 `https://opencode.ai/zen/go/v1`；请求会逐请求透传为 LiteLLM 的 `api_base` |
| `models_url` | 否 | 模型列表端点；留空使用 `base_url + /models` |
| `api_key_env` | 否 | 环境变量名；仅当系统凭据管理器中未保存该 Provider 密钥时，后端读取该环境变量并**显式**传给请求，避免 LiteLLM 静默回退 `OPENAI_API_KEY` 把错误密钥发给第三方端点 |
| `requires_key` | 否 | 是否要求 API Key，默认 `true`。本地无鉴权的 vLLM / LocalAI 网关可设 `false`：模型列表与请求都不会要求或携带密钥 |

行为说明：

- 界面与配置中模型保持 `<id>/<模型>` 形式（如 `opencode-go/gpt-4o-mini`）；实际请求改写为 `openai/<模型>` + `api_base`，按请求传参，不使用进程级 `OPENAI_API_KEY` / `OPENAI_API_BASE` 环境变量。
- 密钥优先使用系统凭据管理器（GUI「管理密钥…」多 Key 对话框），与内置 provider 一致。
- 同步请求遇到 429 时可在**同一 Provider** 的已保存 Key 集合内有界尝试下一把，并只记录脱敏后缀；401/403 不轮换。该机制与 Gemini keyring 完全分离。
- 模型列表走 `GET {models_url}`（Bearer 认证），解析 OpenAI 风格 `{data:[{id:...}]}` 响应。
- `requires_key=true` 且 keyring 与 `api_key_env` 均无密钥时，请求会在发送前失败，杜绝 `OPENAI_API_KEY` 被静默发送到第三方端点。
- `requires_key=false` 或 `credential_ref.kind=none` 时，自定义端点请求不会携带环境中的 `OPENAI_API_KEY`；LiteLLM 的 openai 改写路径会显式留空 Authorization。
- 非法 `base_url`、非法字符或与内置前缀冲突的 `id` 会被拒绝；GUI 保存或 CLI 加载配置时均会报错。
- CLI 与 GUI 读取同一份 `translator_config.json` 配置。
- 自定义 OpenAI 兼容 Provider 默认使用 JSON object 模式；若端点忽略该参数，提示词仍要求 JSON，响应仍须通过统一合同校验。未知的非自定义 Provider 则保守降级为 prompt-only JSON，不会被假定支持严格 schema。

### 直连 OpenAI-compatible Provider（#431 S1）

不安装 LiteLLM 时，也可以在 `model_routing` 中使用 adapter `openai_compatible`，由标准库 HTTP 直接调用 Chat Completions：

初译、术语、订正、项目分析和显式 Sync 最终审校使用所选连接的凭据，不要求额外配置
Gemini Key。若阶段或冻结任务选择 Gemini，仍需对应 Gemini 凭据；Gemini Batch 的要求不变。
JSON object 模式的术语提示也会明确置信度是 0–1 的数字，字符串标签仍按无效结果处理。

```json
{
  "model_routing": {
    "schema_version": 1,
    "providers": {
      "openai": {
        "label": "OpenAI",
        "adapter": "openai_compatible",
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "models_url": "https://api.openai.com/v1/models",
        "credential_ref": {
          "kind": "keyring",
          "name": "openai",
          "env_name": "OPENAI_API_KEY"
        },
        "extra_headers": {}
      }
    },
    "profiles": {
      "openai-sync": {
        "label": "OpenAI Sync",
        "provider_id": "openai",
        "model": "gpt-4.1-mini",
        "params": {"temperature": 0.2, "max_output_tokens": 4096},
        "capability_overrides": {
          "structured_output": {"mode": "json_object"}
        }
      }
    },
    "defaults": {
      "primary_profile_id": "openai-sync",
      "execution_strategy": "sync"
    },
    "legacy_entrypoints": {"sync_profile_id": "openai-sync"}
  }
}
```

- Provider 连接字段：`base_url`（必填）、`models_url`（可选）、`credential_ref`（`none` / `env` / `keyring`）与 `extra_headers`（仅非敏感请求头；凭据必须走 `credential_ref`）。
- ModelProfile `params` 只接受白名单：`temperature`、`max_output_tokens`、`top_p`、`frequency_penalty`、`presence_penalty`、`seed`、`stop`、`timeout`。
- 结构化输出模式：`strict_json_schema` / `json_object` / `prompt_only_json`；未声明时直连 adapter 保守使用 `prompt_only_json`，Provider 返回“不支持 response_format”时按 `unsupported_capability` 失败，不会静默降级后宣称成功。
- 该模式用于 JSON 任务。项目分析的普通文本摘要显式请求 `text/plain`，会沿用同一连接而不发送 JSON `response_format`；这不是 JSON 能力失败后的静默降级。显式普通文本请求同时携带 JSON schema 会在调用前拒绝。
- GUI「设置 → 模型与供应商」提供内置供应商预设（OpenAI、OpenRouter、DeepSeek、xAI、Ollama、自定义）、额外请求头与结构化输出模式字段；预设只填充连接，不限制手填模型 ID。
- Profile 编辑区提供可搜索、可手填的模型下拉框，候选来自当前连接已配置的模型与内置列表；「刷新模型列表」只读请求供应商目录，并保留当前输入。OpenAI-compatible 请求 `models_url`（或 `base_url + /models`）；LiteLLM 生成连接复用已有的 OpenAI、Anthropic、OpenRouter、DeepSeek、xAI、Ollama 目录，或显式配置的目录地址，返回模型 ID 保留 LiteLLM 供应商前缀。显式地址优先，不自动转向其他地址或子集目录。未知连接未配置目录、加载失败或未收录时仍可手填模型 ID；供应商连接及新模型方案需先保存再刷新。CLI 等价命令为 `profiles-list-models --profile <ID> --output json`，失败返回稳定 `MODEL_CATALOG_*` / `CREDENTIAL_UNAVAILABLE` 机器码；只列目录，不生成、不重试、不改配置，LiteLLM 目录也无需导入其 SDK。
- 连接诊断复用 `profiles-probe` / GUI「测试所选 Profile 能力」：探测请求按 profile 声明的结构化输出模式发送 strict JSON schema 兼容样例，并区分鉴权、基本生成、结构化输出、reasoning 与 usage。
- 直连 adapter 与 Gemini Sync 都服务同步生成；显式把 `routes.final_review.strategy` 配为 `sync` 后，用 `final-review-run-sync` 逐 unit 审校（report-only，不写 `.rpy`）。未显式配置时不会跟随 `defaults.execution_strategy` 静默切换。Gemini Batch 仍要求 `gemini` adapter；旧配置迁移仍生成 `gemini_batch` 路由。

默认切块策略：

- 同步与普通 Batch 初译通过共享 `TranslationPlan` 固定分块，默认每个 chunk 最多 60 条、`max_source_chars=18000`；旧配置中的显式 `sync.chunk_size` / `sync.max_source_chars` 仍会被读取。
- 两种模式都会继续按源文本长度提前切块，避免单个请求输出过长。

当前模型选择说明：

- 为兼容现有项目，Batch / 同步默认模型目前仍是 `gemini-3.1-flash-lite`；默认值不等于长期推荐，正式运行前应检查模型生命周期、价格和当前 API 能力。
- **内置模型列表的单一源**是 `providers/gemini_model_catalog.py`（GUI 与 CLI 共用）。发版更新模型时优先改该文件。
- 内置文本模型候选已于 2026-11-02 按[官方模型目录](https://ai.google.dev/gemini-api/docs/models)补入 `gemini-4-argon`、`gemini-3.8-flash`；目录不代表当前账号可用性或本项目已完成真实翻译验收，也不会改写已保存的默认模型。
- **Gemini 在线目录**：在「设置 → 模型与供应商」选择 Gemini 模型方案后点击「刷新模型列表」，或运行 `python gemini_translate_batch.py profiles-list-models --profile <PROFILE_ID> --output json`。使用该连接的凭据引用，只读请求官方 `models.list`；生成方案按 `generateContent`、向量方案按 `embedContent` 筛选，自动读取分页，默认共用 15 秒超时、最多 10 页，不重试、不生成内容。启动或打开设置时不会自动联网；刷新成功后仍需明确选择并保存模型，失败时保留当前输入并允许手填 ID。该目录与旧页的静态 `model_catalog` 分开，不自动写回旧目录或启用模型轮换。
- **配置可扩展**：在 `translator_config.json` 增加 `model_catalog`，无需改代码即可把新模型 ID 加进下拉框与 CLI 轮换列表：

```json
{
  "model_catalog": {
    "gemini": ["gemini-experimental-foo"],
    "gemini_embedding": ["gemini-embedding-experimental"]
  }
}
```

- 旧配置路径：GUI「设置 → 模型」仅从下拉列表选择，自定义模型 ID 在「设置 → 高级 → 模型目录」编辑并保存到 `model_catalog`。项目写入 `model_routing` 后，可在「设置 → 模型与供应商」中统一新增 / 复制 / 编辑模型与供应商，凭据只保存引用；迁移说明见[模型配置迁移](model_config_migration.md)。
- 官方目录还列有 `gemini-3.5-flash-lite`、`gemini-3.6-flash` 等文本型号；`gemini-3.5-flash` 为兼容别名。具体选择仍须用 `probe` 或小 package 验证本项目的结构化翻译质量。
- **采样参数兼容性：** 新 Gemini 型号不再推荐或支持显式 `temperature` / `top_p` / `top_k`。Lab 会为 `gemini-4-argon`、`gemini-3.8-flash`、`gemini-3.6-flash`、`gemini-3.5-flash` 和 `gemini-3.5-flash-lite` 自动移除这些参数，同时保留旧型号与非 Gemini 模型的既有配置；切换型号后仍应先用小 package 验证结构化翻译质量。见 [Gemini 4 迁移说明](https://ai.google.dev/gemini-api/docs/latest-model)、[Gemini 3.8 迁移说明](https://ai.google.dev/gemini-api/docs/whats-new-gemini-3.8)与[模型弃用表](https://ai.google.dev/gemini-api/docs/deprecations)。
- **OpenAI Compatible 推理强度 (`reasoning_effort`)**：直连 `openai_compatible` 的模型方案可在 `params.reasoning_effort` 或 GUI「设置 → 模型与供应商 → 推理强度」按模型单独配置（可选 `none` / `minimal` / `low` / `medium` / `high` / `xhigh` / `max`）。默认留空，旧配置不会向请求体新增该字段；关键词提取（`routes.keyword`）与正文翻译（`routes.translation`）可通过不同 Profile 选用不同档位。配置校验、预检与后端共用 `providers/openai_compatible_contract.py`：[DeepSeek 官方 Chat Completions](https://api-docs.deepseek.com/guides/thinking_mode/) 可显式选用 `low`、`high`、`max`。第三方网关需单独确认支持情况。OpenAI 非推理型号（如 `gpt-4o` / `gpt-4.1`）以及非法取值会被明确拒绝，不会静默忽略或擅自降级。若需在离线模拟服务上对照默认档与 `low` 档，可运行 `python scripts/benchmark_reasoning_effort_keywords.py`（使用固定原创样本 `tests/fixtures/keyword_reasoning_sample.json`，不调用付费 API）。
- RAG 当前默认搭配 `gemini-embedding-001`（也可选 `gemini-embedding-2`）。

### 请求轮换（API Key / 模型）

配置段：`translator_config.json` → `rotation`（GUI「设置 → 高级」也可改）。

```json
{
  "rotation": {
    "api_key": { "enabled": true },
    "model": {
      "enabled": false,
      "models": ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
    }
  }
}
```

| 项 | 默认 | 说明 |
|----|------|------|
| `rotation.api_key.enabled` | **true** | 配额/限流时在多把 Gemini API Key 间切换；只有一把 Key 时无效果 |
| `rotation.model.enabled` | **false** | 同步路径在 429/模型不可用时是否自动换模型；默认关闭，避免无意跳模型 |
| `rotation.model.models` | `[]` | 启用模型轮换时的候选范围；**只能是** `gemini_model_catalog` / `model_catalog` 中的已知 Gemini 模型。GUI 用勾选列表配置；手改 JSON 时未知 ID 会被忽略。留空则回退「当前模型 + 内置目录」 |

说明：

- **API Key 轮换**作用于 Batch 提交与同步 Gemini 调用（以及需要 key 的修复重试）。
- **模型轮换**主要作用于同步翻译的重试逻辑；Batch 作业仍使用 manifest 中固定的 `batch.model`。
- 未开启模型轮换时，同步路径固定使用 `sync.model`（或 `sync.models` 的首项），不会因 catalog 列表自动换模型。
