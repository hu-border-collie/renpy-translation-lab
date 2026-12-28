# 环境检查智能建议机制

文档地图：[docs/README.md](README.md)

本文档说明 `doctor` / GUI「环境检查」应如何根据项目事实生成建议，包括设计原则、建议等级、优先级、数据结构和测试要求。

GUI 呈现层（#541 A）先显示现有 doctor 结论、已知计数与必需准备建议；可选建议及完整原始详情按需展开。配置建议跳转已有设置页。翻译页复用该结果与已有启动预检结果，未检查 / 检查中 / 失败 / 过期不构成当前有效结论，缺失计数不推断为 0。此改动不增加 doctor 规则、不改变建议等级或业务门禁，也不发起额外 Provider 请求。

GUI 通过 `CliRunner` 执行 `doctor --output json --non-interactive --config-file <CONFIG.json>`。`--config-file` 指定只读配置文件，省略时使用工具目录的 `translator_config.json`。标准输出的结果信封用于摘要，标准错误中的文本追加到运行日志。成功收集到的报告仍可包含阻断项。进程启动失败、配置错误和五分钟超时会显示失败详情，取消或切换项目后到达的结果不会作为当前项目的检查证据。

## 目标

开启 [MV 重复事件复用](rpgmaker_mv_sync.md#重复点击事件复用可选)后，若出现 `engine.mv.reuse_conflict`，先对照目标副本中各成员的现译与镜像，或关闭复用后按独立位置重新预检。不要强制覆盖现译。

缺少 `engine` 时，根据所选目录、其 `www/` 或标准 `original/work` 布局的 MV
`data/` 与 `js/rpg_core.js` 自动识别引擎及内容根；没有匹配材料时保持 Ren'Py 行为。
doctor 的解析只在内存中完成，原配置不改写。GUI 选择目录或纠正启动路径时保存识别结果。
独立原始源或支持窗口尚未配置时返回 `mode=mv_setup_required`、
`engine.mv.setup_required`，计数未知，CLI 状态 blocked；GUI 显示「已识别 RPG Maker MV」
和可操作的「准备 MV 项目」。准备表单显式选择原始源与已核对清单，保存后重新检查材料和覆盖审阅。
普通 `work/www` 布局可建议同项目的 `original/www`，但不自动采用；不扫描历史制品寻找项目或缩小范围。

目录识别不会批准兼容性或文本覆盖。未设置文件／位置筛选时保持完整游戏当前支持文本范围；
既有筛选、模型、费用及密钥设置保留。缺少准备材料时执行入口在 Provider 派发前以
`MV_PROJECT_SETUP_REQUIRED` 拒绝。显式 `engine=renpy` 与 MV 材料冲突，或发现 MZ 时，
仍报告 `engine.project_mismatch`；MZ 不受支持。doctor、任务查询及独立工作包／索引操作仍可用。

MV 模式有独立的[材料、显示字段选择与审阅前置](rpgmaker_mv_sync.md)，不生成 Ren'Py 模板／SDK 建议。`engine.mv.material_invalid`、`engine.mv.scope_review_required`、`engine.mv.context_unsupported` 为阻断；`start_pending_sync` 和 `mv_scope_no_pending` 仅描述已审阅文本范围，不能表示全游戏覆盖或原生验收完成。默认仍为叙事；显式启用的系统术语／地图显示名计入同一待译统计，选择改变须重新审阅。扫描失败时不产生待译 0 或 ready。

覆盖核对缺失是扫描后的准备阶段：doctor 保留真实计数，输出中文下一步，
`engine.mv.scope_review_required.details` 保留 `review_status`、`review_path` 和底层 `review_error`。
GUI 显示「MV 文本已扫描，待覆盖核对」，在完整详情前提供导出／导入入口；仍禁止启动翻译。
pending、stale、非法记录分别提示完成、重新核对或修正记录，不把缺失文件直接当成扫描失败。

MV 的 `engine.mv.context_unsupported` 目前只针对 StoryMemory／Project Analysis 注入。
同步关键词与 Source Index／已审阅 history bootstrap 已接入。`mv_preparation.source_index` /
`history` 含 `enabled`、`prepared`、`status`、`record_count` 与 `reason`：disabled、missing、
stale、incompatible、failed 均不标 ready，未知记录数是 null；实际准备的空库为 ready / 0。
历史库的配置语料切换／清空也会使旧库 stale；显式 seed 输入仍独立按摘要核验，原文索引不受这项选择变化影响。
MV 的 `engine_status.supported_routes` 包含 `gemini_batch` 与 `durable_sync`，不表示真实游戏验收完成。
`engine_status.unsupported_operations` 列出尚未开放的 A/B 对比、项目快照、版本对比及复用候选命令。GUI 环境检查在详情中显示对应说明。
doctor 按保存的默认执行方式检查上下文配置和库状态；待译范围对应 `start_pending_batch` 或 `start_pending_sync`。
这些是可选检索层，未准备时 Sync / Batch 降级为空上下文，preflight 发 `MV_CONTEXT_NOT_PREPARED`
warning；不取消材料或覆盖审阅阻断。doctor／preflight 只读状态，不调用 embedding 或翻译模型。

环境检查只在用户确实需要处理某件事时显示建议：

- 阻断问题应说明为什么不能继续，以及首先要做什么。
- 已启用功能缺少前置数据时，应给出可执行的准备动作。
- 可选质量优化必须明确标记为可选，不能伪装成错误。
- 「可以开始翻译」「已经基本译完」「当前无待译条目」属于状态，不包装成建议。

`doctor` 仍是只读检查：它负责报告事实和建议，不生成翻译文件、不预建上下文库，不调用 Gemini，也不会把自动纠正后的 `game_root` 写回 `translator_config.json`。建议对应的动作由用户在 GUI 或 CLI 中显式触发。

GUI 文案入口名称（须与界面一致）：

- 预建记忆库 / 原文索引 → 左侧 **「上下文库」**
- 启用开关 → **「设置 · 上下文」** 后 **保存设置**
- 开始批量翻译 → 左侧 **「批量翻译」**
- API 密钥 → **「设置 · 密钥」**

## 不穷举所有状态组合

建议系统不应为每一种原始字段组合编写独立分支。例如，无须创建一个名为「work 正常 + 模板存在 + 240 条待译 + 有旧译 + 索引完整 + RAG 关闭」的状态。

正确做法是分三层处理：

```text
原始检查结果
  -> 派生事实
  -> 按优先级匹配有限的建议规则
  -> 输出建议，或在没有待处理事项时返回空列表
```

需要穷举的是有限的「处理动作」和规则冲突，而不是所有字段的笛卡尔积。

## 输入事实与派生事实

建议规则可以使用以下原始事实：

- 布局：当前路径、work 目录、original/game 是否存在。
- 模板：TL 目录、翻译文件、Ren'Py SDK、自定义模板命令是否可用。
- 工作量：待译条目数、待译文件数、翻译块和原文注释数量。
- 翻译阶段：是否已有**中文**旧译（`translated_task_count`，不是模板里的 `old_lines`）、是否属于全新初译或增量补译。
- 上下文系统：RAG、原文索引是否启用，store 是否存在，记录或片段是否完整，embedding backend/model 与 store identity 是否兼容。
- 项目分析：按当前项目解析是否启用，再检查产物是否缺失/过期、生成模型与 API Key 是否可用。
- 项目资产：术语表和风格设定是否存在、路径是否匹配当前项目。
- 引擎与写回：adapter capabilities / protocol、live scan 的 locator 与 candidate schema、最新 `project_snapshot.json` 兼容性、coverage catalog provenance，以及 `latest_manifest` 的 plan fingerprint / source identity。
- 运行条件：API 密钥是否配置。
- 语言合同：目录语言（`prepare.language` / `tl_subdir` 末段）与生成目标（`generation.target_language`，当前仅 `schinese`）。目录语言为日语等已知 Ren'Py 语言时给出提示，不阻断；显式配置不支持的生成目标记为需要处理的警告，并在调用模型前失败。

原始字段应先归一化为有业务含义的派生事实：

```python
work_ready
template_ready
has_pending_translation
has_existing_translations
pending_is_minor
source_index_needs_bootstrap
rag_needs_bootstrap
```

派生事实集中计算，避免不同建议规则分别解释同一个计数或路径字段。

## 建议等级与优先级

### 1. 阻断问题

不处理就无法继续当前流程，例如：

- 当前路径应切换到 work 目录。
- work 目录不存在或为空。
- 缺少翻译模板，且当前无法生成。

阻断问题使用最高优先级，并给出唯一、明确的首要动作。

### 2. 必需准备

目标功能已经启用，但其前置数据未准备完成，例如：

- 原文索引已启用，但尚未建立或预建不完整。
- RAG 已启用，但记忆库为空，且不会在 build 时自动补建。

这表示按当前配置继续前需要处理，但不等同于项目布局损坏。

### 3. 可选优化

不影响流程正确性，但可能改善翻译质量，例如：

- 补译量较大且已有历史译文，可以考虑启用 RAG 以提高术语一致性。
- 全新项目可以考虑启用原文索引以增加剧情上下文。
- 项目分析已启用时，缺失/过期产物或缺少模型、API Key 会给出对应的可执行准备建议；它们不阻断普通翻译流程。

文案必须包含「可选」或等价表述。可选建议不能把绿色检查结果升级成警告。

### 4. 正常状态

以下结果只作为状态和下一步说明，不进入建议列表：

- 翻译环境已就绪，可以开始批量翻译。
- 增量补译环境已就绪。
- 项目已基本译完，剩余待译量很小。
- 当前没有待译条目。空目标只有在带有注释原文或 `old` 原文时才会进入待译。

推荐优先级为：

```text
阻断问题 > 必需准备 > 可选优化 > 正常状态
```

布局 / 模板类阻断问题应抑制上下文类建议（例如 work 目录不存在时，不应同时要求预建原文索引）。
在布局与模板已就绪后，**必需准备与可选优化并列输出**（先必需、后可选），不再因「索引未建」而吞掉「建议启用 RAG」等可选提示。

## 建议结构

当前实现使用稳定的 `code` 和 `params` 表示可执行建议，并用独立的 `workflow_state` 表示正常翻译阶段；GUI 通过代码集合区分必需建议与可选建议。后续若需要把严重程度、原因和动作写入协议，可以演进为：

```json
{
  "code": "bootstrap_source_index",
  "severity": "required",
  "priority": 80,
  "reason": "source_index_enabled_but_missing",
  "params": {},
  "action": "bootstrap-source-index"
}
```

字段含义：

- `code`：稳定机器标识，业务判断不能依赖展示文案。
- `severity`：`blocking`、`required` 或 `optional`。
- `priority`：同一次检查命中多个规则时的排序依据。
- `reason`：触发建议的事实，便于日志、测试和问题定位。
- `params`：路径等动态数据。
- `action`：GUI 操作或 CLI 子命令的稳定标识。

用户文案由展示层根据 `code` 和参数生成。CLI 不应把英文句子当协议，GUI 也不应通过搜索文案关键词判断严重程度。

## 引擎与写回检查块

SugarCube 使用 `sugarcube_html` 模式。独立 HTML 源、覆盖审阅、可译候选和目标路径均就绪时，`engine_status.status` 为 `ready`。源格式错误、搬移后会失效的静态相对资源、覆盖审阅缺失或过期、无可译目标、输出已存在时显示相应阻断。实际写回仍以该运行的当前 `check` 决定为准。 [SugarCube 同步流程](sync_workflow.md#sugarcube-单文件-html)

adapter / schema / snapshot / 写回前置检查不复用「建议」结构，而是输出
`doctor.engine_status`（#424 P6 Slice 3b）：

```json
{
  "status": "ok | attention | blocked",
  "engine": "renpy",
  "adapter_version": "1.1.9",
  "locator_schema_version": 1,
  "capabilities": {},
  "live": {},
  "snapshot": {"checked": true, "latest": {}},
  "writeback": {"status": "ok | attention | blocked | delegated | not_applicable"},
  "issues": [
    {"code": "engine.writeback.source_stale", "severity": "warning",
     "suggested_action": "rebuild_batch_package", "details": {"reasons": []}}
  ],
  "issue_counts": {"error": 0, "warning": 1, "info": 0}
}
```

- `code` 是稳定协议；`message` 只是回退文案，GUI 不得匹配其关键词。
- `severity` 取 `error` / `warning` / `info`；任一 `error` 使该块 `blocked`，
  任一 `warning` 使该块 `attention`。`blocked` 时 doctor envelope 返回
  `status=blocked`，且不再给出 workflow state。
- 写回前置检查只覆盖 `latest_manifest` 的 plan fingerprint 与 source identity；
  `check` / `apply` 仍会在写盘前执行同一 `validate_batch_translation_plan_before_dispatch`
  硬门禁，doctor 的检查不是绕过路径。
- Durable Sync 与非 Gemini Batch strategy 标记为 `delegated`，由 run-store /
  各自 plan 合同负责新鲜度。

## 匹配示例

假设检查结果为：

```text
work 目录：正常
翻译模板：存在
待译条目：240 条
已有历史译文：是
原文索引：已启用且完整
RAG：未启用
```

规则可以写成：

```python
# 布局 / 模板阻断：仍只处理并返回（无法继续时不堆上下文建议）
if not work_ready:
    recommend("bootstrap_work", severity="blocking", priority=100)
    return
if not template_ready:
    recommend("generate_template", severity="blocking", priority=90)
    return

# 上下文层：必需准备与可选建议并列输出（必需在前，可选在后）
if source_index_needs_bootstrap:
    recommend("bootstrap_source_index", severity="required", priority=80)
if rag_needs_bootstrap:
    recommend("bootstrap_rag", severity="required", priority=70)
# has_existing_translations = translated_task_count > 0（已有中文译文，非 old 模板行）
elif has_existing_translations and pending_count >= 150 and not rag_enabled:
    recommend("enable_rag_for_consistency", severity="optional", priority=30)
if new_project and not source_index_enabled:
    recommend("enable_source_index_for_new_project", severity="optional", priority=20)
```

示例：work 正常、模板就绪、待译 240、有旧译、原文索引已启用但未建、RAG 未启用时，可同时得到：

1. 必须准备：预建原文索引
2. 可选优化：启用记忆库以提高术语一致性

GUI 主文案通常取**第一条**（最高优先的必需准备）；其余建议仍出现在事实列表中。

如果用户随后启用了 RAG 但尚未预建，则在索引已就绪的前提下会出现：

> 需要准备：记忆库已启用但尚未建立，请先预建记忆库。

如果所有必需条件均满足且无可选提示，建议列表为空，摘要只显示环境已就绪（`workflow_state`）。

## 当前代码边界

相关代码职责如下：

- `gemini_translate_batch.py::collect_doctor_recommendations()`：根据 doctor report 选择建议代码。
- `gemini_translate_batch.py::collect_doctor_workflow_state()`：生成不进入建议列表的正常流程状态。
- `gemini_translate_batch.py::collect_doctor_engine_status()`：生成只读 `engine_status` 块（capabilities / live schema / snapshot / catalog / writeback 前置），失败用 `engine.*` 稳定 code 表达。
- `foundation/doctor_recommendations.py`：稳定建议代码、参数和 CLI 序列化兼容。
- `gui_qt/reports/doctor_report.py`：把 report 转换成 GUI 摘要、事实和状态。
- `gui_qt/user_copy.py`：根据稳定代码生成中文文案和严重程度表现。

`doctor` 还会返回 `model_routing`：其中分别保存 `sync` 与 `gemini_batch`
的只读路由/能力快照，以及 `MODEL_PROFILE_INVALID`、
`MODEL_ROUTE_CAPABILITY_MISSING`、`MODEL_PROFILE_CREDENTIAL_REF_MISSING`
问题。`model_routing.status` 为 `ok` 或 `attention`，从不使用 `blocked`，
也不改变 doctor 退出码。该检查不调用模型，不把 keyring/env 中的凭据值写入报告；
人类输出只显示错误码、执行策略、阶段和安全消息。路由问题进入 warnings，使 GUI
状态显示需要注意；真正启动任务时仍按该任务的活动阶段再次 fail-fast，未参与本次
任务的阶段不会阻断启动。
plan 构建前的配置错误也会转换为 `MODEL_PROFILE_INVALID`：doctor 将其记录为
`model_routing.status=attention` 并继续形成报告，而任务启动路径以稳定机器合同拒绝。

`start_pending_batch`、`start_incremental_batch`、`substantially_complete`、`no_pending_lines` 和 `coverage_unconfirmed` 现在作为 `workflow_state` 输出，不进入建议列表；对旧版 CLI 建议行仍保留解析兼容。

`coverage_unconfirmed`（#424 P6）表示“零待译但覆盖未确认”：存在 `unknown` / `parse_error` / inventory invariant / source-change，或 coverage 状态不是 `ready` / `attention`。此时 doctor 报告 `coverage` 块给出状态、分类计数、digest 与稳定 reason；GUI 文案不得把它显示成“项目已译完”，Batch `build` / `submit` 也会以结构化错误拒绝。

`coverage` 块同时包含独立 review 门禁（#424 P6 Slice 2）：`review_status`、`review_policy`、`review_policy_satisfied`、`unresolved_findings`、`review_path` 与 `gate`（confirmed/status/reasons）。review 约定路径为 `<game_root>/translation_context/coverage_review.json`；缺失、stale、pending、policy 不满足或存在 unresolved findings 时，Project Analysis 发布与 Final Review readiness 都会拒绝，即使 `pending=0`。

GUI 环境检查完整详情会按同一 `coverage` 块显示文本覆盖状态、分类计数、review/gate 与未解决候选 locator，并提供「重新扫描文本覆盖」和「导入核对结果」；导入走 `<game_root>/translation_context/coverage_review.json` 的同一 `run_coverage_review_import` 合同，拒绝原因以稳定 code（`COVERAGE_REVIEW_*`）显示，不解析自由文本（#424 P6 Slice 3c）。

当存在**必须执行的准备**建议（例如 `bootstrap_source_index` / `bootstrap_rag` / `rebuild_rag_store` / `rebuild_source_index_store`）时，`workflow_state` 应留空，避免 CLI 同时出现「可开始翻译」与「必须先准备」。可选优化（`bootstrap_rag_or_warm_on_build`、`enable_rag_for_consistency`、`enable_source_index_for_new_project`，以及 `build_project_analysis` / `refresh_project_analysis` / 项目分析模型与 API 配置建议）不抑制 `workflow_state`。

## 文案要求

每条建议应回答三个问题：

1. 检测到了什么事实？
2. 这是否会阻止继续？
3. 用户接下来可以执行什么动作？

避免以下问题：

- 只说「建议优化」，但不说明原因。
- 对可选功能使用「必须」「错误」等阻断措辞。
- 在摘要和事实列表中重复同一句建议。
- 检查已经通过，仍固定显示一条「建议开始翻译」。
- 文案指向不存在的 GUI 按钮或错误的 CLI 子命令。

## 测试要求

不需要覆盖全部字段组合，但必须覆盖：

- 每条规则至少一个命中用例和一个不命中用例。
- 数量阈值两侧及等于阈值时的边界值。
- 多条规则同时满足时的优先级和抑制关系。
- work、模板、索引、RAG 等关键阶段的独立回归。
- 所有必需条件满足时，建议列表必须为空。
- 可选优化不能把 `ready` 状态升级为警告。
- CLI 序列化与 GUI 本地化使用相同稳定代码。
- 未识别的历史建议代码能够安全降级。

建议矩阵应优先测试业务不变量，而不只是具体字符串：

```text
返回 blocking 建议时，不得同时显示“可以开始翻译”。
返回 bootstrap_source_index 时，source index 必须已启用且未就绪。
没有真实待处理动作时，recommendations 必须为空。
```

## 验收标准

- 建议与当前项目事实一致。
- 最先显示的是用户当前确实可以执行的动作。
- 必需项和可选项在状态、颜色与文案上可区分。
- 正常状态不会为了填充界面强行生成建议。
- 同一事实不会在摘要和详情中机械重复。
- CLI、GUI 和自动化测试对建议代码的解释一致。

## OpenAI Compatible `reasoning_effort` 诊断

`doctor` 与 `profiles-show` 会为当前 `openai_compatible` 同步路由输出不含密钥与推理正文的 `reasoning_effort` 状态，明确区分：

- `server_default_unreported`：配置留空，请求体省略 `reasoning_effort`，由服务端默认值决定。
- `unverified_by_server`：已显式配置并发送请求值，但服务端响应未回显可验证的有效档位。
- `verified`：服务端响应明确回显了有效档位。
- 校验失败（`invalid_reasoning_effort` / `reasoning_effort_unsupported_endpoint` / `reasoning_effort_unsupported_model` / `reasoning_effort_unsupported_level` / `reasoning_effort_disabled_by_profile`）：阻断无效配置并提示修正，不会静默忽略或降级。
