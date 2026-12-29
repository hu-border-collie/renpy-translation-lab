# 上下文系统

文档地图：[docs/README.md](README.md)

本文档说明 Batch / sync 可选上下文层：RAG history store、Batch source-only index、Structured Story Memory，以及 **Project Analysis（项目分析）** 的产物合同。

## 共享组装与裁剪顺序

Sync 与 Gemini Batch 初译由共享 ContextAssembler 按固定优先级组装：TARGET/结构信息、
block-bounded 局部前后文、本地 Macro 与词法 glossary、检索上下文、分析上下文。现行生产
策略分别对检索层和分析层应用字符 backstop；检索层 backstop 是 history + story +
可选 Source Index 三项之和，Source Index 预算不并入 `history_char_limit`。每层的 rank、
字符预算、实际使用、truncated 标记和舍弃原因进入 request diagnostics。核心 ContextPolicy
另支持调用方提供总字符预算；
启用时会保留必需/本地/项目层，再依优先级裁剪检索和分析层，并报告 mandatory overflow。
普通 Sync/Batch 当前未从模型 profile 自动设置这项总字符预算。

本地 `normalize_map`、`preserve_terms`、`non_translatable_exact` 与 Macro 不依赖 RAG 或
Embedding。关闭 RAG/Embedding 只关闭检索层，不会移除这些项目层上下文，也不会为了词法
匹配调用 embedding Provider。普通 Sync 可按项目开关消费 Source Index 与已发布的 Project
Analysis brief；两者默认关闭，draft/stale/missing brief 不会静默注入。

## 术语的大小写与词边界

初译预检、翻译请求和译后术语检查共用词法规则。普通英文单词和短语按词边界匹配，默认忽略大小写。词内撇号、连字符和下划线属于边界判定的一部分，例如 `Tech` 不会拆出 `Tech-Priest`。相互重叠时优先使用长词，同一位置的大小写变体优先使用拼写完全相同的词条。同译名的大小写变体在一个请求内合并为一次提示，单独出现的短词仍可命中。

全大写 ASCII 单词与 `non_translatable_exact` 默认区分大小写。需要覆盖某一条规则时，可在 `glossary.json` 中添加 `"case_sensitive": {"Badge": true, "NPC": false}`。键必须与词表里的原词拼写一致。此字段可省略，原有 `normalize_map`、`preserve_terms` 和 `non_translatable_exact` 格式继续可用。合并候选时优先覆盖拼写完全相同的词条，同一术语的其他大小写词条保留。

Ren’Py 待译过滤先保护纯数字、占位符、资源路径等技术文本。资源引用带空格时，必须有目录分隔符、合法目录段和已知资源扩展名。只有最末级文件名可以含空格，且主干须符合文件名格式。随后在保留原有标点的可见文本上匹配明确译名，最后才应用保留词和罗马数字等启发式。

`check` 屏蔽引擎占位符后检查可见译文。样本命中的原词、保留词及其已应用译名按同一组区间竞争。更长的区间优先，等长时优先采用大小写完全相同的拼写，长度与精确度均相同时才优先豁免保留词和已应用译名。可选的英文残留检查也使用同一套占位符屏蔽。终审先按完整词表匹配当前单元，再限制注入条数。

## 如何选择上下文层

MV 的限定路线见 [MV 预处理](rpgmaker_mv_sync.md#同步关键词原文索引与已审阅历史)。
它复用相同 ContextAssembler、两种 JSON store、embedding 身份、锁、预算与冻结请求，
输入改为真实 JSON occurrence：Source Index 仅取独立原始源，history 仅取显式且独立审阅的
双语 JSONL。`bootstrap-source-index` / `bootstrap-rag` 读取所选 Sync 或 Gemini Batch 的 embedding 绑定与开关，
重跑会复用匹配的本地回执，结果未知的批次须确认后重试。两个入口只扫描上述输入。
`sync-keywords` 生成带真实路径的候选和概要报告。
`doctor` / preflight 与 GUI 上下文库分别显示 disabled、missing、stale、incompatible、failed、
ready，未知计数保持未知，真实空库才是 0。未准备不会冒充准备完成。
StoryMemory / Project Analysis 注入仍不支持 MV。下文的 TL 扫描与 Batch 默认说明针对 Ren'Py。

- RAG history store：使用“已有原文 + 已有译文”保持术语、称呼和风格一致。
- Source-only index：只使用原文，为新项目或译文很少的项目提供远距离剧情上下文。
- Structured Story Memory：人工维护的结构化角色、关系、术语和场景图谱。
- Project Analysis：从带 evidence 的 chunk / label / route 摘要聚合为可审核的项目理解（路线感知 brief）；**只有已发布且 fingerprint 未陈旧的产物**才允许注入后续翻译/审校（生成与发布见后续阶段）。

这些上下文层会进入不同 prompt 分区，避免把“以前的译法参考”和“相关剧情原文”混在一起。

**开关分层**：

- **是否启用**批量 RAG / 原文索引 / build 时暖库，以及项目分析的启用 / 注入开关：优先读当前项目 `work/project_context_settings.json`（见 [setup.md](setup.md#项目级上下文开关)）；无项目文件时回退 `translator_config.json` 的对应 `batch` 默认值。
- **库文件放哪**：由下方 `context_storage` 与可选的 `store_dir` 决定（与开关是否按项目是两件独立的事）。

## 上下文文件存放位置

默认情况下，上下文库仍保存在工具项目的 `logs/` 下，保持旧行为：

```text
logs/rag_store/<project_slug>/
logs/source_index_store/<project_slug>/
logs/project_analysis/<project_slug>/
logs/story_memory/story_graph.json
```

如果希望这些文件跟随具体游戏项目，可以在 `translator_config.json` 顶层设置：

```json
{
  "context_storage": {
    "location": "game",
    "game_dir_name": "translation_context"
  }
}
```

启用后，默认路径会改为当前 `work` 目录同级的游戏大目录：

```text
<GameProject>/translation_context/rag_store/
<GameProject>/translation_context/source_index_store/
<GameProject>/translation_context/project_analysis/
<GameProject>/translation_context/story_memory/story_graph.json
```

`batch.rag.store_dir`、`batch.source_index.store_dir`、`sync.rag.store_dir`、`sync.source_index.store_dir` 和 `story_memory.graph_file` 仍然可以显式指定；一旦填了具体路径，就优先使用该路径，不再跟随 `context_storage.location`。

Sync 与 Batch 的 RAG / Source Index 共用 provider-neutral Embedding 后端。`sync.rag` / `batch.rag` 的 `embedding_backend` 默认为 `gemini`；选择 `openai_compatible` 时必须显式填写 `embedding_model` 和 `embedding_provider`，不得从生成模型推断。明确选择非 Gemini 后端但配置无效时，加载会直接失败，而不是改回 Gemini。`query_task_type` / `document_task_type` 只接受 `RETRIEVAL_QUERY` / `RETRIEVAL_DOCUMENT` 或大小写不敏感的 `query` / `document`；`SEMANTIC_SIMILARITY` 等旧 Gemini native 值会在加载时拒绝。Store 会记录 backend/provider/model/task type/dimension identity；query 与 store 不兼容时拒绝混用并建议重建，旧纯文本 store 不会被静默升级。Batch `apply`、订正写回和 `bootstrap_on_build` 预热遇到缺 identity / 不兼容 store 时只报告 `rebuild_store`、不改写已有向量；只有显式 `bootstrap-rag` / `bootstrap-source-index`（或 GUI「上下文库」预建）才会清空重建。

## Project Analysis（项目分析）

> 阶段 1（#256）的产物合同与只读检查已成为后续能力的基础；#254 已接入结构构建、可选 LLM 精炼、人工发布与翻译注入。只有 fingerprint 仍匹配、状态为 `published` 且设置中开启「用于翻译」的摘要才会进入翻译 prompt。最终审校 campaign（#255）在冻结 snapshot 时也可选纳入该 Project Analysis fingerprint；没有可用 PA 时仍可仅靠其它上下文层运行。详见 [Batch 工作流 · 最终审校](batch_workflows.md)。

### 产物目录

默认与其它上下文库一样，跟随 `context_storage`：

```text
.../project_analysis/
  manifest.json
  chunk_summaries.jsonl
  scene_summaries.jsonl
  label_summaries.jsonl
  route_summaries.json
  project_brief.draft.md
  project_brief.published.md
```

核心模块：`quality_review/project_analysis.py`（schema、原子写入、lineage fingerprint、失效规划、状态汇总）。

### 状态

| 状态 | 含义 |
|------|------|
| `missing` | 尚无产物 |
| `draft` | 已生成，未发布 |
| `review_required` | 需要人工审核 |
| `published` | 已发布 |
| `stale` | 上游源/依赖 fingerprint 已变，或显式失效 |
| `failed` | 读取/校验失败 |

**只有 `published` 且 fingerprint 仍匹配时**，下游才可将该产物视为可注入的正式上下文。stale published **不得**静默继续注入。

### 证据与 lineage

每条可发布摘要至少包含稳定 `id` / `kind`、源文件、适用时的 label/scene/route 标识、`evidence_item_ids`、行跨度 / `source_checksum`、上游产物 id，以及 lineage：

- `schema_version`
- `source_fingerprint`
- `prompt_schema_version`
- `provider` / `model` / `thinking_level`（生成阶段可为空）
- `upstream_dependency_digest`
- `generated_at` / `reviewed_at` / `published_at`

### 局部失效

- 单个源 item 变化 → 失效引用它的 chunk / scene / label、依赖它们的 route，以及 global brief
- 无关 route 保持有效
- prompt / schema / provider / model 变化按 dependency digest 判定（调用方把受影响 artifact id 传入失效规划器）

### 阶段 2：结构草稿与发布门禁（#254，无 LLM 首版）

典型流程：

```bash
# 1) 导入关键词 chunk 摘要为 analysis chunk drafts
python gemini_translate_batch.py project-analysis-ingest-keywords --summary-jsonl path/to/keyword_chunk_summaries.jsonl

# 2) 静态解析 label/jump/call/menu，写出 label/route drafts 与 project_brief.draft.md
python gemini_translate_batch.py project-analysis-build-structure

# 3) 审查
python gemini_translate_batch.py project-analysis-inspect --kind routes
python gemini_translate_batch.py project-analysis-diff

# 3b) （可选）LLM map-reduce 精炼 label → route → brief 草稿
python gemini_translate_batch.py project-analysis-generate
# 4) 人工确认后发布（写 project_brief.published.md）
python gemini_translate_batch.py project-analysis-publish
# 撤销
python gemini_translate_batch.py project-analysis-unpublish
```

> **#424 P6 起**：`project-analysis-publish` 在写入 published 前会评估 live coverage 与独立 review（约定路径 `<game_root>/translation_context/coverage_review.json`）。coverage `block`、review 缺失/stale/pending、policy 不满足或存在 unresolved findings 时拒绝发布，`--force` 不绕过该门禁；doctor 的 `coverage` 块会显示 gate 状态。

配置（默认关闭；模型、预算、路径等工具级默认值位于 `translator_config.example.json` → `batch.project_analysis`）：

```json
{
  "batch": {
    "project_analysis": {
      "enabled": false,
      "inject_published_brief": false,
      "store_dir": "",
      "model": "",
      "thinking_level": "",
      "max_brief_chars": 4000,
      "max_label_summary_chars": 800,
      "max_route_summary_chars": 1200,
      "max_input_chars_per_request": 12000,
      "max_output_tokens": 2048
    }
  }
}
```

其中 `enabled` / `inject_published_brief` 在 GUI 保存后写入当前项目的 `project_context_settings.json`；上述全局值仅作为该项目尚无设置文件时的回退默认值。模型、思考等级、长度、输出上限与价格表仍是工具级配置。

- 仅当 `enabled` 且 `inject_published_brief` 为 true，并且 brief 为 **published 且 fingerprint 有效** 时，才会向翻译/订正 prompt 注入 `PROJECT BRIEF` 分区。
- 同一发布门禁有效时，翻译与订正还会按当前目标的 `file_rel_path + line_numbers` 选择最窄匹配的 label 摘要，并反查包含该 label 的候选 route，作为 `PROJECT LOCAL CONTEXT` 注入；无法唯一定位时宁可省略局部层，不猜路线。全局 brief 始终保留为上层背景。
- `project-analysis-generate` 会复用当前已配置的上下文组件作为**非阻塞可选输入**：glossary 与宏设定在存在时加入；Source Index / Story Memory 仅在各自已启用且能检索到内容时加入。每层在 manifest `generation.analysis_inputs` 中只记录来源类型、产物标识/命中信息和内容摘要，不复制原始上下文正文；输入摘要进入生成签名，内容变化会触发重新生成。
- **draft 永不注入**；stale / 缺 published 文件会跳过注入。
- 动态 `jump expression` / `call expression` 标记为 unresolved，不虚构单一路线。
- 普通 `call label` **不是**路线分支：调用返回后继续调用者后续语句，枚举路线时不把 call 目标当成与 jump 互斥的分叉；call 仅作附属依赖/元数据。
- **结构草稿**可无 LLM；**精炼摘要**使用 `project-analysis-generate`（可 mock 的 Sync 路径），结果仍为 draft，须人工 publish。
- 结构重建使用 **label / route 局部 fingerprint**：只改一个 label 时，未受影响的 label 与路线会复用已有 LLM 摘要；项目级 fingerprint 仍单独用于 brief 发布与注入 freshness 门禁。
- 项目内的脚本根以相对路径写入 manifest；项目整体移动或复制后会相对当前 `base_dir` 重新解析。旧 manifest 中位于旧项目根下的绝对路径也会兼容重定位。
- `project-analysis-generate` 会输出逐 label / route / brief 的机器可读进度，并汇总请求数、输入/输出 Token 与按 `batch.pricing` 当前模型费率计算的**估算成本**。manifest 的 `generation` 保存生成统计，GUI 显示当前执行的进度和用量。
- 每个生成响应及其用量先保存到项目分析存储的本地检查点。中断后用相同输入再次执行 `project-analysis-generate`，会复用请求指纹匹配的结果。用量摘要只汇总本次新请求，`resumed_responses` 单独报告复用数。已准备的草稿会沿用该轮上下文继续保存，无需再次检索。摘要仍需人工启用。
- 相同输入下，派发后未保存响应便中断会返回 `REVIEW_OUTCOME_UNKNOWN`。核对供应商用量、接受重复计费风险后，在原命令追加 `--retry-unknown <CONFIRMATION_TOKEN>`，令牌取自 `error.details.confirmation_token`。仅重试该次派发。如返回 `retry_saved`，去掉确认参数再续跑，草稿尚未完成。旧令牌不能重用。
- `--force` 用于新生成，不能跳过当前输入下的未知结果或与确认参数合用。换路由或材料会改变检查点绑定。可选的原文索引查询可能在生成检查点之前重新调用 embedding。
- GUI「上下文库」把项目分析注册为正式 `WorkMode`，通过统一工作流运行 ingest → build → generate；停止后可根据已落盘产物从当前生命周期阶段重新开始。
- 首次或重新分析时会自动定位当前项目最近的 `keyword_chunk_summaries.jsonl`，但导入前必须明确确认；也可以明确跳过，未找到时可手动选择文件。未导入时仍允许静态结构分析，但 CLI 状态、上下文库状态和实际注入预览会持续显示“仅结构分析”的非阻断警告。
- 生成完成后进入审查工作区：界面以「待审查摘要 / 已启用版本」显示完整差异与全文，可搜索剧情概要、场景节点和剧情路线，并展示证据编号、来源文件和行跨度；来源文件可打开，`path:line` 可复制定位。
- 审查工作区的「翻译使用预览」直接调用翻译使用的 published + freshness + `max_brief_chars` 装载器；界面用普通语言说明未启用、脚本已变化或长度缩短，原始门禁代码仍只保留在 CLI / 日志中。
- 「确认已审查」写入当前 brief lineage 的 `reviewed_at`；从审查界面启用会先记录审查，再经 fingerprint 门禁发布。界面称为「启用到翻译 / 停止用于翻译」，停止后保留待审查摘要与 `.rpy`。
- GUI 仍按 missing / draft / published / stale / failed 生命周期切换主行动；是否已有结构由核心状态中的显式产物信号判断，不依赖 label/route 数量。
- **不**写 `glossary.json`、正式 `story_graph.json` 或 `.rpy`。
- 最终审校 campaign 只冻结并复用**已发布的全局 brief**；label/route 局部摘要限定在翻译/订正请求内。该边界写入 campaign snapshot 的 `project_analysis.local_context_policy=translation_revision_only`，避免一个局部摘要变化使整个终审 campaign 无差别失效。

### 实战观察

在一部两万行量级的私有 Ren'Py 项目副本上，完整跑通了关键词导入 → 结构构建 → LLM 精炼 → 审查发布，并打开“用于翻译”：

- 工程结果：`project_brief` 可成功 publish 且 brief loader 返回 injectable；chunk / label / route 产物齐全，门禁与开关均正常。
- 内容结果：自动 brief 与多数 label/route 摘要偏“route/menu 目录”，主线章节（start / chapter1–4）常被压成“线性流程，执行完毕后无后续跳转”；支线、H 场景、档案页、探索菜单反而占比较高。
- 对初译的判断：**链路有用，开箱内容对翻译增益有限。** 它不会替代 glossary / macro，也不应阻塞 Batch 初译。若 brief 经人工改写成世界观/角色关系/章节冲突导向的翻译背景，价值会明显高于纯自动输出。
- 记录口径：功能“能跑且可注入” ≠ “自动生成就能显著提升译文质量”。

### 只读 CLI / GUI

```bash
python gemini_translate_batch.py project-analysis-status
python gemini_translate_batch.py project-analysis-status --json
python gemini_translate_batch.py project-analysis-status --store-dir <path> --source-fingerprint <digest>
```

- `doctor` 报告中的 `Project analysis:` 行汇总 overall / 计数 / brief 状态；功能已启用时，还会针对产物缺失、已过期、缺少生成模型或 API Key 给出可执行建议。这些属于项目分析的可选准备，不会阻断正常翻译。
- GUI「上下文库」展示「项目分析」状态行；状态判断在 `project_analysis` 模块内完成，GUI 不重复实现失效逻辑。切入页面时先渲染缓存/读取中状态，再通过 Qt 线程池计算脚本 fingerprint 和读取产物；同一项目的重复切页不会重复扫描。
- 诊断「命令参考」可复制 ingest / build-structure / publish / unpublish 命令。
- GUI 的证据与翻译使用预览同样复用 `project_analysis` store / loader，不建立 GUI 专属产物格式；真正启用前仍同步重新计算 fingerprint，不依赖可能过期的页面缓存。

历史设计对照与取舍见 [archive/wenyi_reference_and_batch_roadmap.md](archive/wenyi_reference_and_batch_roadmap.md)。

## Batch RAG 预建

如果项目里已经有一部分人工译文或旧译文，可以先运行：

```bash
python gemini_translate_batch.py bootstrap-rag
```

这个命令只刷新本地 RAG history store，不会创建 Batch package，也不会修改 `.rpy`。它会复用 `batch.rag` 配置，扫描当前配置的 TL 目录（默认 `game/tl/schinese`）下允许处理的 `.rpy` 文件，提取已有 `old/new` 译文记录并生成 source embedding。

典型流程：

```bash
python gemini_translate_batch.py bootstrap-rag
python gemini_translate_batch.py build
python gemini_translate_batch.py submit
```

也可以导入外部平行语料 JSONL 作为额外 seed：

```bash
python gemini_translate_batch.py bootstrap-rag --seed-jsonl parallel_corpus.jsonl
```

如果只想导入外部 seed，TL 目录可以暂时不存在；此时 TL 扫描数量会是 0，只导入 JSONL 中的有效记录。

JSONL 每行是一个对象，支持以下字段：

```json
{"source": "Aether Gate", "translation": "以太门", "file_rel_path": "external/memory.txt", "line": 1}
```

字段说明：

- `source` 或 `source_text`：原文。
- `translation`、`translated_text` 或 `target`：译文。
- `file_rel_path` / `file`、`line` / `line_start` / `line_end`：可选定位信息，用于生成稳定 memory id 和 diagnostics；如果未提供文件路径，会使用带 seed 文件内容指纹的默认来源名，避免多个同名 JSONL 相互覆盖，同时保持移动文件后的重复导入可去重。
- `memory_id`：可选；不提供时会根据来源、行号和原文生成。

空行会被忽略；坏 JSON 会计入 `external_seed_invalid_json`，缺少原文/译文、或原文和译文完全相同的有效行会计入 `external_seed_filtered`，两者合计为 `external_seed_skipped`。

命令输出会包含 `scan_scope`、`files_scanned`、`scanned`、`external_seed_records`、`external_seed_invalid_json`、`external_seed_filtered`、`external_seed_skipped`、`embedded`、`reused_embeddings`、`upserted` 和 history record 数量，方便确认预建库是否真的扫描并写入了内容。

Ren’Py 的显式 `bootstrap-rag` 会在派发前记录批次，并在校验前保存供应商返回的向量字段和可用用量。中断后用相同项目、输入和 embedding 配置重跑，匹配响应可离线重放。`resumed_embeddings` 统计从向量检查点或响应恢复的有效向量，`checkpointed_embeddings` 统计本轮读取或保存的检查点向量，`embedded` 只统计本次新生成的有效向量。全部向量通过校验后才发布历史库，期间仍可读取配置与旧库匹配的正式历史。

如果批次已派发但响应未保存，`bootstrap-rag` 报告 `outcome_unknown`，`--strict-exit-codes` 返回 `3`。确认可能重复计费后，用输出里的 `confirmation_token` 重试这一批，保留原有语料参数，例如 `--seed-jsonl`：

```powershell
python gemini_translate_batch.py bootstrap-rag --skip-prepare --retry-unknown-rag <CONFIRMATION_TOKEN> --output json --strict-exit-codes
```

确认重试从现有输入恢复。令牌只匹配当前派发。再次派发仍无已保存响应时会生成新令牌。若确认的批次通过后还有未派发的批次，命令返回 `resume_required`，可用普通预建命令继续。

若已保存响应校验失败，重复预建会离线重放该响应。确需重新请求时，先确认可能重复计费，再在预建停止后把日志指明的 `.receipt.json` 文件移出历史库下的 `.batch-rag-checkpoints`。重新预建时可继续复用其他匹配的批次。

注意：`bootstrap-rag` 解决的是“build 前先用已有译文暖库”的问题；它不会让已经 build / split 完的旧请求动态吃到后续 apply 的新结果。需要滚动回灌时，仍要按波次重新 build，或等待后续动态波次编排能力。现有 store 缺 embedding identity 或与当前后端不兼容时，`build` / `apply` 不会自动清空；必须显式运行 `bootstrap-rag`（或 GUI「上下文库」预建）。

同步 RAG 启用后，普通 Sync 初译会在不可变 TranslationPlan 构建阶段为全部固定 chunk 完成检索，随后才开始模型调用；因此同一次 preview run 不会在 chunk 之间刷新检索结果。history store 只在用户审查并 apply preview 后按成功写回文件更新，下一次 Sync run 才会读取这些新历史。运行日志会报告 plan 构建阶段的检索 chunk、RAG 命中和 Story Memory 生效 chunk 数；大项目应预期第一次模型调用前存在集中检索等待与 query embedding 消耗。

## RAG store 写入安全

Ren’Py 同步写回后的历史库更新会分批保存已校验的向量。检查点按项目、文件范围和
embedding 配置隔离。重试只复用内容和配置仍匹配的向量。更新期间，检索可以继续读取
此前已发布的历史库。单个文件所需的向量全部校验通过且译文文件仍匹配时，一次性发布新记录
和旧记录的清理。耐久同步在脚本写回前记录待更新的文件，即使中断时某个文件尚未开始请求
embedding，也可重新执行同一个 `apply <RUN>` 恢复。

本地 RAG store 写入会使用 `.rag_store.lock` 和临时文件 + 原子替换保护 `history.jsonl` / `metadata.json`。如果另一个进程正在写同一个 store，后启动的进程会明确失败并显示锁持有者信息；同机写入进程崩溃后留下的 stale lock 会在确认 PID 已退出时自动回收。

如果确认没有进程正在写同一个 RAG store，可手动删除残留的 `.rag_store.lock` 或 `*.tmp.*` 文件来恢复写入；自动清理失败时会输出包含文件路径的 warning。加载 RAG store 时，损坏的 metadata 或坏 JSONL 行会输出 warning；可恢复的 history 记录会继续保留。

## Batch 原文索引

Source-only index 不需要已有中文翻译。它扫描 TL 文件中的注释原文或可翻译字符串，写入独立的 source store：

```bash
python gemini_translate_batch.py bootstrap-source-index
```

默认存储位置取决于 `context_storage.location`：工具内部模式使用 `logs/source_index_store/<project_slug>/`，游戏目录模式使用 `<GameProject>/translation_context/source_index_store/`。

主要文件：

```text
source_metadata.json
source_segments.jsonl
```

每条 segment 会记录 `source_id`、`file_rel_path`、line span、`source_checksum`、`source_text`、embedding、embedding model/task/dim、created/updated time 等字段。该 store 不混入 translation memory history store。

命令会：

1. 扫描当前所有 `.rpy` 翻译模板文件，将原文分组为 source segments。
2. 对比本地数据库中已有的索引：
   - 如果对应位置的内容和模型配置未发生变化，则复用现有 embedding。
   - 如果发生变化或不存在，则分批调用 embedding 接口。每批先记录派发，收到响应后先保存向量字段和用量，再校验。
3. 重新核对原文和扫描范围后，以同一个可恢复事务发布索引和向量身份。构建过程中仍可检索先前发布的兼容索引。暂存向量不会进入检索。
4. 默认清理旧范围片段。同一向量身份下可用 `--no-prune` 保留这些片段；更换向量身份会重建索引。

中断后可以运行 `bootstrap-source-index --skip-prepare --output json --strict-exit-codes`，
离线复用匹配的检查点和回执。若返回 `outcome_unknown`，确认可能重复计费后，在同一命令上
追加 `--retry-unknown-source-index <CONFIRMATION_TOKEN>`，令牌取自 `result.confirmation_token`。
一次确认只授权原批次。若返回 `resume_required`，重新运行普通预建即可继续剩余部分。
发布阶段中断后，下次预建会先恢复索引与元数据事务，再复用已保存的向量。
已保存但未通过校验的回执会在本地重放。核对错误并决定重新付费请求后，可将结果中的
`receipt_name` 对应文件移出 `store_dir`，再运行预建。

Batch 构建时是否检索 source index 由 `batch.source_index.enabled` 控制。当前 source index 复用 `batch.rag` 中的 embedding 模型、query/document task type、output dimensionality 和 `segment_lines`；`batch.source_index` 自身控制检索开关、命中数、相似度阈值、单条原文截断预算和独立存储目录。总字符预算是独立的每 chunk 分区预算（默认 880，写入 manifest 的 `char_budget_per_chunk`），不由 `top_k × char_limit` 推导。

```json
{
  "batch": {
    "rag": {
      "embedding_model": "gemini-embedding-001",
      "query_task_type": "RETRIEVAL_QUERY",
      "document_task_type": "RETRIEVAL_DOCUMENT",
      "output_dimensionality": 768,
      "segment_lines": 4
    },
    "source_index": {
      "enabled": true,
      "top_k": 4,
      "min_similarity": 0.72,
      "char_limit": 220,
      "store_dir": ""
    }
  }
}
```

启用后，普通 Batch manifest 会写入：

- `source_index_store_path`：实际使用的 source-only store 路径。
- `source_index_settings`：schema version、`top_k`、`min_similarity`、`char_limit` 和每个 chunk 的字符预算。
- `source_index_summary`：命中 chunk 数、source hit 数、命中率、截断次数、实际注入字符数、字符预算、metadata/stale 过滤数、相似度过滤数、检索失败数和失败原因。
- 每个 chunk 的 `source_index_stats`：查询字符数、命中数、metadata 过滤明细、截断数、store schema version 和 store 路径。

Prompt 中 source index 命中会进入独立的 `RELATED PROJECT CONTEXT` 分区，只包含 `Source excerpt`，不会混入 `RETRIEVED MEMORY`，也不会携带译文。`batch.source_index.enabled=false` 时不会读取 source store，也不会增加该 prompt 分区。

普通 Sync 使用同一 Source Index Store，不复制第二套索引格式。项目级开关 `sync_source_index_enabled`（配置键 `sync.source_index.enabled`）默认关闭；开启后为 TARGET 构建 source-only query，只注入与当前 embedding identity 完全兼容的命中，并使用独立的 top-k、相似度阈值、单条截断和总字符预算。没有 store、没有命中、检索失败或 identity 不兼容时降级为空命中，并在 prompt/manifest/doctor 中报告原因。RPG Maker MV 在单次计划准备内通过 `MvPlanRetrievalSession` 共享只读索引视图与检索缓存（冻结前再次做完整哈希校验），可用 `python scripts/benchmark_mv_source_index.py` 在离线合成数据上复现冷启动与热检索对比。MV 额外支持按 `json_path` 排序的本地上下文邻近归属标注、逐条菜单噪声隔离、保留语义占位符（`\V[n]` / `\N[n]` / `\P[n]` / `\G` / `%N`）的可见文本去重、以及跨幕／跨路线 `Provenance:` 与 `Boundary:` 防剧透标识，详见 [RPG Maker MV 同步文档](rpgmaker_mv_sync.md#章节路线与说话者证据文件可选)。

P5 的 provider 诊断在 Sync preview 和 Batch manifest 中保持同一口径：每个 retrieval / analysis layer
可带脱敏的 provider identity 与状态；plan 摘要汇总 `context_provider_downgrade_count`、
`context_provider_status_counts` 和 `context_provider_downgrade_reasons`。Source Index 的总预算裁剪会
额外记录 `source_context_budget_dropped_count` / `source_context_budget_exhausted`；Batch 的
`source_index_summary` 和 `project_analysis_summary`、Sync 每个文件的 `prompt_context_batches`
都会保留这些摘要，便于区分 disabled、missing、incompatible/rebuild、draft 和 stale，而不把凭据
写入 plan 或 manifest。

## 结构化剧情记忆

Structured Story Memory 是 glossary / translation-memory RAG 之外的可选上下文层。它不会调用额外 LLM 自动抽取图谱，也不依赖 Neo4j；启用后只读取本地 JSON，并把命中的结构化信息插入到 prompt 的 `STORY MEMORY` 分区。

Sync TranslationPlan 的配置指纹不会记录 Story graph 的绝对机器路径：项目内文件记录 POSIX 风格相对路径，项目外文件只记录 basename 与内容 SHA-256。这样 preview manifest 不暴露用户目录，同一图谱跨机器迁移时也保持稳定；图谱内容变化仍会改变配置指纹。

配置示例见 `translator_config.example.json`：

```json
{
  "batch": {
    "story_memory": {
      "enabled": false,
      "graph_file": "",
      "max_context_chars": 1200,
      "top_k_relations": 6,
      "top_k_terms": 12,
      "include_scene_summary": true
    }
  },
  "sync": {
    "story_memory": {
      "enabled": false,
      "graph_file": "",
      "max_context_chars": 800,
      "top_k_relations": 4,
      "top_k_terms": 8,
      "include_scene_summary": true
    }
  }
}
```

仓库提供了两个公开参考文件：

- `story_graph.schema.json`：正式的 JSON Schema，描述推荐的 `schema_version=1` 结构。
- `story_graph.example.json`：可复制后按项目修改的示例图谱。

`story_graph.json` 可以先手写或半自动维护，推荐结构类似：

```json
{
  "schema_version": 1,
  "characters": {
    "eileen": {
      "name": "Eileen",
      "zh_name": "艾琳",
      "speaker_ids": ["eileen", "eileen_side"],
      "aliases": ["Miss Eileen"],
      "style": "语气轻快，常吐槽，但关键时刻认真。"
    }
  },
  "relations": [
    {
      "left": "eileen",
      "right": "noah",
      "type": "close_friend",
      "note": "两人关系亲近，可以使用自然熟悉的中文语气。",
      "confidence": 0.85
    }
  ],
  "terms": [
    {
      "source": "Void Gate",
      "target": "虚空门",
      "note": "世界观核心术语，必须统一。"
    }
  ],
  "scenes": [
    {
      "file_rel_path": "chapter1.rpy",
      "line_start": 120,
      "line_end": 220,
      "summary": "艾琳和诺亚在天台讨论是否进入危险区域。",
      "characters": ["eileen", "noah"]
    }
  ]
}
```

为了兼容早期手写图谱，加载器仍接受 `terms` 对象映射、术语字符串条目，以及 `term` / `translation` 这类旧字段名；新图谱建议优先使用示例里的 `source` / `target` 写法。

加载 `story_graph.json` 时会做轻量基础校验：顶层集合类型、角色别名字段、关系 `left/right/confidence`、术语有效内容、场景行号与角色列表等明显问题会输出 warning。校验是非阻塞的；有效部分仍会被规范化后继续用于检索。

Batch `build` 生成的 `manifest.json` 会在 `story_memory_summary` 中记录 diagnostics，包括 `graph_file`、命中 chunk 数、命中率、characters / relations / terms / scenes 各类命中数量、总命中数、预算内格式化字符数，以及有多少个 `STORY MEMORY` 块会被 `max_context_chars` 截断。`split` 会按子包重新计算这些统计。

`repair` 在 `batch.story_memory.enabled=true` 时也会复用同一个 `context_engine/story_memory.py` 读取和格式化路径，为 repair request 注入受 `max_context_chars` 限制的 `STORY MEMORY` 块，并在 `repair_summary.json` 记录 repair job 的 Story Memory 命中统计。`probe` 只探测当前 package 里的既有 `requests.jsonl`，不会重新读取或刷新 `story_graph.json`；如果这些请求是在 Story Memory 启用时 build 出来的，probe 会自然测试已经写入请求的 prompt。

`relation_analyzer` 可以额外导出 `story_graph.seed.json` 候选数据，帮助从 Ren'Py 剧本里半自动整理 `speaker_ids`、候选角色和候选关系：

```bash
python extract_relations.py /path/to/game/tl/<language> --mode relation --story-seed-output <GameProject>/translation_context/story_memory/story_graph.seed.json
```

seed 中的关系统一标记为 `candidate`，只包含共场景、对话往来、相互提及、来源文件和 speaker 统计等可审查信息；如果同一输入目录里存在 `define e = Character("Eileen")` 这类 Ren'Py 角色定义，seed 会优先用定义名作为 speaker 名称候选。它不会自动断言恋人、敌人、上下级等强语义关系。建议人工确认并编辑后，再作为正式 `story_graph.json` 使用。

当前实现仍是 MVP：检索逻辑是轻量启发式，Neo4j 可视化导出，以及 sync 运行日志里的更完整 Story Memory diagnostics 还属于后续工作。

## RAG store 性能基准

为了在大项目规模下评估本地 RAG Store（`JsonRagStore`）的性能极限并防止退化，项目中包含了一个离线性能基准脚本 [benchmark_rag_store.py](../context_engine/benchmark_rag_store.py)。

### 运行方式

该脚本在本地离线运行，使用合成的随机向量记录，不依赖 Gemini Embedding API，也不需要真实的 API Key。

```bash
# 运行默认规模测试（100, 1000, 10000 条记录）
python -m context_engine.benchmark_rag_store

# 快速 Smoke 测试或自定义参数
python -m context_engine.benchmark_rag_store --sizes 10,100 --queries 5 --dim 768
```

### 测量指标说明

该基准工具在不同数据库规模（N）下测量并输出以下关键指标：

1. **Bulk Upsert (s)**：首次将 N 条记录批量写入空数据库并刷盘的时间。
2. **Load Store (s)**：清空内存后，重新从 `history.jsonl` 文件加载 N 条记录至内存的耗时。
3. **Zero-Hit Search (ms)**：针对 N 条记录，执行指定的随机向量查询（默认 `min_similarity=0.72`，基本无命中）的平均耗时。主要评估纯线性 Cosine Similarity 计算的开销。
4. **Cache-Hit Search (ms)**：针对 N 条记录，使用已存在于库中的记录向量进行查询（默认 `min_similarity=0.72`，保证至少 1 个匹配）的平均耗时。主要评估有命中时的排序、Slicing 和结果格式化开销。
5. **All-Match Search (ms)**：设置 `min_similarity=-1.0` 强行匹配全部记录时的平均查询耗时。主要评估全量参与排序和裁剪时的开销。
6. **Incremental Upsert (s)**：在已存在 N 条记录的数据库中，增量 Upsert 10 条新记录的耗时。由于当前实现需要全量重写 `history.jsonl`，该指标反映了频繁写入时的性能开销。
7. **File Size (MB)**：存储 N 条记录时 `history.jsonl` 在磁盘上的文件大小。

### 性能瓶颈与优化建议判定

运行结束后，脚本会根据实测数据动态提示优化建议：
- **Search 耗时阈值（50ms）**：若大规模下的 Average Search 超过 50ms，建议开启 **Norm Caching**（在内存中缓存向量范数，避免在 Cosine Loop 中重复计算）或引入 **NumPy 向量化**。
- **Upsert 耗时阈值（1.0s）**：若 Incremental Upsert 超过 1.0s，说明全量原子重写文件成为瓶颈，建议改用 **Append-only log + Compaction** 存储方案，或引入轻量数据库（如 **SQLite**）。

### 当前参考基线

以下结果来自 2026-06-16 在本地 Windows 开发环境运行默认命令：

```bash
python -m context_engine.benchmark_rag_store
```

参数为 `--sizes 100,1000,10000 --queries 20 --dim 768 --seed 42`。这些数字不是测试断言，主要用于记录当前实现的大致量级；不同机器、磁盘和 Python 版本会有波动。

| Scale (N) | Bulk Upsert (s) | Load Store (s) | Zero-Hit Search (ms) | Cache-Hit Search (ms) | All-Match Search (ms) | Incremental Upsert (s) | File Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.0415 | 0.0261 | 10.87 | 10.88 | 10.83 | 0.0461 | 1.67 |
| 1000 | 0.3703 | 0.2719 | 133.87 | 158.99 | 159.50 | 0.5616 | 16.68 |
| 10000 | 5.1964 | 3.9065 | 1554.64 | 1569.88 | 1652.19 | 6.0499 | 166.84 |

这组基线显示：当前 JSONL + 内存字典实现可以可靠完成 10,000 条合成记录的离线 benchmark，但 768 维向量的纯 Python 线性检索和增量写入时的全量重写已经在 10,000 级别明显超过阈值。后续优先级应是 search 侧的 norm cache / NumPy vectorization，以及 write 侧的 append-only log + compaction 或 SQLite 迁移评估。
