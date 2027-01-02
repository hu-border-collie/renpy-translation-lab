# 环境检查智能建议状态关联矩阵审核报告

文档地图：[docs/README.md](README.md) · 建议规则说明：[doctor_recommendations.md](doctor_recommendations.md)

> 本文是 **doctor 派生字段与决策漏斗的开发对照表**。用户可见建议文案与 GUI 入口名称见 [doctor_recommendations.md](doctor_recommendations.md) 与 [gui_workbench.md](gui_workbench.md)。
> 布局就绪后，上下文相关**必需准备与可选建议可并列输出**（见 `collect_doctor_recommendations`）。

GUI 摘要另有呈现生命周期：未检查、检查中、失败、过期均不表示有效就绪；只在已有结果与当前项目 / 已保存设置匹配时显示计数与结论。任务预检还绑定模型、执行方式和任务代次；旧回调不得覆盖新状态。这些是显示证据的有效期，不新增矩阵决策维度或写回授权。

---

## 1. 维度一：文件与目录结构状态 (Layout Status)

下表的 work / TL / SDK 派生针对 Ren'Py。MV 使用[独立材料模式](rpgmaker_mv_sync.md)：

| MV 事实 | 输出 | 计数与启动 |
| --- | --- | --- |
| 重复事件复用开启 | `mv_event_reuse`，目标冲突时 `engine.mv.reuse_conflict` | 待译按物理位置计，派发数单列。冲突时阻止启动，派发数未知。 |
| 缺少 engine，但所选目录／`www/`／标准 work 布局具有 MV 标记 | 自动识别 MV 并解析内容根 | 不添加文件或位置筛选；CLI 只读解析，GUI 选目录时保存。 |
| MV 独立原始源／已核对支持窗口尚未配置或路径不存在 | `mv_setup_required`、`engine.mv.setup_required`；CLI blocked | 计数未知；GUI 显示准备引导，翻译仍不可启动。若目录存在，同时附带只读 `mv_compatibility` 摘要。 |
| 静态兼容性调查发现缺失核心／插件、注册表不可解析、MV/MZ 混用、大小写冲突或草稿充当批准文件 | `mv_compatibility.compatibility_status=unsupported`；`mv_setup_required` 与 `mv_narrative` 均追加 `engine.mv.compatibility_unsupported`（`engine_status.status=blocked`） | blocked（`EXIT_BLOCKED=4`）；GUI 同样显示 `blocked` 并列出阻断项；不会放行，也不会修改原文件或旧批准。 |
| 显式 Ren'Py 与 MV 材料冲突，或检测到 MZ | `engine.project_mismatch`；blocked | MV 可通过「准备 MV 项目」保存识别结果及必要材料；MZ 仍不支持。 |
| 源／目标／窗口缺失、漂移或不可读 | `engine.mv.material_invalid`；blocked | 扫描失败计数为未知，不补零。 |
| 覆盖审阅缺失、pending、stale 或不满足 policy | `engine.mv.scope_review_required`；blocked；`details.review_status` 区分状态 | 保留已测计数，禁止启动；GUI 提示待覆盖核对，导出／导入入口位于完整详情之前，底层读取错误仅放详情。 |
| 保存的默认执行方式开启 MV StoryMemory／Project Analysis 注入 | `engine.mv.context_unsupported`；blocked | 关闭对应 Sync / Batch 的相关层后重新检查。 |
| 默认执行方式的原文索引／历史库禁用或缺失 | `mv_preparation.*.status=disabled/missing`；`prepared=false`，计数 null | 已启用但未准备时 preflight warning；Sync / Batch 降级为空检索。 |
| 源、范围或审阅输入漂移（含 `reviewed_history_file` 切换／清空）／embedding 身份不兼容／准备失败 | `stale/incompatible/failed`；`prepared=false`，计数 null | 显式重新 bootstrap；不能显示为 ready。 |
| 当前身份的库实际准备完成 | `ready`；`prepared=true`，实际计数（含 0） | 实际检索零命中另记 `zero_hits`；空库为 `prepared_empty_store`。 |
| 材料和独立审阅有效，存在待处理叙事条目 | 默认 Batch 为 `start_pending_batch`，否则 `start_pending_sync` | 翻译开放 Gemini Batch 与耐久 Sync；预处理另有同步关键词及两种 bootstrap。 |
| 当前已审阅叙事范围无待处理条目 | `mv_scope_no_pending` | 全游戏覆盖和原生验收仍未确认。 |

这是环境检查的最底层，决定项目所处的物理阶段，也是判定是否存在“阻断级”异常的基础。

| 评估字段 / 派生事实 | 校验逻辑与物理路径 | 对应含义 |
| :--- | :--- | :--- |
| **`is_work_root`** | 检查当前工作路径 `base_dir` 的最后一级文件夹名是否为 `work` (大小写不敏感)。 | 判断用户是否在隔离的沙盒工作区 (`work`) 下运行。 |
| **`work_exists`** | 检测 `work_dir`（默认指向 `base_dir/work`）文件夹在物理磁盘上是否存在。 | 判断工作目录是否存在。 |
| **`work_empty`** | 调用 `legacy.is_work_dir_empty()`，校验 `work/game/` 是否为空或不存在。 | 判断工作区是否为空（即尚未进行任何 bootstrap 复制）。 |
| **`original_game_exists`** | `resolve_original_game_dir()` 优先接受已配置且存在的 `SOURCE_GAME_DIR`，否则只检查 `<project>/original/game`。 | 判断原始游戏目录是否可用。 |
| **`work_bootstrap_allowed`** | `work_dir_bootstrap_allowed()` 只判断 work 目录是否不存在或为空；生成 `BOOTSTRAP_WORK` 建议时还会另外要求 `original_game_dir` 存在。 | 区分“work 可写入”与“已有来源可复制”两个事实。 |
| **`tl_exists`** | `os.path.isdir(tl_dir)` 判定翻译语言子目录是否存在。 | 判定翻译输出目录（默认 `game/tl/schinese`）是否存在。 |

### ➔ 派生的 `layout_status` 四大基线状态：
- **`switch_to_work`**：当前在原游戏目录，但工作区 `work` 已有内容或原游戏有可处理资源。
- **`failed`**：没有 `work` 目录，且找不到 `original/game` 资源，处于无法初始化的损坏状态。
- **`attention`**：处于 `work` 目录，但没有检测到翻译文件，需要先做准备目录或生成模板。
- **`ready`**：处于 `work` 目录，且翻译模板就绪，可以直接执行翻译。

---

## 2. 维度二：翻译数据与计数状态 (Metrics & Counts)

当目录结构正常时，环境检查将深度扫描翻译文件夹中的 `.rpy` 脚本以计算进度与漏译统计。

| 评估字段 / 派生事实 | 扫描的正则与算法依据 | 对应含义 |
| :--- | :--- | :--- |
| **`rpy_files`** | 统计 `counts['rpy_files']` (翻译目录下所有的 `.rpy` 脚本数量)。 | 模板文件数。为 0 时表示未生成任何模板。 |
| **`translate_blocks`** | 匹配以 `translate <language> <label>:` 开头的对话翻译块。 | 对话翻译块总数（剧情句子的总行数基准）。 |
| **`commented_original_lines`** | 统计对话翻译块内部，以 `#` 开头的原文备份注释行。 | 作为重配对、RAG 或订正的上下文对照基准线。 |
| **`old_lines`** / **`new_lines`** | 匹配界面字符串块中的 `old "..."` / `new "..."` 数量。 | 界面文本原文/译文行数（如果不等，会触发“行数不一致”的格式警报）。**空白模板也会有 `old` 行，不能当作已有中文译文。** |
| **`translated_task_count`** | `summarize_translation_progress()`：目标行中已含汉字的任务数。 | 真实中文译文进度；`0` 表示尚未产生可检索的历史译文。 |
| **`has_existing_translations`** | 派生：优先 `translated_task_count > 0`；报告缺少该字段时按全新初译处理（`False`），不再用 `translate_blocks`/`pending`/`old_lines` 推断。 | 判定当前项目是“全新初译”还是“已有旧译（增量补译）”；仅后者才适合建议启用 RAG。 |
| **`pending_task_count`** | `collect_pending_file_jobs()` 提取出的所有待翻译任务数。 | 过滤掉纯数字、纯标点、URL 等无效翻译后，剩余需提交翻译的行数。空目标若带有可译的注释原文或 `old` 原文，计入待译，不计入 `translated_task_count`。 |
| **`pending_is_minor`** | 派生：`pending < 50` 或 `pending / baseline < 0.01` | 剩余翻译量是否已经微乎其微（对应项目基本译完）。 |

---

## 3. 维度三：Ren'Py SDK 与模板生成能力状态 (Template Mode)

当项目缺少翻译模板时，决定如何指导用户完成模板生成环境配置。

| 配置文件关联项 | 校验逻辑与物理检测 | 对应建议与 UI 模式影响 |
| :--- | :--- | :--- |
| **`prepare.enabled`** | `translator_config.json` 中的 `"prepare": { "enabled": ... }` 开关。 | 准备工作（包括 RPA 解包、生成 tl 模板等）是否被允许执行。 |
| **`prepare.renpy_sdk_dir`** | 检测配置路径下是否有 `renpy.exe` 或启动器脚本。 | SDK 路径配置。 |
| **`can_generate_template`** | 检查 SDK 目录、或者系统 PATH 里的 `renpy`、或者 custom 命令是否可用。 | 派生：当前系统环境是否具备自动生成模板的执行能力。 |
| **`mode` (检查模式)** | 派生结果：<br>1. **`existing_tl_only`**（有翻译文件，不管 SDK 在不在）<br>2. **`can_generate_template`**（无翻译文件但 SDK 可用）<br>3. **`blocked_missing_template`**（无翻译文件且无法生成） | 决定项目在模板生成能力上的分类状态。若为 `can_generate_template`，GUI 翻译按钮会自动变为 **“生成翻译模板”** 并重定向点击目标。 |

---

## 4. 维度四：上下文存储库状态 (RAG & Source Index Context)

确保翻译时的检索增强功能和原文索引功能处于健康、可用状态。

| 配置文件关联项 | 校验逻辑与物理文件 | 派生状态与建议影响 |
| :--- | :--- | :--- |
| **`batch.rag.enabled`** | 控制是否使用历史翻译记忆库。 | RAG 模块开关。 |
| **`batch.rag.store_dir`** | 检测该路径下是否存在 `history.jsonl` 和 `metadata.json`。 | RAG 记忆库物理文件存在性。 |
| **`rag_needs_bootstrap`** | `enabled` 开启，且物理库不存在，或历史记录数 `history_records <= 0`。 | **必需准备**：记忆库未就绪。根据 `bootstrap_on_build` 配置，建议手动预建或提示会在 build 时自动暖库。 |
| **`batch.source_index.enabled`**| 控制是否使用原文上下文索引。 | 原文索引开关。 |
| **`source_index_needs_bootstrap`** | `enabled` 开启，且物理库不存在，或索引片段数为 0，或索引数少于预期数量。 | **必需准备**：原文索引未建立（`missing`）或建立不完整（`incomplete`）。 |
| **`embedding_compatible`** | Batch RAG / 原文索引 store 的 document identity 与当前 Batch query backend/provider/model/dimension 比较。仅在对应 Batch 开关启用时计算。 | 不兼容时 **必需准备**：`rebuild_rag_store` / `rebuild_source_index_store`，到「上下文库」重新预建；查询不会混用向量。 |
| **`sync_embedding_compatible`** | 同一 store 与当前 Sync embedding identity 比较。仅在 Sync RAG / Source Index 启用时计算。 | 不兼容时同样给出 `rebuild_*`；Batch 关闭但 Sync 开启时也会检查。`embedding_load_error` / `sync_embedding_load_error` 记录加载期回退原因（仅 Gemini 解析失败会回退）。 |

---

## 5. 维度五：项目资产关联与冲突状态 (Assets & Conflicts)

校验术语表、翻译规范和角色记忆是否存在路径偏移、缺失或内容冲突。

| 资产文件 | 检测逻辑与物理位置 | 对应报警/处理机制 |
| :--- | :--- | :--- |
| **术语表 (`glossary.json`)** | 1. 相对路径（含裸名 `glossary.json`）一律相对当前 work 解析，不再优先落到工具目录；<br>2. 用 `paths_match_project()` 检测解析结果是否与当前 `base_dir` 严格匹配；<br>3. 检测文件是否存在。 | 1. 绝对路径仍指向其他位置：报**配置路径偏移警告**（可用「切换项目」强制同步）；<br>2. 物理缺失：报**缺失警告**（降级使用默认保留词）。 |
| **风格规范 (`macro_setting.md`)**| 1. 检测文件是否存在；<br>2. 用 `paths_match_project()` 检测。 | 同上。偏移报**偏移警告**；物理缺失报**缺少风格指引警告**。 |
| **术语/记忆冲突** | 对比术语表 `normalize_map` 和剧情记忆 `story_graph.json` 实体表。 | **术语冲突警告**：如果两者对同一个词给出了不同的翻译设定，会报出冲突，要求人工统一。 |
| **生成目标** | `generation.target_language`（省略为 `schinese`）。 | 非 `schinese`：**需要处理**的警告，并在调用模型前失败。目录语言为 `japanese` 等已知 Ren'Py 语言时只提示「目录 ≠ 生成目标」，不阻断。 |

---

## 6. 维度六：模型路由启动前状态

`doctor.model_routing` 分别解析 `sync` 与 `gemini_batch` 计划，但不调用模型：

| 状态/问题码 | 判定 | doctor / 任务启动行为 |
| :--- | :--- | :--- |
| **`ok`** | 两种计划的路由、profile、能力与可判定凭据引用均有效。 | 不增加模型路由 warning。 |
| **`attention`** | 任一策略的任一阶段存在机器可判定问题。 | 只增加 warning；**不**改变 doctor 退出码，也不等于 CLI envelope 的 `status=blocked`。 |
| **`MODEL_PROFILE_INVALID`** | adapter、模型格式、阶段引用或能力覆盖无效。 | doctor 显示 warning；活动阶段启动前以退出码 5 拒绝。 |
| **`MODEL_ROUTE_CAPABILITY_MISSING`** | profile 不具备所选策略要求的同步生成、Gemini adapter 或远程 Batch 能力。 | 同上，并在 `missing_capabilities` 中列出缺项。 |
| **`MODEL_PROFILE_CREDENTIAL_REF_MISSING`** | 可明确判定的 env/keyring 引用为空。 | 同上；报告只记录引用，不记录凭据值。 |

`model_routing.status` 只有 `ok` / `attention`。`blocked` 只用于任务启动时的
`routing_validation_error`，不会出现在 doctor 这份快照里。

doctor 会检查完整计划以便提前暴露配置问题；真正启动任务时只检查该任务的活动
阶段及其引用 profile。因此未参与当前任务的终审、A/B 或项目分析配置不会误阻断
其他任务。路由 warning 会让 GUI 显示“需要注意”，但不替代活动阶段的启动门禁。

---

## 7. 维度七：引擎、schema 与写回前置状态 (`engine_status`)

| SugarCube `sugarcube_html` 状态 | 用户可见结果 |
| --- | --- |
| 支持的源版本、当前覆盖审阅、已选目标、新的独立输出路径 | `ready`，可启动耐久 Sync |
| 源或路径无效、含静态相对资源、审阅缺失或过期、无目标、输出已存在 | `blocked`，显示具体准备项 |
| 已完成的运行 | 执行 `check` 获取当前写回决定和绑定的 HTML 预览 |

`doctor.engine_status` 是只读的 adapter / schema / snapshot / 写回前置快照。每次 doctor
最多复用一次 live adapter 扫描（`_collect_doctor_translation_progress` 返回的 snapshot），
不再二次扫描 TL；它不调用模型、不写回文件。`status` 取 `ok` / `attention` / `blocked`，
`blocked` 会同时抑制 workflow state，并让 doctor machine envelope 返回 `status=blocked`。

| 检查块 | 读取的事实 | 稳定 reason code（`issues[].code`） |
| :--- | :--- | :--- |
| **capabilities** | `RenPyAdapter.capabilities()`、`behavior_digest()`、共享 protocol / schema 常量；`has_tl_files` 事实。 | `engine.adapter.protocol_mismatch`、`engine.adapter.localization_mode_unsupported`、`engine.adapter.writeback_capability_missing`、`engine.adapter.source_inventory_missing`、`engine.writeback.catalog_missing`、`engine.adapter.behavior_digest_missing` / `_unavailable`。 |
| **live** | 本次扫描的 `ProjectDiscovery` / `CandidateInventory` / `CoverageReport`：engine、adapter version、localization mode、source/snapshot fingerprint、locator engine 与 `locator_schema_version`、candidate schema、report invariant。 | `engine.live.*_mismatch`、`engine.inventory.*_mismatch`、`engine.coverage.*_mismatch`、`engine.locator.engine_mismatch` / `schema_mismatch`、`engine.candidate.schema_mismatch`、`engine.coverage.invariant_errors`。 |
| **snapshot** | `logs/project_snapshots/` 下最新的 `project_snapshot.json`（只读 manifest，不加载 occurrence JSONL）。 | `engine.snapshot.invalid`、`kind_mismatch`、`schema_unsupported`、`digest_schema_unsupported`、`engine_mismatch`、`adapter_outdated`、`coverage_schema_unsupported`。 |
| **catalog** | `CoverageReport.catalog_freshness` / `catalog_provenance` / `source_changed_during_scan`。Ren'Py 只能推断 provenance，因此通常给出 info 级 `engine.catalog.freshness_unknown` 与 `engine.catalog.provenance_inferred`；recorded fingerprint 与 live 不一致时给 `engine.catalog.recorded_source_stale` warning。 | 同上。 |
| **writeback** | `latest_manifest` 的 manifest version、`translation_plan` fingerprint / `source_identity`、`durable_sync_source` 委派标记。 | `engine.writeback.manifest_invalid`、`legacy_manifest`、`plan_fingerprint_mismatch`、`source_stale`、`source_identity_check_failed`；Durable Sync / 非 Batch strategy 标记为 `delegated`，由各自 run-store / plan 合同处理。 |

`engine.snapshot.schema_unsupported` 等 snapshot 兼容问题只影响 `snapshot` 检查块，不会
让 doctor 变成 blocked；`plan_fingerprint_mismatch` 等当前包无法安全 apply 的错误才是
`blocked`。`source_stale` 为 warning：apply 仍会拒绝，但项目可以先重建包再写回。

---

## 8. 决策流（基于优先级的漏斗抑制逻辑）

决策分两段：布局 / 模板阻断仍通过漏斗提前返回；布局就绪后，上下文建议改为累计收集，并按“必需在前、可选在后”输出：

```text
========================================================================================
 优先级 1: 路径与隔离阻断 (Blocking)
----------------------------------------------------------------------------------------
 [条件] 1. layout_status == 'switch_to_work' 
        ──> 触发建议：SWITCH_TO_WORK 且若允许则同时触发 BOOTSTRAP_WORK。
 [条件] 2. work_bootstrap_allowed 
        ──> 触发建议：BOOTSTRAP_WORK。
        ➔ 拦截返回：不继续往下运行。

========================================================================================
 优先级 2: 模板生成阻断 (Blocking)
----------------------------------------------------------------------------------------
 [条件] 1. 无 rpy_files 且 prepare_enabled 为假
        ──> 触发建议：ENABLE_PREPARE。
 [条件] 2. 无 rpy_files 且 can_generate_template 为真
        ──> 触发建议：GENERATE_TEMPLATE。
 [条件] 3. 无 rpy_files 且 属于 blocked_missing_template
        ──> 触发建议：INSTALL_SDK_GENERATE_TEMPLATE。
        ➔ 拦截返回：不继续往下运行。

========================================================================================
 优先级 3: 辅助索引与记忆库未预建 (Required)
----------------------------------------------------------------------------------------
 [条件] 1. source_index_needs_bootstrap == 'missing' / 'incomplete'
        ──> 触发建议：BOOTSTRAP_SOURCE_INDEX / BOOTSTRAP_SOURCE_INDEX_INCOMPLETE。
        ➔ 加入必需建议集合，继续评估其他上下文条件。
 [条件] 2. rag_needs_bootstrap 
        ──> 触发建议：BOOTSTRAP_RAG 或 BOOTSTRAP_RAG_OR_WARM_ON_BUILD。
        ➔ 加入必需建议集合，继续评估可选质量建议。

========================================================================================
 优先级 4: 可选质量优化建议 (Optional)
----------------------------------------------------------------------------------------
 [条件] 1. 补译量大 (pending >= 150) 且有旧译，但未开启 RAG
        ──> 触发建议：ENABLE_RAG_FOR_CONSISTENCY。
 [条件] 2. 全新项目 (has_tl 且无旧译) 且未开启原文索引
        ──> 触发建议：ENABLE_SOURCE_INDEX_FOR_NEW_PROJECT。
        ➔ 与优先级 3 的累计结果合并；输出时必需建议在前、可选建议在后。

========================================================================================
 优先级 5: 环境已完全就绪 (Ready)
----------------------------------------------------------------------------------------
 [条件] 没有任何待处理项 
        ──> 建议列表返回空 []，GUI 显示环境就绪状态。
 [条件] pending_task_count == 0 且 report.coverage.completion == 'unconfirmed'
         ──> workflow_state = coverage_unconfirmed（#424 P6）；GUI 不得显示“项目已译完”，
              Batch build / translate-preflight 以 COVERAGE_UNCONFIRMED 拒绝完成声明。
 [条件] pending_task_count == 0 且 coverage 已确认或缺失 coverage 证据
         ──> workflow_state = no_pending_lines（保持既有行为）。
========================================================================================
```
