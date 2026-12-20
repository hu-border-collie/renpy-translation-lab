# Engine Adapter、覆盖审计与安全写回

文档地图：[docs/README.md](README.md)

当前已交付 #265 的 P1 与 P2，并由 #330 实现 P3 的只读项目版本快照与
reconciliation，由 #354 / PR #358 实现 P4 译文复用候选与人工确认：同步翻译预览、
普通 Batch translation build，以及 revision preview/apply 通过 `RenPyAdapter` 的
relocation、validation 和声明式 writeback plan；公共层重新校验 plan 后，仍由既有
workflow 执行 check→apply、路径约束、事务恢复和 atomic write。P3 在这条写回路径
之外保存 source-only occurrence 证据并比较两个版本，不会复用译文、确认 lineage
或修改游戏文件。P4 的唯一写回入口是把已接受候选写入 Batch 结果 JSONL，之后仍走
`check` → `apply`。

已在两部私有 Ren'Py 项目的副本上完成 P1–P4 门禁实测；摘要见
[真实项目门禁实测](#真实项目门禁实测)。P5 TyranoScript V600+ 已交付发现、
inventory、coverage、occurrence extraction、relocation、译文验证，以及原生语言
JSON 的声明式语义写回和多 catalog / `lang_set` 完整性门禁。Tyrano 的 CLI / GUI / doctor
产品端到端入口未纳入 #265 的 P6 收尾范围；P6 的 Ren'Py 产品回归与 Tyrano
离线 corpus 已交付，见[P6 边界](#p6-离线端到端回归与边界)。

## 当前边界

| 层 | 当前职责 |
|---|---|
| `engine_adapters/contracts.py` | engine-neutral protocol、capability、candidate、occurrence、validation / writeback 的版本化信封 |
| `engine_adapters/renpy.py` | Ren'Py 项目发现、`.rpy` inventory、分类、source marker、speaker、translate block / occurrence / ordinal、只读 occurrence 提取 |
| `engine_adapters/tyrano.py` | TyranoScript V600+ `.ks` inventory、原生语言 JSON 对账、occurrence extraction、译文校验与 `json_catalog_set` plan |
| `engine_adapters/rpgmaker_mv.py`、`project_config.py`、`execution/mv_sync.py`、`execution/mv_batch.py` | [MV 首期支持矩阵](rpgmaker_mv_sync.md#首期支持矩阵)限定核心、插件与已审阅位置。耐久 Sync 和 Gemini 直连 Batch 共用独立源／目标、双快照检查与原子写回。 |
| `engine_adapters/sugarcube.py`、`sugarcube_markup.py` | SugarCube 2.37.3 单文件 HTML 离线发现、覆盖、正文与静态选项提取、声明式写回计划和内存预览 |
| `engine_adapters/coverage.py` | 独立校验 inventory invariant、生成稳定 digest、导出 coverage/review package、导入并校验人工或 Agent review |
| `engine_adapters/writeback.py` | 公共 plan schema、source snapshot、相对路径、文件 hash、span / JSON path、冲突和 plan digest 校验；只在内存中渲染，不持有 writer |
| `engine_adapters/versioning.py` | P3 `GameVersion` / `ProjectSnapshot` / source-only `UnitOccurrenceRecord`、JSON/JSONL 导入导出、只读 reconciliation 与 freshness 校验 |
| `quality_review/translation_core.py` | 唯一的 `TranslationUnit` / `ModelResult` 核心模型；adapter 不创建第二套翻译单元 |
| sync / Batch / revision workflow | 模型调用、prompt、progress、manifest、preview/check/apply、RAG / Source Index 回灌；atomic writer 仍在 workflow/common 层 |

P2 的 Ren'Py `relocate_occurrences()` 先按 identity v2，再在同一 localization 文件内按
source/context evidence 做唯一重定位；content evidence 还需达到最低结构分
（`CONTENT_EVIDENCE_MIN_SCORE`，默认 140，排除仅“同文件+同原文”的 125 分弱匹配），
同分并列时仍返回 `common.locator.unresolved`。TyranoScript 先按 identity v2 匹配，
发生行移动时只接受同一 `.ks`、同一 parser 值和同一 tag/parameter 语义的唯一候选；
重复文本无法唯一定位时同样拒绝。`validate_translation()`
输出版本化 `ValidationResult`。Ren'Py 的 `build_writeback_plan()` 产生
`text_span_replace`（单行）或 `multiline_text_span_replace`（跨行，使用 `end_line`
与半开 `end_col`）；TyranoScript 只对既有原生 catalog row 产生
`json_catalog_set`，不会直接改写 `.ks`。公共消费者会在 check 和 apply 的二次源重读
后再次校验 source snapshot、文件 hash、半开 span或 JSON path、目标当前值、相对路径和
plan digest；旧消费者遇到未知 operation kind 会 fail closed，adapter 没有文件写入权限。keyword、Project Analysis 与 Final Review 的
独立扫描入口不在本阶段扩大范围。

## SugarCube 离线核心

`SugarCubeAdapter` 实现共享 Engine Adapter 合同。通过 `ProjectDiscoveryRequest` 把原始 `.html`
路径传入 `project_root`，`localization_root` 留空。用 `inventory_candidates()`、`audit_extraction()`
和 `behavior_digest()` 的结果调用 `build_coverage_report()`，再向 `extract_occurrences()`
传入已审阅的 candidate ID。
`validate_translation()` 校验正文与链接标签。`render_html()` 根据当前源快照和验证结果返回
完整的译版 HTML 字节，复核段落身份、宏和链接结构，保留原始 BOM 和换行。

首版识别段落中的普通正文、HTML 标题、受限条件宏和静态选项。脚本、图片属性、动态表达式
和无法解析的语法可在覆盖报告中定位。CLI 与 GUI 使用耐久 Sync 核心冻结场景请求、恢复定点重试，
经正式检查和 HTML 预览后写入独立译版。操作见 [SugarCube 同步流程](sync_workflow.md#sugarcube-单文件-html)。
验收范围见
[SugarCube 适配计划](plans/twine-sugarcube-adapter.md)与
[#613](https://github.com/hu-border-collie/renpy-translation-lab/issues/613)。

## 扫描与等价性

一次 Ren'Py translation build 只建立一个不可变扫描快照；MV 的完整材料审计与请求筛选见[MV 产品路线](rpgmaker_mv_sync.md)：

1. `discover_project()` 按现有 include allowlist 读取目标语言目录下的 `.rpy`；
2. `inventory_candidates()` 独立枚举字符串、source marker 和解析错误区域；
3. 旧 `collect_tasks_with_progress()` 与 `scan_all_translation_units()` 作为 P1
   等价性来源，保留 task 集合、identity v2、speaker、source 和 span；
4. 公共 coverage 层校验每个 candidate 恰有一个分类；
5. 只有 `translatable` / `already_translated` candidate 可以变成
   `Occurrence[TranslationUnit]`。空的 `e ""` / `new ""` 目标只要注释原文或
   `old` 行仍有可译原文，就进入 `translatable`（reason `renpy.empty_target`），
   不得标成 `already_translated`。原文也为空时进入 `explicitly_excluded`
   （`renpy.empty_source`）。

合法但当前不支持的动态字符串进入 `unsupported`；未配对 source marker、字符串
tokenize 失败、AST/literal 解析失败进入可定位的 `parse_error`。这些项目不会再因为
旧扫描器的宽泛异常处理而被当作“没有文本”。

带 `with` 从句的 say 行（`m "…" with vpunch` / `hpunch`，生成的 TL source marker
同样带从句，另含 `nointeract` / `id confirm` 等 say 附加 clause）由 adapter 与
revision corpus 共用的 source marker 正则识别，并核对 marker 与目标行的说话人前缀
和尾随从句 token；属性访问、嵌套调用、从句内部空格差异与目标行行尾注释均可配对，
从句不进入
原文；task 视图、identity 视图与 corpus 对同一 span 的覆盖一致。无 marker 的既有目标
语言 say 行（#462）仍分类为 `already_translated` 并保留 `source_marker_missing`
证据，但 adapter 不再合成空 `unit_id`：两个旧扫描视图都没有该 span 时，使用稳定的
locator 身份 `<file>:<block>:loc:<line>:<col>`，并在 candidate evidence 标
`identity_source=locator_fallback`。空目标（`m ""`）在 revision corpus 中仍按既有
`should_include_revision_entry` 排除，因为它属于 pending 任务而不是订正候选；task /
identity / occurrence 视图保留该 span。若快照仍收到空 `unit_id`（例如手写
occurrence），`build_project_snapshot` fail closed 并返回稳定
`ADAPTER_UNIT_ID_MISSING` 与文件 / 行 locator，CLI 机器 envelope 可直接解析。

双字符串 say 行（`# "Guard" "Hello, traveler."` / `"守卫" "你好，旅人。"`）
按注释和目标行的 token 结构及目标半开列 span 一一配对：角色名与正文各有独立
source、target、identity 和 occurrence；`with vpunch` / `hpunch` 从句、转义引号与
反斜杠不进入正文 source。`translator_runtime.paired_tl_comment_literals()` 是
adapter、task / identity 扫描和 revision corpus 共用的解析合同；形状或从句不匹配时
不从整行、首个字符串或同文案兜底，未配对 marker 由 inventory 诊断
`renpy.source_marker_unpaired`。正文为空时它仍是待翻译任务，revision corpus 仅排除
该空目标 span，并保留同一行已译角色名 span。

修复前的双字符串产物需要从当前文件集重新扫描、导出 project snapshot、
TranslationRecord、revision corpus 和 review index。角色名的 identity v2 一般不变；
正文原先以角色名构造的 unit ID 会改为以正文 source 构造，正文 source 与 record
digest 也相应改变。`source_binding.source_digest` 是文件集摘要；文件未改时它可保持
相同，但不能代替逐条 unit ID、source、target 和 locator 校验。单字符串条目保持
原有 ID 规则。旧 corpus 合并的 source 与新 records 不匹配；旧正文 record 的
ID/source 与新 corpus 不匹配。review index
仍检查 source binding、目标语言、文件/行 locator、source/target 与文件快照摘要，
对 stale、冲突或跨项目证据拒绝附着；重新导出不是将旧 record 按文字迁移到新 ID。

## Coverage 产物

同步预览写入：

```text
logs/sync_runs/<run>/coverage/
```

普通 Batch translation build 写入：

```text
logs/batch_jobs/<package>/coverage/
```

目录内包含：

| 文件 | 含义 |
|---|---|
| `coverage_candidates.jsonl` | 全部 candidate、opaque locator、分类、scope、reason code 与证据 |
| `coverage_report.json` | source / adapter / rules digest、分类计数、catalog provenance 与自动状态 |
| `coverage_review.md` | 供人工或 Agent 对照原脚本检查的只读清单 |
| `coverage_review_template.json` | 结构化 review 输入模板；自动报告不会把自己标记为已核对 |

这些文件不加入 manifest v2，也不改变现有 stdout/JSON 命令合同。adapter 本身没有
文件写入 API；产物由公共 coverage 层写到 workflow 已创建的日志包中，不会修改
`.rpy`。

自动状态含义：

- `ready`：inventory invariant 成立，且没有未知、解析失败、不支持或 provenance
  警告；
- `attention`：可以进入独立核对，但存在 unsupported、弱 catalog provenance 等；
- `block`：存在 `unknown` / `parse_error`、source 扫描中变化或 inventory invariant
  失败；
- `stale`：保存的 report/review 与当前 source、adapter、规则或 coverage digest
  不再一致。

Ren'Py P1 只能从现有 TL 脚本推断 catalog provenance，因此自动报告通常为
`attention`。P1/P2 不把该状态接入 `check -> apply` 写回门禁，以保持行为兼容；
P6（#424）开始接入**完成声明门禁**：零待译时，只有 coverage 为 `ready` /
`attention` 且没有 `unknown` / `parse_error` / inventory invariant / source-change
证据，才允许声明“没有待翻译内容”。否则：

- `doctor` 输出 `workflow_state=coverage_unconfirmed`，并在报告中给出 coverage
  状态、分类计数、digest 与稳定 reason；
- `translate-preflight` 以 `COVERAGE_UNCONFIRMED` error risk 阻断启动；
- Batch `build` / `submit` 以结构化错误 `COVERAGE_UNCONFIRMED` 拒绝，不再返回
  `no_work` 成功。

coverage review 的硬门禁（#424 P6 Slice 2）已接入：review 记录约定为
`<game_root>/translation_context/coverage_review.json`，由
`evaluate_coverage_gate` 同时校验 coverage 与 review（freshness、policy、
unresolved findings）。`project-analysis-publish` 在写入 published 前要求 gate
confirmed（`--force` 不绕过）；Final Review readiness 在 gate 未确认时拒绝，即使
`pending=0`。doctor 的 `coverage` 块会显示 review status / policy / unresolved
findings / gate 状态与稳定 reason。

P6 提供两个只读 / 本地命令（不调用模型、不要求 API Key）：

```bash
python gemini_translate_batch.py coverage-status --limit 20 --output json
python gemini_translate_batch.py coverage-review-import --file review.json --dry-run --output json
```

- `coverage-status` 现场扫描项目，输出 coverage 状态、分类与 reason 计数、gate
  状态/reason、review 状态，以及未解决候选（`unknown` / `parse_error` /
  `unsupported`）的 locator 摘要。`--output json` 走版本化 envelope；
  `--strict-exit-codes` 与 doctor 保持一致：confirmed=0、需要处理（含
  `coverage_unconfirmed` / `review_missing` / `review_stale` / policy 不满足）=2、
  `review_invalid`=3。
- `coverage-review-import` 校验 review schema、freshness、policy 与 findings，并把
  记录原子写入 `<game_root>/translation_context/coverage_review.json`；pending 与
  stale review 分别以 `COVERAGE_REVIEW_PENDING` / `COVERAGE_REVIEW_STALE` 结构化
  拒绝，`--dry-run` 只校验不写盘。

doctor 的 `engine_status` 块（#424 P6 Slice 3b）把 adapter capabilities / protocol、
live scan 的 locator 与 candidate schema、最新 `logs/project_snapshots/*/project_snapshot.json`
的 schema/engine/adapter 兼容性、coverage catalog provenance，以及 `latest_manifest`
的 plan fingerprint / source identity 统一为稳定 `issues[].code`（`engine.*`）。该块不
调用模型、不写盘，并复用 doctor 已有的 live adapter scan。任一 `error` 会让该块
`blocked` 并让 doctor envelope 返回 `status=blocked`；`source_stale` 等写回问题为
warning，实际 `check` / `apply` 仍按 `validate_batch_translation_plan_before_dispatch`
拒绝。字段与 reason code 清单见
[doctor 状态矩阵](doctor_states_matrix.md) 与
[doctor 建议机制](doctor_recommendations.md)。

## Review provenance

`coverage_review_template.json` 必须由核对者另存或填写：

- `reviewer.type` 只能是 `agent` 或 `human`；
- 已完成记录必须提供 reviewer ID、确认时间；Agent 还必须记录 tool 或 model；
- `agent_reviewed` 不能伪装为 `human_reviewed`；
- findings 使用稳定 code，并显式记录是否解决；
- `human_required` 策略不能由 Agent review 满足；
- source、adapter、rules 或 coverage digest 变化后，旧 review 校验结果为 `stale`。

发现漏项时应修 adapter/parser 或添加后续定义的结构化 extraction override，然后重新
执行 inventory → audit → review；不能只把漏掉的文本手工塞进 review 文件继续翻译。

## P3 项目版本快照

P3 提供两个离线命令：

```powershell
python gemini_translate_batch.py export-project-snapshot `
  --version-id 1.4.0 `
  --source-revision game-build-140 `
  --output-dir logs/project_snapshots/game-1.4.0

python gemini_translate_batch.py reconcile-project-snapshots `
  logs/project_snapshots/game-1.3.0/project_snapshot.json `
  logs/project_snapshots/game-1.4.0/project_snapshot.json `
  --output-dir logs/project_reconciliations/1.3.0-to-1.4.0
```

`export-project-snapshot` 复用一次完整 adapter discovery / inventory / coverage /
occurrence 扫描，输出：

- `project_snapshot.json`：`GameVersion`、engine/adapter/schema、source files、coverage
  digest、review digest/status、分类计数、snapshot digest；
- `unit_occurrences.jsonl`：opaque locator、source text、speaker、前后 occurrence
  context 和 content fingerprint。该文件不保存 `current_translation`，不是 P4 的译文
  历史存储。

可用 `--coverage-review <FILE>` 冻结已经完成并通过现有合同校验的人工 / Agent review；
未提供时，快照会明确冻结 `pending` review，而不是伪造覆盖确认。相同稳定输入与
`version-id` 产生相同 snapshot digest；`generated_at` 不参与 digest。

`reconcile-project-snapshots` 只读取两个已保存的快照，按以下证据优先级产生一对一
候选：

1. 已确认 lineage；
2. opaque locator 完全一致；
3. content fingerprint 完全一致；
4. 原文一致的移动项，以及可由 speaker / 区分性上下文唯一支持的重复原文；
5. 超过固定相似度与唯一性门槛的原文小改。

重复原文没有独立证据、多个候选同分或同一目标被竞争时会输出 base 侧
`ambiguous`，不会按原文哈希或文件顺序静默合并。每个未决 target 另有一条
`ambiguous_target` item；base/target item 通过稳定 ambiguity group ID 相连，因此
即使 base item 只保留 8 个候选样本，大歧义组中的每个目标仍可逐项追溯。报告另外
列出 `added`、`deleted`、coverage 分类变化和新增 unresolved 结构。
`reconciliation_report.json` 保存摘要与输入 digest，`reconciliation_items.jsonl`
保存逐项证据、置信度和候选来源。

快照、occurrence、reconciliation item 和报告均有独立 schema/digest 校验；枚举、
布尔值以及 manifest digest 列表与 JSONL 的逐项关系也会严格核对。JSONL 被修改、
路径逃出 artifact 目录或数量/identity 不一致时导入失败。旧报告通过
`validate_reconciliation_freshness()` 对照当前两个 snapshot digest 与 coverage/review
dependency digest；任一依赖改变时状态为 `stale`。

P3 的导出与对账 CLI 不新增写回入口；P6（#424）在「上下文库 → 引擎与快照…」
增加只读 GUI：展示 adapter 能力、`logs/project_snapshots/` 快照列表与两版
snapshot 的 reconciliation 摘要、disposition、匹配依据、置信度和 base/target
locator。创建快照、导出报告与后续 P4 流程仍由 CLI 执行；GUI 不重新实现匹配。
跨版本复用必须经过下面的 P4 流程。

## P4 译文复用候选与人工确认

P4 在 P3 只读 reconciliation 之上增加四个离线命令，形成
「冻结译文 → 生成候选 → 人工决策 → 结果导出」流程：

```powershell
python gemini_translate_batch.py build-translation-records <base-snapshot> <base-manifest> --output-dir <records-dir>
python gemini_translate_batch.py build-reuse-candidates <base-snapshot> <target-snapshot> <reconciliation> <base-records> --output-dir <reuse-dir>
python gemini_translate_batch.py import-reuse-decisions <reuse-report> <decisions-jsonl>
python gemini_translate_batch.py export-reuse-results <decided-reuse-report> <target-manifest>
```

- `build-translation-records` 只接受 translation 模式且已下载完成的 Batch 包；
  每个 unit 的译文经过现有响应合同校验后，连同来源（默认 `model_initial`）、
  provenance 和快照 occurrence 绑定写入 `translation_records.jsonl`。
  记录保留非空译文的原始首尾空白（包括制表符和换行），供审校索引与当前译文
  精确匹配；空串和纯空白译文仍会被拒绝。旧记录中的空白若已在构造时丢失，
  不能从记录推断恢复，需从可信的原始译文输入重新生成记录包及其下游索引。
  可选 `--previous-records <PATH>` 指向同一快照的上一份记录产物：译文发生
  变化的 unit 会确定性追加记录级 revision history（旧译文、旧来源、旧记录
  ID），重新冻结的历史可累积且不引入时间戳等非确定性输入；跨版本或跨快照
  的旧记录会被拒绝，不能用这条路径伪造历史。
- `build-reuse-candidates` 消费保存的 P3 快照、reconciliation 报告和译文记录，
  生成 `reuse_candidates.jsonl`、机器可读 `reuse_report.json`、人工 / Agent
  审核表 `reuse_review.md` 与决策模板 `reuse_decisions_template.jsonl`。
  候选分类固定为 `exact_reuse` / `moved_reuse` / `context_match` /
  `source_modified_reference` / `ambiguous`；locator 或 lineage 匹配但原文
  已变化的项一律降级为 reference-only，不会按位置身份直接复用旧译文。
- `import-reuse-decisions` 导入逐候选决策（accept / reject /
  override_translation / split_lineage / merge_lineage），必须显式填写
  `reviewer.type`（human / agent）与 `reviewer.name`；agent 决策不会伪装成人工。
  歧义候选的 accept 必须由人工（reviewer.type=human）从候选目标中显式选定
  一个，Agent 决策不能确认歧义；同一目标被两个已接受候选竞争时导入失败。
  所有决策追加进候选 audit 记录并生成新 package，override 的审计条目同时
  保留覆盖前后的译文文本。
- `split_lineage` / `merge_lineage` 按设计只写入候选包的 `lineage_decisions`
  审计记录，不会自动改写候选匹配或任何快照：跨版本 lineage 是 P3 快照 +
  reconciliation 的输入属性，人工拆分/合并结论需要导出后更新项目 lineage
  映射并重新导出快照 / reconciliation，再重建候选才会生效。P4 不提供跳过
  这条链路的暗道。
- `export-reuse-results` 是唯一的写回入口，而且只写 Batch 包内的
  `results.reuse_<time>.jsonl` 与 manifest 簿记：只有「已接受 + 输入 digest 全部
  fresh + 非 reference-only + 两版原文仍一致」的候选才会进入结果行，未覆盖的
  unit 会直接报错而不是静默跳过。之后必须照常运行 `check` 再 `apply`；
  复用结果不提供任何绕过安全层的捷径。

译文记录、候选、决策和报告均有独立 schema/digest 校验。任一输入
（reconciliation digest、两版 snapshot digest、译文记录 digest 或候选内记录
digest）变化时，`validate_reuse_freshness()` 会把候选标记为 `stale`，
决策导入与结果导出都会拒绝继续。高置信匹配同样以 pending 候选开始，没有免审
通道；reference-only 候选即使接受也只保留旧译文供参考，不会计入可写回的复用。

P6（#424）GUI「上下文库 → 复用候选…」读取已有 `reuse_report.json`，展示候选
类别、状态、歧义目标、译文来源、证据、完整旧译文与审计记录。#512 增加逐条
`accept` / `reject`：审阅者必须填写真实的人类身份；接受歧义候选前必须显式选择
合法 target occurrence。GUI 调用 `run_reuse_decisions_import()` 生成新的审计候选包，
原包保持不变；表格每页最多显示 500 条且译文摘要最多 160 字符，候选可翻页，编辑详情展示完整文本，
决定仍由共用核心从完整候选包读取并做 freshness 校验。`override_translation`、
`split_lineage` 与 `merge_lineage` 仍使用 CLI。

用户显式选择目标 translation manifest 后，GUI 调用既有
`run_reuse_results_export()` / `export-reuse-results` 合同，将结果与簿记写入 Batch
包并显示输出位置。该操作不直接修改游戏文件；必须继续运行 `check`，且只有当前
manifest/results 对应的最近一次 `writeback_gate.decision=allow` 才能进入 `apply`。
切换候选包或 manifest 会清除未提交编辑，迟到的后台结果会因项目/包/manifest
上下文不匹配而被忽略。普通条目审校（#427）与复用接受/拒绝仍是独立状态。

## 真实项目门禁实测

#265 约定 P5 开工前须在真实 Ren'Py 项目上验证 adapter、coverage review、版本快照
与安全写回。本次只使用项目**副本**，不修改生产 `work/` / `build/`，也不调用翻译
模型。下文不引用游戏原文、角色台词或本机路径。

### 项目 A：已完成初译的中型 TL 树

使用两万行量级初译项目的当前工作树副本。

- 现场 `export-project-snapshot` 得到两万量级 occurrence。
- coverage 自动状态为 `attention`（Ren'Py 仍只能从 TL 推断 catalog provenance，
  与 P1 合同一致）。
- 分类结果以已译为主，另有少量待译与明确排除项；unknown / unsupported /
  parse_error 均为 0，可以区分「已经译完」和「解析器没有识别出条目」。
- 独立 Agent coverage review 可冻结进快照，`review_policy_satisfied=true`。
- 剩余 translatable 主要是专名呼语，以及说话人名字仍为拉丁字母、对白已是目标
  语言的 speaker-label 单元（仍被标成待译，属于分类偏严，不是漏扫）。
- 用初译 Batch 包对**润色后**的副本跑 `check`：`writeback_gate.decision=deny`，
  出现数千条结构阻断（源文本不匹配为主，另有少量重定位失败与格式校验失败）。
- 清单若仍指向生产 TL 路径，公共层按路径逃逸拒绝。
- 副本上 `apply --force` 不能绕过 `deny` / `block`。

同一项目副本上 `check=safe` 后成功 apply，仍作为 P2 成功路径的历史记录。

### 项目 B：已完成汉化、有相邻官方版本归档的大型 TL 树

- 新旧 snapshot 均为十万量级 occurrence。
- `reconcile-project-snapshots`：旧项全部 `locator_exact`，新增项为总量的极小比例，删除 /
  移动 / 原文小改 / 歧义均为 0。重复原文没有被哈希合并。
- 两侧 coverage 均为 `block`。旧版已有数百个 unknown / unsupported 和少量
  parse_error；版本增量里这些未解决结构只增加了个位数。这是提取覆盖问题，
  不是 reconciliation 误报。
- 历史已下载 Batch 包不能直接 `build-translation-records`：部分 unit 身份或原文
  与归档快照不一致，合同正确地拒绝冻结。P4 冻结要求 snapshot 与 Batch 描述同一
  份源。
- 改用与旧版快照同源的现场译文，按单文件冻结数百条记录后：复用候选中
  `exact_reuse` 覆盖全部 locator 匹配项；人工导入少量接受与拒绝决定；
  `export-reuse-results` 只写入目标 Batch 包的结果 JSONL；目标副本
  `writeback_gate.decision=allow` 后 apply 成功完成最小写回。
- 对同一清单改源后再 `apply`，以及 `apply --force`，均被拒绝。

### P5 TyranoScript 当前状态

TyranoScript adapter 使用 `hybrid` 模式：`.ks` 负责完整候选清单，
`data/others/lang/<lang>.json` 是唯一译文写回目标。catalog 自身纳入 source snapshot；
计划生成后只要场景、`Config.tjs` 或 catalog 任一文件变化，旧计划即失效。

当前声明式 `json_catalog_set` 仅更新已存在且当前值匹配的 string row；缺 scenario、
缺 row、非 string row、同一 row 的冲突译文、空译文、控制字符和被修改的 catalog 都会
fail closed。重复对白或角色 occurrence 映射到同一 catalog row 时合并为一个操作。
公共 renderer 只返回内存中的 catalog 文件内容，`.ks` 不会成为渲染目标。

发现阶段会把语言目录内的 JSON catalog 一并纳入 source snapshot。静态 `lang_set`
语言代码非法、与目标 catalog 不一致或引用不存在的 catalog 时 coverage 为 `block`；
动态 `&sf.*` 选择会显式记为 `attention`，并对目录内所有可选 catalog 做运行时结构与
source ↔ catalog 双向检查。多 catalog 的 tag registry 不一致、stale/缺失/空 row、
非法翻译值或非法 catalog 文件名都会阻止写回。计划生成前会在同一不可变快照上重跑
coverage；自动状态为 `block` 或已记录 coverage digest 过期时不生成计划。

coverage review 的候选表同时列出 `.ks` locator、分类理由和原生 catalog JSON path，
可直接回到源 occurrence 与目标 row 核对。Tyrano 的 CLI / GUI / doctor 与 Project Analysis /
Final Review 产品端到端接入未提供；P6 按下文的离线范围收尾。

speaker-label 在对白已是目标语言时仍标 translatable 的问题已由 #416 修复：
同一行后续对白含中文时，字符串 speaker-label 保留在 inventory / occurrence 中，
但分类为 `already_translated`，不再进入 pending。

#426 的合成归因与相关修复见 [coverage block 归因报告](plans/renpy_coverage_block_attribution.md)。
后续 [#470](https://github.com/hu-border-collie/renpy-translation-lab/issues/470) 已完成真实项目
12,686 个候选的只读归因并关闭；4 个结构 / tokenizer 区域的精确引擎语义仍为 unknown，
不能据此放宽 coverage `block` 或宣称运行时修复完成。

完整 schema、P2 安全边界与后续阶段见
[Engine Adapter 合同设计](plans/engine_adapter_contract.md)。

<a id="source-json-writeback-p1"></a>

## 公共源 JSON 字符串节点（P1 核心 API）

现有 Ren'Py / Tyrano 计划继续使用 schema 1：`WRITEBACK_PLAN_SCHEMA_VERSION`、默认
构造、序列化字段与 digest 保持原样，`json_catalog_set` 仍只允许
`localization_catalog` 下的字符串字典键。它没有被放宽为游戏源树写回。

P1 由 [PR #568](https://github.com/hu-border-collie/renpy-translation-lab/pull/568) 合并，新增
显式选择的 `SOURCE_JSON_WRITEBACK_PLAN_SCHEMA_VERSION = 2`。这只是共享核心
合同；RPG Maker Adapter、Sync / CLI / GUI 入口、doctor 和配置属于后续阶段，当前不提供
可对真实游戏运行的新命令。该分阶段边界及后续任务见
[#565 调查与实施范围](plans/issue-565-komorebi-survey-2026-10-23.md#7-可直接立项的后续任务)；
后续产品与游戏交付由 [#567](https://github.com/hu-border-collie/renpy-translation-lab/issues/567)
承接，其中 A1 对应该公共核心，A2 提供 MV Adapter，A3 的[耐久 Sync 产品路线](rpgmaker_mv_sync.md)复用该消费者；真实游戏验收仍单列。

| schema 2 字段 | 含义 |
| --- | --- |
| `kind=json_source_string_set`、`target_root=source_copy` | 只描述受控目标副本中的已有字符串叶子；操作 ID 为 `op2:` 加 payload digest |
| `target_json_path` | 非空字典键和非负整数数组下标的类型化路径；拒绝布尔值、浮点数、负数、空键和把数字字符串当数组下标 |
| `source_snapshot_fingerprint` | 冻结原文文档的快照；与当前已译副本分开，原文不能从副本重新推断 |
| `target_snapshot_fingerprint` | 当前目标副本文档的独立快照；即使只改变未选字段，旧计划也失效 |
| `expected_text_digest` | 同一相对文件 / JSON 路径下，原始源字符串 UTF-8 的 SHA-256 |
| `expected_file_sha256` / `expected_fragment_sha256` | 当前目标文件字节 / 当前目标字符串的 SHA-256，不要求当前目标仍是英文 |

源和目标使用同一相对布局，不支持通过本合同重映射到另一个文件 / 参数。两份快照的
文档内容、长度与摘要会重新核对，重复文件 / 目标被拒绝。schema 2 不能混入 schema 1
操作，也不能降级到单快照写回。源为空白字符串时保持结构；译文必须为非空白 UTF-8
字符串。当前目标可以是空串，但必须由其文件、字符串和目标快照摘要明确绑定。

核心 API 要求调用方同时提供两份现场文档：

```python
rendered = render_writeback_plan(
    plan,
    immutable_source_documents,
    live_targets=current_target_documents,
)
```

返回值仍是相对文件到内存行数组的映射，不打开文件写入。新 renderer 只替换选中
**字符串值 token**：未选字节、数值精度 / 指数拼写、键、空白、BOM、换行和末尾换行均
保留；译文与现值相同时不重新序列化。非法 JSON、重复对象键、非 JSON 数值常量、缺失
路径和 null / 非字符串叶子均拒绝，不创建节点或改变数组结构。

Sync 持久化计划 reader 能读取 schema 2 的整数路径和目标快照，但当前单快照的
Sync apply 路径不能执行它。后续产品 workflow 仍须验证源 / 目标目录隔离、紧邻提交的
现场重读、项目 / 任务身份和最新 `check -> apply` 门禁，再把渲染结果交给既有原子事务。
核心 plan 校验不等于写回授权，也不新增绕过入口或削弱 `force` 的限制。

[原创夹具](../tests/fixtures/source_json_writeback/README.md)手工固定一条对白、两个选项
及两个独立 402 镜像的预期输出；[回归测试](../tests/engine_adapters/test_source_json_writeback.py)
验证字节保护、独立源 / 现译、持久化读取、漂移 / 类型错误拒绝，并组合既有原子 writer
验证副本提交、失败回滚、晚到目标编辑保护和崩溃日志恢复。它不包含商业游戏材料，也
不代表 RPG Maker 引擎、结构保护或原生运行验收完成。

<a id="rpgmaker-mv-a2"></a>

## RPG Maker MV 叙事 Adapter（A2 共享核心）

[#570](https://github.com/hu-border-collie/renpy-translation-lab/issues/570) 在上述 schema 2
上增加 [RpgMakerMvAdapter](../engine_adapters/rpgmaker_mv.py) 和显式的
`MvSupportWindow`。它提供共享库 API 和原创离线验收；[#572 的 A3](https://github.com/hu-border-collie/renpy-translation-lab/issues/572) 先接通耐久 Sync，目前 CLI 与 GUI 均已接通[耐久 Sync 和 Gemini 直连 Batch](rpgmaker_mv_sync.md)，配置与 doctor 沿用同一支持范围。冻结窗口内的三场景试点原生验收见 [A4 原生验收报告](plans/issue-567-a4-native-acceptance-2026-12-20.md)（附两项原版限制，回顾界面与独立人工审校未验收）；完整章节、全游戏汉化和通用 MV 版本兼容性仍未验收，不能据工程接线或小样本试点外推。

### 材料窗口与源 / 目标

- 输入根分别包含 `data/` 和 `js/`；游戏包有 `www/` 时显式传该内容根。冻结源和目标根
  必须独立、互不嵌套；不接受部分文件过滤来隐藏 coverage 分母。
- `MvSupportWindow.material_sha256` 必须来自已核对的材料清单，包含六个
  `js/rpg_*.js` core、`js/plugins.js` 及每个注册插件的 `js/plugins/<name>.js`，
  包括未启用插件。没有“从当前游戏自动采信摘要”的默认窗口；摘要匹配也不是原生验收。
- core 必须静态声明 MV；MZ 被拒绝。头部和运行常量的版本冲突继续保留为 unknown，
  不能只按一个声明版本泛化支持。core、注册表、启用状态或插件文件变化后须重新调查窗口。
- `MvProjectDiscovery.source_documents` 和 `target_documents` 分别冻结原文与当前目标。
  目标已有中文也不改变原文身份。缺失 `CommonEvents.json` 不按零条公共事件处理。
  目标可以更改获准的非空叙事字符串和显式启用的显示字段；其他 JSON 结构、空字符串、资源名和事件参数须与源一致。
- `read_live_documents(project, target=...)` 重新读取完整材料集，包括新出现的数据 JSON；
  任何源材料变化都会使旧位置失效。重定位只验证同一快照，不按重复原文自动追踪移动。

### 叙事与结构范围

| 材料 | A2 行为 |
| --- | --- |
| 地图多事件页、公共事件 | 按文件、事件 / 页、指令和参数的类型化路径定位；重复原文分别产生 occurrence。公共事件记录静态调用位置，物理文本只记一次，不声称运行调用覆盖率。 |
| 101 / 401 | 保存消息设置、完整消息块和物理续行位置；每条非空 401 独立处理，空消息保留；不允许把换行或 popup 移入另一条物理消息。 |
| 102 / 402 | 102 选项是翻译 occurrence；402 是独立记账的关联目标。翻译一个选项必定生成对应两处操作；嵌套关联按 indent 区分。缺失、重复、越界或标签不一致会阻断。 |
| 取消行为 | 保留禁用取消、映射到已有选项、独立 403 取消分支及默认 / 位置 / 背景参数。与 MV `setupChoices` 一致，非负且超出选项数的整数取消索引按 -2 理解，可没有独立 403；原始参数字节不改写。非法类型、低于 -2 或不一致分支仍拒绝。 |
| MV 控制码 | 保留 `\V[n]` / `\N[n]` / `\P[n]` / `\I[n]` / `\C[n]` 的大小写变体、货币、等待 / 暂停 / 快显 / 字号、字面反斜杠及反斜杠后一个 ASCII 空格；参数拼写、数量和顺序必须一致，ASCII 空格转义不得被清洗或换成其他空白。其余未知、嵌套参数或畸形转义阻断，不猜测修复。 |
| GALV_MessageStyles | 仅在窗口显式设置 `message_styles=True` 且注册表启用该插件时支持 `\pop[整数]`，只允许一处且在消息块第一条 401 的开头。actor / 坐标等其他 popup 形式尚不支持。 |
| 系统术语／地图显示名（0.3） | 默认关闭；显式 `display_fields` 启用固定 System terms 白名单与地图顶层 displayName，复用原 occurrence 范围、schema 2 和耐久 Sync。编号格式参数允许调序但保持原拼写和次数；core 转义保持相对顺序，显示字段禁止 popup。完整字段与升级规则见[MV 配置](rpgmaker_mv_sync.md#系统术语与地图显示名显式启用)。 |
| 其他文本 | 角色名修改、滚动文本、脚本和插件命令显式记录为 unsupported；数据库等 JSON 标记在叙事范围之外。它们及插件 UI、图片、动态文本仍归 B0 核查，不计为全游戏已覆盖。 |

[控制规则](../engine_adapters/rpgmaker_mv_controls.py)供 Adapter 和共享
[结构保护](../quality_review/structure_protection.py)复用。popup profile 参与占位符映射的身份
绑定；Ren'Py / Tyrano 的既有映射格式保持不变。共享 TranslationPlan 接受 MV Sync 与 Gemini Batch；
Batch 复用双快照 JSON 检查和原子写回，支持补译、按序拆包及写后簿记恢复。外部 Agent 工作包继续拒绝 MV。

### Coverage、计划与验证

inventory 与 audit 分别遍历语义事件和原始 JSON 的 401 / 102 / 402 位置；原始位置分母包含
空消息与 402 镜像。启用的显示字段另按类型化字段提取与 raw string-leaf 遍历对账，
`display_physical_positions` 单列含空字符串的位置。公共 coverage 层继续验证分类、文件和摘要；删掉候选、错分类、重复
位置或材料漂移会阻断。审阅记录仍由上层按现行 policy 独立核验，不能由 Adapter 自报通过。

`build_writeback_plan(project, validated, live_sources, live_targets=...)` 必须同时收到完整
的现场源 / 目标、当前 coverage digest 和独立 review binding。它重建 canonical occurrence、
复核译文验证，拒绝重复提交和伪造的镜像路径，再返回 schema 2 计划。计划及公共 renderer
只有内存输出；A3 产品路线提供最新 `check -> apply` 授权、目录 / 项目身份、紧邻提交的现场
读取、双快照预览和原子事务。调用这个核心 API 不能替代写回授权。

不可编码为 UTF-8 的译文返回 `rpgmaker_mv.translation.encoding` 阻断结果。
诊断摘要保留其原始非法码点身份，不以替换或丢弃字符修复译文；有效译文的摘要合同保持不变。

[原创材料](../tests/fixtures/rpgmaker_mv_narrative/README.md)手选 **14 个非空 occurrence、
6 个独立 402 目标**，加一条保留空消息；固定输出独立于 Adapter / renderer 编写。
[回归测试](../tests/engine_adapters/test_rpgmaker_mv.py)组合公共 reader、renderer 与既有
原子事务，验证精确目标、非目标字节、现译 / 原文分离、漂移拒绝、晚到编辑、失败回滚
和崩溃恢复。材料不含引擎或插件实现，不是可运行的 MV 工程；真实 101 + 7 试点、中文
显示、原生存读档和语义质量按 A0 / A4 分别验收（三场景实测见 [A4 原生验收报告](plans/issue-567-a4-native-acceptance-2026-12-20.md)）。

语义核对参考 [MV 官方事件解释器](https://github.com/rpgtkoolmv/corescript/blob/master/js/rpg_objects/Game_Interpreter.js)、
[MV 官方文字转义实现](https://github.com/rpgtkoolmv/corescript/blob/master/js/rpg_windows/Window_Base.js)及
[GALV Message Styles 作者说明](https://galvs-scripts.com/2016/03/31/mv-message-styles/)；
这些资料不是 Komorebi 实际 core 的版本等价证明。

[显示字段原创材料](../tests/fixtures/rpgmaker_mv_display/README.md)与
[Adapter 回归](../tests/engine_adapters/test_mv_display_fields.py)、
[耐久 Sync 回归](../tests/execution/test_mv_display_sync.py)覆盖默认关闭、独立启用、固定位置、
参数保护、范围外字段保留、旧版本拒绝、恢复和重复 apply。Adapter 0.3.0 / locator 2 的
行为摘要绑定字段策略与选择；旧批准须重审和新建计划，不自动扩展至新字段。

## P6 离线端到端回归与边界

P6 收口不依赖真实游戏运行时，回归分为三层，全部在 CI 的 CLI / GUI 套件中执行：

- **Ren'Py 产品路径**：`tests/cli/test_batch_golden_corpus.py` 用最小 fixture 走
  `build -> check -> apply`、`apply --export-only/--export-dir` 与幂等重放；
  `tests/engine_adapters/test_engine_adapter_p1.py` / `p3` / `p4` 覆盖 adapter、coverage、
  snapshot、reconciliation 与 reuse 合同；`tests/engine_adapters/test_engine_offline_corpus.py`
  冻结 Ren'Py fixture 的 candidate / occurrence / 分类计数，并断言同一 checkout
  内 `inventory_digest` / `coverage_digest` 稳定（不跨 OS 固定 digest：Git 可能
  在 Windows 以 CRLF 检出文本 fixture，合法地改变源字节哈希），同时验证
  coverage package 与 review template。
- **TyranoScript 离线 corpus**：`tests/engine_adapters/test_engine_adapter_p5_tyrano.py` +
  `tests/fixtures/tyranoscript_v600`（含 `expected/inventory.json`）覆盖
  hybrid inventory、原生 catalog 双向对账、`lang_set` 完整性、语义重定位和
  声明式 `json_catalog_set` 渲染；`tests/engine_adapters/test_engine_offline_corpus.py` 同时
  冻结 Tyrano fixture 的 candidate / occurrence / 分类计数与同一 checkout 内的
  snapshot / coverage digest 稳定性。Tyrano 的 CLI/GUI 入口与
  端到端写回按 2026-09-12 决策不在本单范围。
- **gates**：CLI 全量 `python3 -B tests/run_cli_tests.py -q` 与 GUI 全量
  `python3 -B tests/run_gui_tests.py -q`（PySide6）都必须通过；结构阻断、stale
  source、stale check、coverage / review 门禁与 `--force` 语义由上述用例共同覆盖。

已知边界：仓库提供的 `scripts/run_renpy_integration.py` 需要外部 Ren'Py SDK，
CI 不下载 SDK，因此 **真实引擎运行时的语言切换、locale fallback 与最终显示**
未在本单验证；真实项目上的 coverage `block` 频率与运行时修复见
[coverage block 归因报告](plans/renpy_coverage_block_attribution.md)。这些边界
不阻止 Ren'Py 离线产品路径，但不能表述为“真实 Ren'Py 运行时已全部验证”。

## 结构保护

新建翻译请求默认保护引擎结构 token，恢复后再校验；CLI 与 GUI 使用相同实现和诊断。旧请求不补造映射，结构失败不能绕过写回门禁。规则、制品追溯与兼容边界见[结构 token 保护说明](structure_protection.md)。
