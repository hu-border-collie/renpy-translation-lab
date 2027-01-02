# Agent / CLI 快速开始

文档地图：[docs/README.md](README.md)

本文面向**使用本工具完成翻译任务**的自动化 Agent。若任务是修改 Ren'Py Translation Lab 本身，请改读根目录 [AGENTS.md](../AGENTS.md) 和 [CONTRIBUTING.md](../CONTRIBUTING.md)。

CLI 是自动化操作的事实来源。必要时可以使用 GUI 做可视验证，但不要依赖点击界面完成可重复的无人值守流程。

宿主 Agent 自己生成初译时，可使用 [外部初译工作包（实验 CLI）](external_translation_work.md)：
`work-export → work-read → work-submit → check → work-preview → work-apply`。
该路径不调用项目翻译、Embedding 或项目分析模型，支持部分成果、订正、冲突与恢复；
限已准备好的 Ren'Py 原生 TL 目录。它是高级脚本入口；已有 B1/B2 真实章节实验及 C 混合
恢复的完整交付和原生运行证据，质量与效率结论的范围见[当前续验记录](archive/experiments/issue-508-parallel-acceptance-2026-10-17.md)。
导出与状态中的 `native_scope` 另行报告原生范围空槽；包内 `complete` 不能代替章节完成。
有源配对的音效/符号空槽可用 `work-export --include-preserved` 导出，再显式提交译文或原文，
经同一门禁写回。资产、标识符及仅标签/字段不会因此进入包。

## 目录

- [操作原则](#操作原则)
- [机器可读输出](#机器可读输出)
- [SugarCube 单文件 HTML](#sugarcube-单文件-html)
- [1. 安装核心依赖](#1-安装核心依赖)
- [RPG Maker MV](#rpg-maker-mv)
- [2. 准备配置与项目（Ren'Py）](#2-准备配置与项目renpy)
- [Ren'Py 单次隔离运行与显式目标（#717）](#renpy-单次隔离运行与显式目标717)
- [Ren'Py 持久化后台队列（#718）](#renpy-持久化后台队列718)

## 操作原则

Ren’Py 的 `bootstrap-rag --skip-prepare --output json --strict-exit-codes` 可离线重放匹配的已保存响应。若 `status=outcome_unknown`，确认可能重复计费后，把 `result.confirmation_token` 传给同一预建命令的 `--retry-unknown-rag`。若 `status=resume_required`，再执行普通预建命令继续剩余批次。详见[历史库预建](context_systems.md)。

Ren’Py 的 `bootstrap-source-index` 使用同样的恢复流程，确认参数为 `--retry-unknown-source-index`。
全部向量通过校验并保存后，才会发布新的原文索引。详见[原文索引预建](context_systems.md#batch-原文索引)。

MV 使用[独立源／目标与支持窗口](rpgmaker_mv_sync.md)，先做覆盖审阅，按需运行
`sync-keywords --output json`、`bootstrap-source-index --skip-prepare --output json`、
`bootstrap-rag --skip-prepare --output json`。两种 bootstrap 跟随保存的执行策略，也可用
`--strategy sync` 或 `--strategy gemini_batch` 显式指定。两个入口都按上面的
`outcome_unknown` 和 `resume_required` 流程恢复。确认重试原文索引时用
`--retry-unknown-source-index`，历史库用 `--retry-unknown-rag`，并保留原策略和输入。
返回的 `result.prepared` 与 `status` 才表示实际准备结果；关闭、缺失或失败不等于 ready。
历史必须是显式独立审阅的双语输入；目标现译不会自动采用。关键词报告含 JSON 路径，不能
`check/apply`。翻译任务可选[耐久 Sync 或 Gemini 直连 Batch](#rpg-maker-mv)。

- 使用 Python 3.11 或更高版本，在仓库根目录运行命令。
- 先检查当前项目、配置和 Git 状态；只在游戏副本或已有备份的目录中工作。
- 先运行只读的 `doctor`，不要直接提交任务。
- 用 `python gemini_translate_batch.py --help` 和子命令 `--help` 读取当前参数，不要根据其他项目猜命令。
- 记录 `build` 输出的确切 manifest 路径，并在后续命令中显式传入；不要依赖“最新任务”推断。
- 只有 `check` 对当前 manifest/results 返回 `writeback_gate.decision=allow` 时才执行 `apply`。
- 不要用 `--force` 规避安全判断；它只处理有限的重复/恢复场景，不能绕过 stale check、源快照校验或 `block`。

## 机器可读输出

新项目的经济初译默认值见 [Batch 默认配置](batch_workflows.md#新项目的初译默认值)：
Gemini 3.1 Flash-Lite Batch、60 条 / 18,000 原文字符、前 30 / 后 10、输出上限
12,288、temperature 0.2，思考档留空沿用模型默认。Macro/词法词表保留，历史
译文 RAG 默认关闭，原文检索独立按需开启；已有明确配置和项目级选择继续优先。

普通用户推荐使用 GUI；Agent、脚本和 CI 调用 Batch CLI 时，核心流程命令支持 `--output json`：

```powershell
python gemini_translate_batch.py doctor --output json
python gemini_translate_batch.py build --output json
python gemini_translate_batch.py submit <manifest> --output json
python gemini_translate_batch.py status <manifest> --output json
python gemini_translate_batch.py download <manifest> --output json
python gemini_translate_batch.py check <manifest> --output json
python gemini_translate_batch.py apply <manifest> --output json
```

P1/P2 还支持把本次实际发生字节变化的完整文件导出为文件树。`--export-only` 只导出，不修改游戏树或翻译进度；`--export-dir` 把同一份渲染结果同时写回工作区并导出，使用一个可恢复 journal：

```powershell
python gemini_translate_batch.py apply <manifest> --export-only <EXPORT_ROOT> --output json --non-interactive --strict-exit-codes
python gemini_translate_batch.py apply <manifest> --export-dir <EXPORT_ROOT> --output json --non-interactive --strict-exit-codes
```

`result.apply.mode=export-only` 时读取 `status=exported` 或 `no-op`、`export_root`、`record_path`、`exported_files`、`applied_files=0` 和 `recovery_state`。`result.apply.mode=apply-export` 时读取 `status=applied_and_exported` 或 `no-op`、`exported_files`、`applied_files`、`actual_applied_files`、`applied_lines`、`recovery_state`、`pending_steps`、`latest_cursor` 与 `state_advancement_status`。目标目录首次必须不存在或为空；重复调用只接受匹配回执与完整受管树，且任何幂等成功出口都会重新复核输出，删/改/增输出返回 `APPLY_EXPORT_OUTPUT_CHANGED`。RAG 返回 error、store 不可用或配置关闭时，文件已提交但收到 `APPLY_EXPORT_STATE_PENDING`；`pending_steps=["rag"]` 是权威待办，配置关闭不会抹除，下一次可执行时才会重跑并 complete（没有静默 waive）。latest 游标在共享锁内读-比较-写：只在前值仍匹配时条件推进，其它操作已推进时保留新值并报告 `retained_newer`；latest 锁不做自动 stale 抢占，即使 owner 已死或记录损坏也会超时并返回 `APPLY_EXPORT_STATE_PENDING`，遗弃锁只能人工确认无 writer 后删除，避免两个恢复者互相删除锁。workspace target 父路径被换成 symlink/junction/reparse 时，即使字节未变也会返回 `APPLY_EXPORT_OUTPUT_CHANGED`。`--export-only` 遇到未决 P2 journal/pending receipt 时结构化拒绝，不执行 P2 恢复或状态补记。两个选项互斥，都不接受 Durable Sync、revision 或其它非 translation manifest；`--force` 不绕过 stale check、源快照、结构阻断、plan 绑定、输出复核或导出目录冲突。

P3/P4 的版本资产与译文复用命令也使用同一 envelope：

```powershell
python gemini_translate_batch.py export-project-snapshot --version-id <GAME_VERSION> --output json
python gemini_translate_batch.py reconcile-project-snapshots <base-snapshot> <target-snapshot> --output json
python gemini_translate_batch.py build-translation-records <snapshot> <manifest> --output json
python gemini_translate_batch.py build-reuse-candidates <base-snapshot> <target-snapshot> <reconciliation> <records> --output json
python gemini_translate_batch.py import-reuse-decisions <reuse-report> <decisions> --output json
python gemini_translate_batch.py export-reuse-results <reuse-report> <manifest> --output json
```

Revision、keyword 与 final-review 工作流命令同样使用该 envelope：

```powershell
python gemini_translate_batch.py build-revisions --output json
python gemini_translate_batch.py preview-revisions <manifest> --output json
python gemini_translate_batch.py sync-revisions --output json
python gemini_translate_batch.py build-keywords --output json
python gemini_translate_batch.py export-keywords <manifest> --output json
python gemini_translate_batch.py review-keywords <manifest> --output json
python gemini_translate_batch.py sync-keywords --output json
python gemini_translate_batch.py merge-keywords-to-glossary <candidates> --yes --output json
python gemini_translate_batch.py final-review-build --output json
python gemini_translate_batch.py final-review-status <manifest> --output json
python gemini_translate_batch.py final-review-export <manifest> --output json
python gemini_translate_batch.py final-review-resume <manifest> --output json
python gemini_translate_batch.py final-review-run-sync <manifest> --output json
python gemini_translate_batch.py final-review-ingest-results <manifest> --output json
python gemini_translate_batch.py final-review-create-revisions <manifest> --output json
```

`final-review-build` 按 `routes.final_review.strategy` 选择执行方式：`gemini_batch` 继续
`final-review-resume → submit → status → download → final-review-ingest-results`；
`sync` 使用 `final-review-run-sync` 直接逐 unit 执行并写入 findings，重复运行即按
input/context digest 续跑（`--force` 重跑全部）。`final-review-resume` /
`final-review-ingest-results` 只服务 Batch campaign，遇到 sync package 返回稳定机器码，
不会静默切换执行方式。

`final-review-run-sync` 和 `project-analysis-generate` 遇到 `REVIEW_OUTCOME_UNKNOWN` 时应停止。
仅在确认重复计费风险后，用原输入追加 `--retry-unknown <CONFIRMATION_TOKEN>` 重试一次。
令牌取自 `error.details.confirmation_token`。若终审有剩余单元或分析返回 `retry_saved`，去掉确认参数再续跑。

需要即时调用但又必须可恢复时，使用耐久 Sync 生命周期；`RUN` 必须来自 start 的
`result.run_id`，不要从 cwd 推断：

```powershell
python gemini_translate_batch.py sync-start --json --strict-exit-codes
python gemini_translate_batch.py sync-start --profile <PROFILE_ID> --json  # 本项目已有 model_routing 时可选
python gemini_translate_batch.py sync-status --run-id <RUN> --json --strict-exit-codes
python gemini_translate_batch.py sync-resume <RUN> --json --strict-exit-codes
python gemini_translate_batch.py sync-cancel <RUN> --json --strict-exit-codes
python gemini_translate_batch.py sync-derive <RUN> --json --strict-exit-codes
python gemini_translate_batch.py check <RUN> --output json --strict-exit-codes
python gemini_translate_batch.py apply <RUN> --output json --strict-exit-codes
```

直启 MV 可在另一终端执行 `sync-pause <RUN>`，轮询 `sync-status <RUN>` 直到 `paused` 后再继续。暂停期间仍计时，见[调整总预算和并发](sync_workflow.md#直启-mv-的安全暂停与继续)。

Ren’Py 的 `sync-resume` 使用已保存的请求和参考内容，仅在本地检查材料和配置。
启用 RAG 或原文索引时，续跑也不会再次调用检索 embedding。

如果 Ren’Py 的首次建计划在创建运行 ID 前中断，用相同参数重新执行 `sync-start` 即可复用已保存的检索查询。出现 `SYNC_PLAN_QUERY_OUTCOME_UNKNOWN` 时，需确认可能重复计费，再从 `error.details.confirmation_token` 取令牌并追加 `--retry-unknown-embedding <CONFIRMATION_TOKEN>`。
若返回 `SYNC_PLAN_QUERY_INVALID_RESPONSE`，已保存的响应校验失败。同一启动参数会继续使用该响应。若要明确发起新查询，可用新的 `--client-token` 重新建计划。

`--json` 只在这五个新 `sync-*` 命令上是 `--output json` 的别名。终态
`completed` 仍须经过 `check -> bound preview -> apply`；`completed_with_errors`、
`cancelled`、outcome-unknown 或 stale artifacts 不能直接写回，`--force` 也不能绕过。
派生含 outcome-unknown 的运行时，只有显式
`--retry-unknown --ack-duplicate-billing-risk`，或当前 scope 已排除 unknown ID 后使用
`--exclude-unknown` 才会继续。

如果 Ren’Py 已写回但 `result.apply.rag_recovery.pending_files` 大于 0，重复 `apply <RUN>` 可继续更新历史库。已保存的向量和批次响应会在本地复用。`unknown_batches` 大于 0 时，确认可能重复计费后取同一对象中的 `confirmation_token`，用 `apply <RUN> --retry-unknown-rag <CONFIRMATION_TOKEN>` 重试对应批次。若日志提示已保存的响应校验失败，见[同步 RAG 恢复说明](sync_workflow.md#耐久-sync可恢复-cli)。

模型配置（`model_routing`）也提供离线机器接口（目录拉取除外），不需要 API Key 或项目文件；查询与校验只读，
`set-*` 命令经共享 config store 原子写回并保留未知字段：

```powershell
python gemini_translate_batch.py profiles-show --output json
python gemini_translate_batch.py profiles-validate --output json
python gemini_translate_batch.py profiles-set-default --profile <PROFILE_ID> --strategy sync --output json
python gemini_translate_batch.py profiles-set-route --stage final_review --profile <PROFILE_ID> --strategy gemini_batch --output json
python gemini_translate_batch.py profiles-set-route --stage final_review --clear --output json
python gemini_translate_batch.py profiles-list-models --profile <PROFILE_ID> --output json
```

`profiles-show` 只输出 provider/profile 元数据与**凭据引用**，不会解析或回显密钥值；
`profiles-validate` 校验失败返回 `error.code=MODEL_ROUTING_INVALID` 与 `details.issues`；
配置不存在时返回 `MODEL_ROUTING_NOT_CONFIGURED`。`profiles-list-models` 服务
`adapter=gemini` 或 `adapter=openai_compatible` 的 profile：它需要该连接的凭据并联网读取目录，不属于离线配置命令。Gemini 请求官方 `models.list`，按生成 / 向量用途筛选，分页共用默认 15 秒超时、最多 10 页；OpenAI-compatible 请求 Provider models 端点。两者都不生成内容、不修改配置，目录失败或未收录
不影响手动模型 ID；错误使用 `MODEL_CATALOG_*` / `CREDENTIAL_UNAVAILABLE` 稳定机器码。
这些命令与 GUI「设置 → 模型与供应商」共用 `model_profiles_editor` 核心语义。

注意：

- `preview-revisions` 与 `final-review-create-revisions` 的 `status` 使用与 `check` 相同的
  `ready / ready_with_warnings / blocked` 门禁结论；严格模式下同样映射为 `0 / 3 / 4`。
- `sync-revisions` 默认（只预览）复用 `preview-revisions` 的 envelope 与严格退出码；
  `--apply` 时复用 `apply-revisions` 的 `revision_apply_state` 形状，严格模式成功仍退出 `0`。
  续跑使用 `sync-revisions --resume <MANIFEST> --output json`，返回 `result.sync_summary` 中的
  检查点与响应复用计数。没有已保存响应的已派发请求需显式追加 `--retry-unknown` 确认可能重复计费。
  `result.manifest_path` 指向本次新建或续跑的同步包。无源条目时 `status=no_work`、
  `result.reason=no_source_items`。
- `sync-keywords` 的 envelope 与 `export-keywords` 相同（四份候选/概要报告），但
  `manifest_path` 来自本次返回值，不会读取 latest manifest。
- `review-keywords` 支持 Ren'Py 与 RPG Maker MV 的已保存关键词包（`results.jsonl` 或
  `keyword_checkpoint/completed/`），零模型调用且严格只读。`result` 暴露去重前后的
  `valid_candidates_raw / valid_candidates_deduped`、`quarantined_candidates_raw / quarantined_candidates_deduped`、
  `chunk_summaries`、`retry_needed_chunks`、`retry_needed_reason_counts`、`whole_chunk_retry_requests`
  与 `location_evidence`（区分显式引用定位与旧式无 ID 候选的文本推断定位）；传 `--output-dir` 时
  写入独立目录且拒绝覆盖既有同名报告或写入原任务包 / MV `source_root`。
- `final-review-status` 的 `status` 是 campaign 聚合状态（`pending / running / done / failed / stale`）；
  严格模式下 `failed` 退出 `4`、`stale` 退出 `3`。`result.failure_reason_counts` 按稳定分类
  （`failed_to_parse_model_json` / `missing_findings` / `schema` / `duplicate_item` 等）汇总失败 unit，
  与 GUI 状态行同源；`final-review-status --json` 仍输出未版本化的
  裸 JSON，仅为兼容保留，新代码请使用 `--output json`。
- `final-review-run-sync` 的 `status` 为 `completed / failed / no_work / dry_run`；
  `result` 暴露 `run_count / skip_count / deferred_count / done_delta / failed_delta / finding_count`、
  `planned_unit_ids / attempted_unit_ids` 与 `campaign_status`（`planned_unit_ids` 为全量待跑，
  `to_run_unit_ids` 为 limit 后计划执行，`attempted_unit_ids` 为实际发起；`run_count` 是真正发起过的
  unit 数）。存在失败 unit 时 `status=failed`（严格模式退出 `4`）；unit 级失败按稳定
  `sync_<category>` 前缀记录后继续，系统性失败（鉴权 / 缺少依赖 / 不支持能力）返回
  `FINAL_REVIEW_SYNC_ABORTED` 与已落盘的部分结果。
- `merge-keywords-to-glossary` 在 `--output json` 模式下必须搭配 `--yes` 或 `--dry-run`，
  否则返回 `error.code=INTERACTIVE_REVIEW_UNSUPPORTED`（严格模式退出 `5`）。

JSON 模式的 stdout 只包含一个 JSON 文档；banner、进度、warning、prepare 子进程输出和原有文本摘要会实时写入 stderr，完整 Batch 控制台日志仍会落盘。成功结果使用版本化 envelope：

```json
{
  "schema_version": 1,
  "command": "check",
  "ok": true,
  "status": "ready",
  "result": {},
  "artifacts": {},
  "warnings": [],
  "error": null
}
```

其中：

- `status` 表示业务状态，例如 Batch job state、检查结论 `ready / ready_with_warnings / blocked`
  （兼容旧字段 `safety_level` 的 `safe / warn / block`）、reconciliation
  的 `ready / attention` 或 `applied`；
- `result` 是命令摘要，`artifacts` 给出 manifest、results、检查报告等产物路径；
- 命令拒绝执行时 `ok=false`，`error.code` 与 `error.message` 用于程序判断和诊断；
- 默认退出码仍保持兼容。Agent 可同时传入 `--output json --strict-exit-codes`，让业务状态映射为稳定退出码；严格模式只与 JSON 输出组合使用。
- 无论是否启用严格退出码，都必须读取 `result.check.writeback_gate.decision`；只有它为
  `allow` 才能继续 `apply`。`quality_gate.decision=needs_review` 表示存在质量报警，默认不阻止
  `apply`，但需要在写回后继续人工处理。

当 argparse 在生成参数对象前就失败时，只要原始参数包含精确的 `--output json` 或 `--output=json`，stdout 仍会返回一个 schema v1 错误 envelope（`error.code=ARGUMENT_PARSE_ERROR`，退出码 `2`），原生 usage 和诊断保留在 stderr。此阶段尚未解析出完整参数，因此不会使用 `--output-file` 或 `--fields`；未能可靠识别 JSON 意图的最早期语法错误继续使用普通 argparse 文本。原始参数扫描遇到 `--` 后停止，其后的内容只作为 positional 数据处理。

严格退出码约定：

| 退出码 | 含义 | 常见场景 |
|---:|---|---|
| `0` | 命令成功，可继续或继续轮询 | `check` 返回 `ready`、job pending/running、无待处理工作 |
| `1` | 未分类的内部错误，默认不可重试 | 意外异常或未知 SDK 错误 |
| `2` | 命令行用法错误 | 参数缺失、严格模式未配合 JSON 输出 |
| `3` | 命令完成，但需要 Agent 处理 | `check` 返回 `ready_with_warnings` 或旧 `warn`，reconciliation 返回 `attention` |
| `4` | 被门禁阻止或进入终止失败状态 | `block`、doctor blocked、job failed/cancelled |
| `5` | 输入、配置或状态已失效 | stale check、manifest/results 漂移、前置产物缺失 |
| `6` | 远端临时错误，可稍后重试 | rate limit、quota、timeout、service unavailable |

严格模式的兜底错误 envelope 可能使用 `STALE_STATE`、`PRECONDITION_FAILED`、`COMMAND_BLOCKED`、`REMOTE_RETRYABLE`、`COMMAND_REFUSED` 或 `INTERNAL_ERROR`。核心前置条件优先返回稳定错误码：manifest 读取与身份问题使用 `MANIFEST_NOT_FOUND`、`INVALID_MANIFEST_JSON`、`INVALID_MANIFEST_ENCODING`、`INVALID_MANIFEST_SHAPE`、`MANIFEST_UNREADABLE`、`INVALID_MANIFEST_PATH`、`MANIFEST_PROJECT_IDENTITY_MISSING`、`MANIFEST_PROJECT_MISMATCH`、`MANIFEST_MODE_MISMATCH` 或 `MANIFEST_PACKAGE_DIR_MISSING`；Batch 输入问题使用 `BATCH_INPUT_NOT_FOUND` 或 `INVALID_BATCH_INPUT_JSON`；apply 门禁使用 `APPLY_CHECK_REQUIRED`、`STALE_CHECK_CONTRACT`、`STALE_CHECK_FINGERPRINT` 或 `UNSAFE_CHECK_STATUS`；未知 `fail_apply_preflight` reason 回落到 `APPLY_PREFLIGHT_FAILED`。

除 `UNSAFE_CHECK_STATUS` 按安全门禁退出 `4` 外，上述前置条件错误在严格模式下退出 `5`。同时读取 `retryable`、`suggested_action` 和权威的 `details.semantic_exit_code`，不要解析 `message` 文本。未启用严格模式时保持 schema v1 的兼容退出行为。

模型任务还会在 prepare、创建 package 或发送请求前校验本次阶段实际使用的
ModelProfile 与 ExecutionStrategy。拒绝时使用以下稳定合同：

| `error.code` | 含义 | `suggested_action` |
|---|---|---|
| `MODEL_PROFILE_INVALID` | adapter、模型格式、阶段路由或能力覆盖无效 | `fix_translator_config` |
| `MODEL_ROUTE_CAPABILITY_MISSING` | profile 不支持所选执行方式 | `choose_supported_strategy_or_profile` |
| `MODEL_PROFILE_CREDENTIAL_REF_MISSING` | env/keyring 凭据引用无法解析 | `inspect_configuration_and_artifacts` |

三者均为不可自动重试的配置错误，严格模式退出 `5`。`details.issues` 包含本次活动阶段的完整问题列表；不要因失败而切换到另一个 Provider 或模型。
如果配置在 plan 构建前就无效（例如 `sync.backend` 拼写错误），任务入口同样归一为
`MODEL_PROFILE_INVALID`，不会向 Agent 暴露裸 `ValueError`。

`doctor --output json` 的 `result.model_routing.status` 只有 `ok` 或 `attention`，表示只读诊断，**不会**把 doctor 退出码改成 blocked。Agent 不要看到 `"status": "attention"` 就拒绝启动同步翻译；真正阻断启动的是活动阶段的上述错误码。未使用的终审 / Batch 配置无效只会进入 `attention` 与 warnings。


## 严格非交互与显式 manifest

核心命令、版本资产命令以及 revision / keyword / final-review 工作流命令都支持 `--non-interactive`。当前核心流程本身不会读取 stdin；该选项进一步禁止 manifest 消费命令使用隐藏 target：

```powershell
python gemini_translate_batch.py status <manifest> --output json --non-interactive --strict-exit-codes
```

在 `submit / status / download / check / apply / quality-ack / quality-unack` 以及
`preview-revisions / export-keywords / review-keywords / final-review-status / final-review-export / final-review-resume / final-review-run-sync / final-review-ingest-results / final-review-create-revisions`
中，`--non-interactive` 要求显式传入 manifest 路径或 package 目录：

- 不再读取 `latest_manifest.txt` 或扫描最新 package；
- `submit` 不再因 target 为空而隐式执行 build；
- 缺少 target 时返回 `error.code=EXPLICIT_TARGET_REQUIRED`、`suggested_action=pass_manifest_path`；
- 同时启用 `--strict-exit-codes` 时退出码为 `5`。

如果只想禁止 target 回退、但不需要声明完整非交互契约，可使用 `--require-explicit-target`。`doctor` 与 `build` 本来不消费 manifest，因此这两个命令在非交互模式下不要求 target。

默认模式保持兼容：未传这两个新选项时，现有 latest-manifest 与 submit-build 回退仍然可用。Agent 应优先使用 `--output json --non-interactive --strict-exit-codes`，并始终显式传递同一 manifest。

## 输出裁剪与文件输出

所有支持 `--output json` 的命令还支持三个可组合选项：

```powershell
python gemini_translate_batch.py status <manifest> --output json --compact
python gemini_translate_batch.py check <manifest> --output json --fields command status result.check.writeback_gate result.check.quality_gate artifacts.manifest
python gemini_translate_batch.py status <manifest> --output json --output-file .\status.json
```

- `--compact` 移除缩进和多余空格，但仍输出一个以换行结尾的合法 JSON 文档；
- `--fields` 使用点路径投影结果，保留嵌套结构；可一次传入多个路径、用逗号分隔，或重复传入该选项；
- 请求的可选路径不存在时会被省略，命令不会因此失败；列表不支持按下标继续投影，应选择整个列表字段；
- 空路径、连续点等非法字段路径会在 workflow 执行前返回 `error.code=INVALID_FIELD_PATH` 和退出码 `2`；
- `--output-file` 将最终 JSON 原子写入指定路径，并保持 stdout 为空；父目录会按需创建；
- 文件中的 `artifacts.output_file` 记录绝对输出路径，除非 `--fields` 主动将它裁掉；
- 三个选项都必须显式配合 `--output json`，不会改变文本模式。

字段投影只改变展示形状，不改变命令执行结果或严格退出码。例如 `check` 返回 `warn` 时，即使只输出 `status`，配合 `--strict-exit-codes` 仍退出 `3`。需要稳定 envelope 时不要使用 `--fields`；需要最小上下文时应至少选择 `command / ok / status / error` 以及当前动作所需的 `result`、`artifacts` 路径。

`--output-file` 适合把结果交给后续脚本或避免终端上下文膨胀：

```powershell
python gemini_translate_batch.py check <manifest> `
  --output json --non-interactive --strict-exit-codes `
  --compact --output-file .\check-result.json
```

成功写入时，命令的业务退出码保持不变；调用方随后读取自己传入的文件路径。CLI 会在 workflow 执行前探测明显不可写的目标，避免已知失败路径触发业务副作用。

若文件无法创建或原子替换，诊断写入 stderr，完整的 `OUTPUT_FILE_WRITE_FAILED` envelope 改为回退到 stdout（不应用 `--fields` 投影）；严格模式退出 `5`，兼容模式退出 `1`。调用方必须同时检查 `error.details.workflow_started` 与 `error.details.command_completed`：前者为 `false` 表示前置探测失败、workflow 未执行；前者为 `true` 而后者为 `false` 表示 workflow 已启动但以错误结束；两者都为 `true` 表示 workflow 已成功完成后结果文件落盘失败，写操作可能已经生效。后两种情况可结合 `original_ok`、`original_status` 或 `original_error_code` 判断原命令结果。

## 机器发现


Agent 可在不加载项目配置、不读取 API Key、也不触发 workflow 的情况下查询当前 CLI：

```powershell
python gemini_translate_batch.py capabilities
python gemini_translate_batch.py schema status
```

两个命令都直接向 stdout 输出 `schema_version=1` 的 JSON：

- `capabilities` 返回 CLI 版本、结果契约版本、完整命令索引，以及每个命令是否支持 JSON、严格退出码、非交互和显式 target；
- `schema <command>` 返回该命令当前的 positional/options、类型、required、repeatable、choices、默认值和帮助文本；
- `capabilities.commands` 也声明各命令是否支持 compact、字段投影和文件输出；`schema` 给出这些选项的实时 argparse 形状；
- schema 直接从现行 argparse 定义生成，`--help` 仍是人类阅读的事实来源，不维护第二份手写命令表。

`capabilities` 与 `schema` 本身就是 JSON 命令，也接受 `--compact / --fields / --output-file`，但不需要也不提供冗余的 `--output json`。

没有单独提供 `commands` 命令，因为 `capabilities.commands` 已覆盖同一用途。输出裁剪是公开参数，不存在 discovery schema 之外的隐藏 Agent 行为。
没有 `--output json` 时仍使用原有人类可读文本。当前结构化模式覆盖上面的核心命令、
版本资产/复用命令以及 revision / keyword / final-review 工作流命令（完整清单以
`capabilities` 的 `machine_output` 标记为准）；其他子命令以各自 `--help` 和落盘产物为准。

## SugarCube 单文件 HTML

在配置中选 `engine: "sugarcube"`，将 `game_root` 指向独立工作目录，并设置项目内的 `sugarcube.source_html` 和独立的 `sugarcube.output_html`。当前支持 Twine 2 导出的 SugarCube **2.37.3** 单文件 HTML，覆盖静态正文、受支持的选项和分支。会随搬移失效的相对资源会阻断写回。先运行 `doctor`，用 `coverage-status --export-dir <DIR>` 导出覆盖材料，审阅后用 `coverage-review-import --file <REVIEW_JSON>` 导入。

若歧义 Wiki 标签实际是静态按钮，可在覆盖材料中查看同名标签对应的 passage、目标和邻近原文，逐位置确认后再核对覆盖。 [逐位置确认 Wiki 标签](sync_workflow.md#逐位置确认-wiki-标签)

耐久 Sync 使用 `translate-preflight --strategy sync`、`sync-start`、`check <RUN>` 和 `apply <RUN>`。Gemini Batch 使用显式的 SugarCube 清单和分包编号。

```powershell
python gemini_translate_batch.py translate-preflight --strategy gemini_batch --profile <GEMINI_PROFILE_ID> --output json
python gemini_translate_batch.py sugarcube-batch-build --output-dir <NEW_DIR> --profile <GEMINI_PROFILE_ID>
python gemini_translate_batch.py submit <MANIFEST> --part 1
python gemini_translate_batch.py status <MANIFEST> --local
```

预检与封包在本地完成，省略 `--profile` 会使用项目的 Batch 路由。`submit` 会上传并创建远端任务。逐包回收并补齐父任务后，对同一父清单运行 `check`，打开返回的绑定 HTML 预览，再在门禁为 `allow` 时执行 `apply`。缺口补译、回执恢复及路径约束见 [SugarCube 工作流](sync_workflow.md#sugarcube-单文件-html)。术语预筛和宏草拟可分别从 `sugarcube-keywords` 和 `sugarcube-macro-draft` 离线开始。

已入库译文可离线使用 `sugarcube-query <RUN_OR_PARENT> --passage <PASSAGE> --output json` 查找，再用 `sugarcube-revise <RUN_OR_PARENT> --candidate-id <ID> --translated-text <TEXT>` 订正。也可输入 `--patch <JSON_OR_JSONL>`，并用 `--dry-run` 预览。保存后需要重新检查和核对新预览。 [定点订正已入库译文](sync_workflow.md#定点订正已入库译文)

## 1. 安装核心依赖

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python gemini_translate_batch.py --version
python gemini_translate_batch.py --help
```

Linux / macOS 激活命令为 `source .venv/bin/activate`。CLI 不需要安装 `requirements-gui.txt`。

## RPG Maker MV

安装后先看[首期支持矩阵](rpgmaker_mv_sync.md#首期支持矩阵)。按[配置示例](rpgmaker_mv_sync.md#配置源目标和支持窗口)设置 `rpgmaker_mv`、只读原版、独立目标副本和核对过的核心／插件清单。默认处理事件正文与选项镜像。无需生成 Ren'Py TL 模板。

1. 首次接入游戏或换版时，先运行只读静态调查：`python gemini_translate_batch.py mv-compatibility --game-root <GAME_DIR> --export-dir <COMPAT_DIR> --output json`（见[MV 兼容性调查](rpgmaker_mv_sync.md#mv-兼容性调查与待审阅清单756)）。草稿不可直接充当 `support_window_file`；独立审阅并另存批准文件后再继续配置。
2. 运行 `python gemini_translate_batch.py doctor`，再用 `coverage-status --export-dir <DIR>` 导出材料。以下子命令均沿用同一脚本前缀。
3. 完成[独立覆盖审阅](rpgmaker_mv_sync.md#独立覆盖审阅)，用 `coverage-review-import --file <REVIEW>` 导入并重跑 `doctor`。确认范围、模型与预算后，选择一条路线。
   - [耐久 Sync](rpgmaker_mv_sync.md#运行恢复和写回) 用 `translate-preflight --strategy sync` 预检，运行 `sync-start`，保存返回的任务标识。
   - [Gemini 直连 Batch](rpgmaker_mv_sync.md#gemini-batch) 用 `translate-preflight --strategy gemini_batch --profile <PROFILE>` 预检，再用 `build --profile <PROFILE> --skip-prepare` 建包。拿同一 manifest 依次执行 `submit`、`status`，完成后 `download`。
4. 对同一 Sync 任务或 Batch manifest 执行 `check`。确认最新 `writeback_gate.decision=allow`（Sync 同时核对检查预览，Batch 核对检查与质量报告）后，才对它执行 `apply`。在副本中复测字体、分支和读档。换版或中断时按[更新与恢复](rpgmaker_mv_sync.md#更新与恢复)处理。

## 2. 准备配置与项目（Ren'Py）

默认本地文件为：

| 位置 | 文件 | 用途 |
|---|---|---|
| 工具仓库根目录 | `api_keys.json` | Gemini API Key；也可使用 `GEMINI_API_KEY`、`GEMINI_API_KEY_2`、`GEMINI_API_KEY_3` 环境变量 |
| 工具仓库根目录 | `translator_config.json` | 当前 `game_root`、模型、过滤器和运行参数 |
| 当前游戏 `work` 目录 | `glossary.json` | 项目术语，可选 |
| 当前游戏 `work` 目录 | `macro_setting.md` | 角色口吻和世界观约束，可选 |
| 当前游戏 `work` 目录 | `project_context_settings.json` | 当前项目的 Batch RAG / 原文索引开关，可选 |

首次配置时，可从仓库中的 `*.example.*` 文件复制；如果目标文件已存在，先读取并保留现有值，不要直接覆盖。`translator_config.json.game_root` 应指向游戏的 `work` 目录，例如：

```json
{
  "game_root": "C:/games/Game_Example/work"
}
```

`api_keys.json` 保存在本机不等于请求内容留在本机。Gemini 调用会把认证信息、待译文本、提示词和启用的上下文发送给 Google；LiteLLM 同步调用会发送给所选 Provider。本项目没有自建模型中转服务。处理敏感文本前应核对供应商当前条款，并确保对发送的游戏内容拥有必要权限；详细边界见 [同步翻译工作流](sync_workflow.md#gemini-与-litellm-数据边界)。

典型项目结构：

```text
Game_Example/
├─ original/
├─ work/
│  └─ game/
│     └─ tl/
│        └─ <language>/
└─ build/
```

如果只有 `original/game` 且 `work` 不存在或为空，可运行：

```powershell
python gemini_translate_batch.py bootstrap-work
```

这只创建工作副本，不生成 TL 模板，也不调用 Gemini。生成模板所需的 Ren'Py SDK 和 prepare 配置见 [安装与本地配置](setup.md)。不要运行来源不明的 `prepare.unpack_command` 或 `prepare.template_command`；`translator_config.json` 是可执行的本地配置。

## 3. 只读预检

```powershell
python gemini_translate_batch.py doctor
python gemini_translate_batch.py translate-preflight --strategy sync --profile <PROFILE_ID>
python gemini_translate_batch.py translate-preflight --strategy sync --output json
```

`doctor` 不调用 Gemini，也不写回 `.rpy`。确认输出中的 `game_root`、`tl_subdir`、目录语言、生成目标和待译数量符合预期。生成目标当前只支持简体中文。遇到阻塞项时先修复；可选建议不应被误判为强制失败。

`translate-preflight` 同样离线只读：扫描当前项目并构建共享 TranslationPlan，报告模型/策略、待处理计数、上下文来源、成本、本次扫描的 coverage 摘要、已有质量摘要与风险，不调用 Provider / embedding，也不执行 prepare。文本模式在 counts 后打印成本 / coverage / 质量三行；`--output json` 仍只输出 envelope。未知价格不能当成 0 或免费；`stale` / `not_available` 质量报告不能当成通过。预检 `ready` 不是 `check` / `apply` 授权。质量摘要按执行方式取可验证来源：Batch 读 latest manifest，durable Sync 读最新 run 已完成 `check` 的绑定预览；两者都要求项目与 plan fingerprint 匹配。

分块、局部前后文、Macro 和输出预算按所选执行方式读取：`gemini_batch` 使用
`batch.*`，`sync` 使用 `sync.*`，不会用 Sync 分块替代 Batch。预检不执行检索；
启用检索层时成本仍是未包含该层的离线估算，并通过风险提示说明。

## 4. 执行安全 Batch 流程

先构建本地任务包：

```powershell
python gemini_translate_batch.py build
```

从输出中取得 manifest，例如 `logs/batch_jobs/<package>/manifest.json`。后续始终使用同一个确切路径：

```powershell
python gemini_translate_batch.py submit logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py status logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py download logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py check logs/batch_jobs/<package>/manifest.json
```

执行约束：

- 提交前按任务要求设置并确认成本上限；参数以 `submit --help` 为准。
- `status` 显示云端任务成功后才运行 `download`；仍在运行时等待并再次查询，不要重复提交。
- `check` 是干跑校验，不修改 `.rpy`；它会输出 `writeback_gate` / `quality_gate`（文本模式仍保留
  `Safety status` 行），并把结构失败报告写入 `check_failures.jsonl`、质量报警写入 `quality_findings.jsonl`。
- `writeback_gate.decision=deny` 时停止写回，阅读 `check_failures.jsonl` 及命令输出，再按
  [Batch 工作流与安全检查](batch_workflows.md) 使用 retry、repair 或 revision 流程。
  Ren’Py 的 `repair` 中断后，沿用原始参数并追加 `--resume <RUN_DIR>`，复用已保存的模型响应。
- `quality_gate.decision=needs_review` 不阻止写回，但必须在写回后按规则、文件与严重程度处理报警。

只有 `writeback_gate.decision=allow` 时才执行。`allow` 是**结构性写回安全**结论，不是译文质量验收：

```powershell
python gemini_translate_batch.py apply logs/batch_jobs/<package>/manifest.json
```

`apply` 写回前会再次验证 manifest、results 和当前源文本；任一方漂移都应视为需要重新检查，而不是绕过。

## 5. 完成与交付

- 检查 `apply` 摘要和目标 `.rpy` diff。
- 在 Ren'Py 中运行 lint 或项目既有 smoke test。
- 按 `quality_findings.jsonl` 运行机械质量检查，并对错译、术语、语气、反讽和上下文一致性进行人工/LLM 通读；不能把 `writeback_gate=allow` 报告成“译文质量合格”。
- 报告使用的 manifest、最终安全等级、写回结果和仍未处理的失败项。
- 不提交 `api_keys.json`、`translator_config.json`、私有游戏脚本、`logs/` 或 Batch 结果到公开仓库。

完整子命令和恢复流程见 [Batch 工作流与安全检查](batch_workflows.md)；配置、SDK 与目录/生成语言见 [安装与本地配置](setup.md)。

## Ren'Py 单次隔离运行与显式目标（#717）

需要针对某个 Ren'Py 项目运行预检、环境检查、模板准备、上下文预建或耐久 Sync／`check`，而不修改全局 `translator_config.json` 或受 `GAME_ROOT` / `SA_GAME_ROOT` 影响时，使用单次目标参数或冻结的 `ProjectRunConfig`：

```powershell
# 解析并只读查看隔离运行配置（不写入全局 translator_config.json）
python gemini_translate_batch.py project-run-config --project-id <PROJECT_ID> --workspace <WORKSPACE_ROOT> --output json --strict-exit-codes

# 持久化并复核冻结配置
python gemini_translate_batch.py project-run-config --project-root <PROJECT_ROOT> --write <RUN_CONFIG.json> --output json --strict-exit-codes
python gemini_translate_batch.py project-run-config --verify <RUN_CONFIG.json> --output json --strict-exit-codes

# 以隔离目标执行只读检查、预检或耐久 Sync（止于 check）
python gemini_translate_batch.py doctor --run-config <RUN_CONFIG.json> --output json --non-interactive --strict-exit-codes
python gemini_translate_batch.py translate-preflight --project-root <PROJECT_ROOT> --strategy sync --output json --strict-exit-codes
python gemini_translate_batch.py sync-start --run-config <RUN_CONFIG.json> --output json --strict-exit-codes
python gemini_translate_batch.py check <RUN_ID> --run-config <RUN_CONFIG.json> --output json --strict-exit-codes
```

目标选择优先级（高 → 低）：

1. `--run-config <PATH>`（冻结配置，运行前重验指纹与磁盘快照）
2. `--project-id <ID>`（配合 `--workspace <DIR>` 或全局 `workspace_root`）或 `--project-root <DIR>`（可选 `--tl-subdir`）
3. 全局 `translator_config.json` 的 `game_root`（仅未提供显式目标的传统调用）
4. 环境变量 `GAME_ROOT` / `SA_GAME_ROOT`（仅未提供显式目标且 `game_root` 为空时的兼容回退）

安全约束：

- 提供任何显式目标参数后，全局 `game_root` 和 `GAME_ROOT` / `SA_GAME_ROOT` 会被完全忽略；路径无效、项目 ID 不存在、非 Ren'Py 引擎、快照漂移或配置被篡改时直接阻断，**绝不回退**到当前全局项目。
- 全局 `translator_config.json` 保持字节不变；`bootstrap-work` 在隔离模式下强制不回写 `game_root`。
- 日志、`sync_runs`、`batch_jobs` 与工具侧上下文库按 `project_key`（规范化路径摘要）隔离，同名不同目录项目互不串用；`glossary_file`、`macro_setting_file`、`source_game_dir` 重新归属到目标项目。
- `ProjectRunConfig` 仅保存凭据引用（`api_keys_file` 与 `provider_refs`），拒绝任何内联密钥值。
- 隔离执行禁止写回命令（`apply`、`apply-revisions`、`work-apply`、`work-preview`、`sync-revisions`、`repair`）。
- 常见稳定错误码：`PROJECT_TARGET_CONFLICT`（退出码 2）、`PROJECT_TARGET_INVALID`、`PROJECT_ENGINE_MISMATCH`、`PROJECT_SNAPSHOT_CHANGED`、`PROJECT_RUN_CONFIG_INVALID`、`QUEUE_WRITEBACK_FORBIDDEN`、`PROJECT_TARGET_NOT_SUPPORTED`（均退出码 4）。

Python 队列／编排调用方可通过 `execution.project_run_config.run_isolated_renpy_command(...)` 在独立子进程中执行单个项目命令。

## Ren'Py 持久化后台队列（#718）

需要一次管理多个 Ren'Py 项目并在后台串行执行（不依赖 GUI 常驻、严禁写回）时，使用 `queue-*` 子命令：

```powershell
# 创建队列任务（四种模式：prepare_only / translate_only / prepare_and_translate / check_only）
# 可选 --model <PROFILE> 指定翻译模型方案，--max-cost <USD> 记录正数美元预算上限
python gemini_translate_batch.py queue-create --mode prepare_and_translate --project-id <ID_1> --project-id <ID_2> --workspace <WORKSPACE_ROOT> --model <PROFILE> --max-cost 5.0 --output json --strict-exit-codes

# 启动独立后台 Worker（加 --foreground 可在当前进程执行）
python gemini_translate_batch.py queue-start <JOB_ID> --output json --strict-exit-codes

# 查询状态 / 列表（JSON 输出含共享 allowed_actions、overview 汇总与 has_writeback_action: false）
python gemini_translate_batch.py queue-status <JOB_ID> --output json
python gemini_translate_batch.py queue-status --output json

# 暂停、恢复、停止、调整顺序、跳过与重试未完成阶段
python gemini_translate_batch.py queue-pause <JOB_ID> --output json
python gemini_translate_batch.py queue-resume <JOB_ID> --start --output json
python gemini_translate_batch.py queue-stop <JOB_ID> --output json
python gemini_translate_batch.py queue-reorder <JOB_ID> --item-id <ITEM_2> --item-id <ITEM_1> --output json
python gemini_translate_batch.py queue-skip <JOB_ID> <ITEM_ID> --reason "暂缓" --output json
python gemini_translate_batch.py queue-retry <JOB_ID> --item-id <ITEM_ID> --output json
```

行为与安全约束：

- 状态真源为 SQLite WAL 数据库（默认 `logs/queue/queue.sqlite3`，可用 `--queue-db <PATH>` 覆盖）。
- 同一时刻通过内核锁 `worker.lock` 和 SQLite `worker_leases` 互斥，双启动不会重复领取；默认单项目串行。
- 后台 Worker 独立于 GUI／启动进程生存。重启时先识别在途子进程 PID（存活则等待并采用原子写出的 `result.json`）；未产生结果的 `translate` 阶段标记为 `outcome_unknown` / `blocked`，绝不盲目重发。
- `pause` 在阶段边界生效；`stop` 停止后续派发并拒绝恢复；`retry` 仅重置未完成阶段，已完成阶段不会重复执行。
- 队列不含且禁止任何写回阶段或命令（`apply`、`apply-revisions`、`work-apply`、`work-preview`、`sync-revisions`、`repair`）。

### 单项目隔离预处理与就绪判断（#719）

队列 `prepare` 阶段与独立的 `queue-prepare` 子命令共用 `execution.queue_prepare.run_project_prepare(...)`：

```powershell
# 仅本地模式（默认）：零模型与 embedding 请求，输出 ready / no_translation_needed / blocked
python gemini_translate_batch.py queue-prepare --project-root <PROJECT_ROOT> --local-only --template-protection isolate --output json

# 队列创建时可指定预处理策略（--local-only 与 --allow-billable-context 互斥）
python gemini_translate_batch.py queue-create --mode prepare_and_translate --project-root <PROJECT_ROOT> --local-only --template-protection block --output json
```

- **离线步骤**：拒绝未知自定义命令、版本与 `work/` 检查、按需 `bootstrap-work`、内置受信任 `.rpa` 解包、模板生成/隔离刷新、项目分析结构草稿、`translate-preflight`。
- **可选计费步骤**：关键词提取（模型）、项目分析生成（模型）、Source Index（embedding）、RAG（embedding）。`--local-only`（默认）跳过全部计费步骤并记为 `skipped_local_only`；显式传 `--allow-billable-context` 才执行。
- **模板与人工译文保护**：发现已有人工译文且需要刷新模板时，`--template-protection isolate`（默认）在隔离暂存目录生成模板且仅复制新增 `.rpy`，绝不覆盖已有人工译文；`block` 直接阻塞为 `PREPARE_TEMPLATE_OVERWRITE_RISK`。
- **自定义命令拒绝**：任何 `prepare.unpack_command`、`prepare.template_command` 或 `prepare.allow_shell_commands=true` 均立即阻塞（`PREPARE_UNTRUSTED_CUSTOM_COMMAND`），不启动子进程。
- **重复运行复用**：匹配 `prepare_receipt.json`（版本、源码与 TL 摘要及策略一致）时直接复用已完成产物，跳过 SDK 与计费步骤。
- **就绪结果**：`ready`（可进入翻译）、`no_translation_needed`（零待译且覆盖已确认；队列后续阶段自动跳过）、`blocked`（附明确原因；单项阻塞不影响其余项目继续运行）。

### 串行 Durable Sync 执行、断点续跑与批量检查（#720）

队列 `translate` / `check` 阶段与独立子命令共用 `execution.queue_execution`：

```powershell
# 单项目耐久同步翻译（确定性 client token，支持已有运行采用/续跑，不写回）
python gemini_translate_batch.py queue-translate --project-root <PROJECT_ROOT> --client-token queue:<JOB_ID>:<ITEM_ID> --output json

# 绑定指定 Durable Sync 运行执行离线检查（零模型调用、禁止隐式 latest、不写回）
python gemini_translate_batch.py queue-check --project-root <PROJECT_ROOT> --run-id <RUN_ID> --output json

# 多项目仅检查队列（每个项目必须提供显式 --bound-run-id）
python gemini_translate_batch.py queue-create --mode check_only --project-root <P1> --bound-run-id <RUN_1> --project-root <P2> --bound-run-id <RUN_2> --output json
```

- **恢复与防重发**：每次翻译绑定 `client_token = queue:<job_id>:<item_id>` 与 `run_id_file`。重启或重试时先核对磁盘既有 Durable Sync 运行：未落盘可安全重置重试；已完成直接采用；存在干净待译块时通过 `sync-resume` 续跑；存在 `in_flight` 或 `outcome_unknown` 请求时阻塞，绝不盲目重发。

- **仅翻译**在目标语言和文件筛选范围内找不到模板时返回 `QUEUE_TEMPLATE_MISSING`。请先核对语言、筛选和预处理配置。已有模板且覆盖确认、待译为零时才自动跳过。
- **大项目**的新运行按计划分块数放宽总尝试次数和总时长，保留单块重试限制与费用上限。旧运行沿用创建时冻结的策略。部分失败已终止时，队列重试只接回原结果。确认失败原因、费用和隔离配置后，可用同一项目的 `sync-derive <RUN>` 复用有效结果并补译剩余项。派生运行会另行调用模型，不继承队列预算。
- 同一队列项接回同一个运行时，累计费用只计一次。任一已派发请求缺少金额时，账本保留已知金额及未知项的预留。设置预算时会在下一次队列计费派发前暂停，结果未知的请求仍需独立确认。

### 统一预算账本、计费风险与异常恢复策略（#722）

队列状态库已升级为 schema v2（自动将 v1 平滑迁移至 v2），新增幂等 `queue_cost_ledger` 账本，并由 `execution.queue_policy` 统一约束 Worker、CLI 与任务中心：

- **四类分项记账**：覆盖正文翻译（`translation`）、术语提取（`keywords`）、项目分析（`project_analysis`）与 Embedding（`embedding`）。估算与实际用量严格分离，缺失实付保持 `None`（显示为「未知」），绝不将估算冒充实付。
- **正文预算**。仅翻译和预处理后翻译都会在领取正文阶段前，使用项目隔离配置和所选 Profile 离线预检。无需手填项目估价。预处理估价、启动和续跑使用同一 Profile。只有下限、币种非 USD 或价格未知时，不能据此派发。
- 设置预算后，Durable Sync 会在每次正文请求（含重试和拆分）前核对剩余额度，把在途预留和已报告费用计入。请求已发出时无法撤销收费，实际费用仍可能超过估算。即使最后一个项目超支，队列也会暂停并保留运行记录。预算耗尽而关闭的请求按 Durable Sync 的未完成项处理，恢复队列不会自动重发这些请求。
- **派发前预算门禁与在途预留**：设置 `--max-cost <USD>` 后，每次计费派发前按 `剩余预算 = 预算上限 - (已发生实付 + 在途预留)` 校验；遇到预算不足（`QUEUE_PAUSED_BUDGET_EXCEEDED`）、价格未知（`QUEUE_PAUSED_PRICING_UNKNOWN`）、既有费用未知（`QUEUE_PAUSED_COST_UNKNOWN`）、未确认结果未知（`QUEUE_PAUSED_OUTCOME_UNKNOWN`）或余额/配额不足（`QUEUE_PAUSED_INSUFFICIENT_BALANCE`）时暂停全队列并记录明确原因。
- **失败分级与退避**：单项目准备失败或快照变化隔离该项目并继续其余项目；仅对未发生不可逆计费的网络/限流瞬态错误做有界指数退避重试，超限后隔离。
- **未知结果证据与确认门禁**：发生 `outcome_unknown` 时保留证据并阻止普通重试（返回 `QUEUE_OUTCOME_UNKNOWN_ACK_REQUIRED`）。仅在核对证据并显式传入 `--ack-unknown-billing`（或在 GUI 任务中心弹窗确认）后才允许重试：
  ```powershell
  python gemini_translate_batch.py queue-retry <JOB_ID> --item-id <ITEM_ID> --ack-unknown-billing --output json
  ```
- **仅检查三段报告**：`check` 强绑定显式 `run_id`，拒绝空值与 `latest`；零模型调用，分别输出 `valid_translations`（有效译文）、`check_conclusion`（检查结论）与 `quality_warnings`（质量告警）。即使 `writeback_gate.decision=allow`，队列也绝不调用 `apply` 或 `work-apply`。
