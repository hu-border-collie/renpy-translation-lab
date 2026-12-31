# Batch 工作流与安全检查

文档地图：[docs/README.md](README.md)

RPG Maker MV 的翻译 Batch 入口、材料／审阅前置和拆包恢复约束见
[MV Batch](rpgmaker_mv_sync.md#gemini-batch)。它复用本页的提交、下载、检查、补译与普通写回；
MV 不运行 Ren'Py prepare，另目录导出、Batch 关键词与订正不在 MV 支持范围。
MV 的上下文预建可用 `bootstrap-rag --strategy gemini_batch` /
`bootstrap-source-index --strategy gemini_batch` 指定 Batch 的库与 embedding 绑定。

本文档记录 Batch 流程中偏内部或高级的部分。日常入口见根目录 `README.md`。

宿主生成译文的 [外部初译工作包（实验 CLI）](external_translation_work.md) 使用
`work-export / work-read / work-submit / work-status / work-preview / work-apply`，并复用本文的
`check` 和安全写回门禁。它保存版本化成果而不创建 Provider 请求；外部包没有 TranslationPlan，
也不走旧包的兼容回退。真实章节 A/B1/B2/C 对照尚待授权样本和预算。

## 新项目的初译默认值

新项目默认使用 `gemini-3.1-flash-lite` Batch：每块最多 60 条、18,000 原文字符，
前文 30 / 后文 10，输出上限 12,288，temperature 0.2，补译块 8 条 / 4,000 字符。
`thinking_level` 默认空字符串，表示不发送思考档、沿用模型默认行为，并非关闭思考。
输出上限不是实际收费 token 数；出现截断时先检查失败块并缩小补译范围。

Macro 和词法词表继续参与上下文。历史译文 RAG 默认关闭；已有可靠译文时可启用。
Source Index 是独立的原文检索开关，新项目按需启用，关闭 RAG 不会关闭已有原文
索引设置。Story Memory、Project Analysis 和已发布简报自动注入默认关闭，有可靠
制品时再启用。明确保存的全局配置及项目级上下文开关优先，不会因默认值更新而迁移。

这些是[模型、上下文与分块实验](archive/experiments/translation_model_context_reassessment_2026-10-11.md)
之后的初译起点，不是所有模型的最佳预设。Sync 默认输出上限仍为 24,576，避免将
Batch 的经济上限套到其他 Provider 的思考输出；其余已保存的 Sync 设置保持有效。

## TranslationPlan 与请求诊断

普通初译的 `build` 与 Sync 共用同一套 `TranslationPlan`、chunk、canonical
system/user prompt、response schema 与 ContextAssembler。manifest 的
`translation_plan` 保存 plan/source/adapter identity、稳定 request ID、prompt/request
fingerprint 及每个请求的上下文预算、裁剪和舍弃诊断；`requests.jsonl` 只在外层增加
Gemini Batch envelope。诊断页显示 plan 指纹、请求数与裁剪摘要，完整请求仍只在本地
产物中查看，不回显凭据。

初译 response schema 保留 `translations` 数组及 `id` / `translation` 字段与类型，
不把分块条数写入远端 `minItems` / `maxItems`；这类数组长度约束可能在上下文仍充足时
被 Gemini 拒绝。结果完整性由共享本地合同检查期望 ID、缺项、重复 ID、未知 ID 和空译文，
Batch 与 Sync（包括 GUI 包装层）使用同一套检查。

原生空模板的英文原文和目标栏原值是不同字段。新包会保留 Adapter 提供的
`live_catalog_text`，包括空字符串，供 `check` 和写回前验证目标栏原值；源文件快照仍需匹配。
历史包若已丢失该字段，应从可信源模板重新 build，不能根据当前空栏猜补旧 manifest。

`submit` 在上传任何 JSONL 或创建云端任务前，会校验 plan fingerprint、manifest chunk、
`requests.jsonl`、当前 source snapshot 与 adapter/version。任一绑定陈旧或被修改都会要求
重新 build。缺少 `translation_plan` 的旧包仍可读取并按旧合同 check/apply，但会明确显示
legacy compatibility：它没有新增的 plan/request freshness 保护，不应继续提交新的模型任务。
`split` 子包会保存父 plan 的切片并重新签名；`build-retry` 的 D7 派生请求会保存带 lineage
的 child plan。两者都继续执行相同的 submit/check/apply 请求内容与 freshness 校验，而不是
复用无法与子包请求一一对应的父 plan summaries。

## 目录语言、生成目标与 TL 路径

- **生成目标**当前只支持简体中文：`generation.target_language` 省略或 `schinese`。共享提示词要求 Simplified Chinese，校验也检查中文字符。
- **目录语言**由 `tl_subdir` 末段与 `prepare.language` 决定，传给 Ren'Py `translate` 并决定扫描/写回路径。两者末段应一致。自定义目录名（如 `game/tl/japanese`）可用，但不会把模型目标改成日语。
- `doctor`、`build`、`generate-template` 与 Batch 启动 banner 会打印 TL 路径、目录语言和生成目标；manifest 记录 `tl_subdir` / `target_language`（目录语言）以及 `generation_target`。
- 订正、关键词提取、最终审校与项目分析均按简中 TL 内容工作；它们不提供其他生成目标。

### 校验边界（当前版本）

`check` 默认要求译文包含中文字符（实现上检测 Unicode 中文范围，不包含日文假名或韩文），适用于以简体中文为目标的批次。以下情况允许保留非中文译文（无需改配置）：

- 术语表中的固定译法、保留英文名/缩写、玩家名比较行等启发式规则
- 特定 UI/制作人员名单文件路径上的静态文本（`batch.non_chinese_validation` 白名单，build 时写入 manifest `non_chinese_rules`）

可在 `translator_config.json` 的 `batch.non_chinese_validation` 中覆盖或追加路径；GUI 高级设置提供「非中文白名单追加路径」。默认白名单已覆盖真实项目烟测中遇到的常见 UI / 制作人员名单路径。

当前版本不会把日语/韩语当作生成目标。若目录语言不是 `schinese`，`No Chinese characters` 仍按简中生成合同检查；目录名本身不是放宽校验的信号。非中文白名单只覆盖专名/静态名单等例外。换目录前请先跑 `doctor` 确认 TL 路径与生成目标。

`allow_non_chinese_batch_translation` 在单次校验调用内会缓存 TL/source 文件读取，避免 short-circuit OR 链重复打开同一文件；pass/fail 结果与缓存前一致。

### 校验的语义边界

`writeback_gate.decision=allow` 只表示**结构性写回安全**（源文本匹配、标签/占位符完整、含中文字符等），**不表示译文内容质量合格**；`quality_gate` 负责报告机械质量报警。私有项目副本中一个数千块章节的审校表明，初译直出即使结构检查通过仍存在系统性文本问题：

- `{w=...}` 标签插进中文词语中间，达到数百处；
- 中文与英文/数字紧贴缺空格，达到数百处；
- 已知机器错乱词残留和标签后英文词缀问题数量较少，但均有确认样本。

结论与建议：

1. 直出文本只能作为草稿，交付前必须经过“机械质量门禁 + 人工/LLM 通读审校”两层处理。
2. 本页上文列出的机械规则已由 `check` 写入 `quality_findings.jsonl`（稳定 reason code、定位、原文/译文和证据）；默认只报警，可在 `batch.quality_gate.rules` 中把特定规则提升为 `blocker`。处理完 `blocker` 后仍需把剩余报警按规则、文件与严重程度复核。
3. 语义层（错译、反讽丢失、术语取舍、语气）无法由脚本保证，仍需逐块通读。

检查后可把当前 `quality_findings.jsonl` 导出为单文件 HTML 体检报告。报告内置规则、严重程度、确认状态与全文筛选，可离线打开或打印；它只读取当前 manifest 和 findings，不修改译文、确认状态或写回门禁：

```powershell
python gemini_translate_batch.py quality-report logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py quality-report logs/batch_jobs/<package>/manifest.json --html review/quality.html
```

默认输出为 findings 同目录下的 `quality_report.html`。报告内容可能包含游戏原文、译文和文件名，分享前应按私有项目资料处理。

## 命令说明

普通用户推荐通过 GUI 执行这条流程；Agent、脚本和 CI 可在核心命令（及 revision / keyword / final-review 工作流命令）后追加 `--output json`，获得 `schema_version=1` 的统一结果 envelope：

```powershell
python gemini_translate_batch.py check logs/batch_jobs/<package>/manifest.json --output json
```

JSON 模式下 stdout 只包含结果文档，原有 banner、进度、prepare 子进程输出和诊断文本实时进入 stderr。`result` 提供业务摘要，`artifacts` 提供 manifest / results / 检查报告路径，`status` 表示 job state 或检查结论 `ready / ready_with_warnings / blocked`。文本模式和默认退出码保持兼容；判断能否写回应读 `result.check.writeback_gate.decision`，只有 `allow` 才可继续 `apply`。

恢复批量翻译时，先用 `status <MANIFEST> --local --output json` 读取任务记录与提交日志。这一步无需 API Key，也不会查询云端。按 `result.next_action` 继续，可能是 `submit`、`resume-submit`（`submit --resume`）、`recover-submit`、`status`、`download`、`check` 或空字符串（没有可自动执行的步骤）。需要查询云端时，去掉 `--local`。状态结果还提供 `result.retry_parent_manifest_path` 和 `result.writeback_gate`，后者仅在已有检查仍与当前结果匹配时返回 `allow`。实际写回仍遵守 `check → apply`。

自动合并补译时，先对补译包运行 `check <RETRY_MANIFEST> --output json`。当检查门禁为 `allow` 时，补译包的 `result.next_action` 为 `merge-retry`，其余情况为空。随后运行 `merge-retry <PARENT_MANIFEST> <RETRY_MANIFEST> --require-checked-retry`，命令会核对补译包最近一次检查的门禁和实际读入的结果字节。结果变更后须重新检查补译包。合并成功后，重新检查父任务再进入写回确认。只有质量报警时仍可推进，配置为阻断项的规则会拒绝自动合并。

### Parser-level 错误

如果原始参数中包含精确的 `--output json` 或 `--output=json`，但 argparse 在生成参数 Namespace 前失败（例如未知参数、缺少参数值或非法 choice），CLI 会在 stdout 输出一个 schema v1 的错误 envelope：`error.code=ARGUMENT_PARSE_ERROR`，退出码为 `2`，并把原生 argparse usage / error 诊断保留在 stderr。若已识别出合法子命令，envelope 的 `command` 使用该名称；最早期无法识别子命令时使用 `command=cli`。

这种失败发生在 workflow、`--output-file` 安全探测和字段投影之前，因此错误 envelope 始终回退到 stdout，不会尝试写入不完整参数中的输出路径。机器模式的识别边界是有意收窄的：未出现精确 JSON 输出标记（包括 `--strict-exit-codes` 单独出现）、`--output` 缺少值，或 `--output` 使用非 `json` 值时，继续使用普通 argparse 文本错误和退出码 `2`。扫描遇到 `--` 后停止；其后的参数全部按 positional 数据处理，不会再触发 JSON 或 `--compact` 识别。

Agent 可追加 `--strict-exit-codes`（必须与 `--output json` 同时使用），启用稳定的语义退出码：`0` 成功/继续轮询，`1` 未分类内部错误，`2` 用法错误，`3` 需要处理（例如 `warn`，或 reconciliation 的 `attention`），`4` 被安全门禁阻止或任务终止失败，`5` 输入/配置/状态失效，`6` 远端临时错误、可稍后重试。例如：

```powershell
python gemini_translate_batch.py check logs/batch_jobs/<package>/manifest.json --output json --strict-exit-codes
```

严格模式下也不能只看退出码：必须同时读取 envelope 的 `ok`、`status` 和 `error`。job pending/running 是成功查询，退出 `0`；`check` 在 `ready` 时退出 `0`，`ready_with_warnings` 退出 `3` 但仍满足写回门禁（`writeback_gate.decision=allow`），`blocked` 退出 `4`。错误时优先使用稳定的 `error.code`、`retryable`、`suggested_action` 与权威的 `details.semantic_exit_code`，不要解析自然语言 `message`。


需要确定性调用时追加 `--non-interactive`。该选项保证支持该选项的命令不等待 stdin，并让 `submit / status / download / check / apply / quality-ack / quality-unack / quality-report` 以及 `preview-revisions / export-keywords / review-keywords / final-review-status / final-review-export / final-review-resume / final-review-run-sync / final-review-ingest-results / final-review-create-revisions` 必须显式接收 manifest 或 package target；因此不会读取 latest manifest，`submit` 也不会隐式 build。`merge-keywords-to-glossary` 的 target 本就是必选参数，`--non-interactive` 下若未同时传 `--yes` 或 `--dry-run` 会直接拒绝交互式逐条确认。缺少 target 时 JSON envelope 返回 `EXPLICIT_TARGET_REQUIRED`，配合 `--strict-exit-codes` 退出 `5`。

```powershell
python gemini_translate_batch.py apply logs/batch_jobs/<package>/manifest.json --output json --non-interactive --strict-exit-codes
```

只需关闭 target 回退时可单独使用 `--require-explicit-target`。默认模式保持现有 latest-manifest 和 submit-build 行为；`doctor / build` 不消费 manifest，不受显式 target 要求影响。
结构化输出当前覆盖核心命令（`doctor / build / submit / status / download / check / apply / quality-ack / quality-unack / quality-report`）、版本资产/复用命令、revision / keyword / final-review 工作流命令；完整清单以 `capabilities` 的 `machine_output` 标记为准，其它命令继续以各自帮助和落盘 JSON/JSONL 为准。

机器发现使用 `capabilities` 与 `schema <command>`；两者在加载项目配置前直接输出 JSON。`capabilities.commands` 已提供完整命令索引，因此不另设重复的 `commands`。单命令 schema 从当前 argparse action 动态生成，包含参数类型、required、repeatable、choices、默认值和帮助文本，避免文档与实际 parser 漂移。
核心 JSON 命令可用 `--compact` 压缩序列化、用 `--fields status result.check.writeback_gate.decision result.check.quality_gate` 按点路径保留必要字段，或用 `--output-file <path>` 将最终文档原子写入文件并保持 stdout 为空。三者只接受显式 `--output json`；裁剪不影响业务状态和严格退出码，文件结果会在未被投影掉时记录 `artifacts.output_file` 绝对路径。空路径或连续点等非法字段路径会在 workflow 执行前返回 `INVALID_FIELD_PATH` 和退出码 `2`。
输出文件会在 workflow 前进行可写性探测。若创建或原子替换失败，stderr 保留诊断，stdout 回退为未投影的 `OUTPUT_FILE_WRITE_FAILED` envelope；严格模式退出 `5`，兼容模式退出 `1`。必须同时读取 `error.details.workflow_started` 和 `error.details.command_completed`：分别区分 workflow 未启动、已启动但以错误结束、以及已成功完成后仅结果文件落盘失败；后两种状态都应按原命令可能已产生业务副作用处理。
`capabilities / schema` 也支持这三个选项；它们原生输出 JSON，因此无需 `--output json`。


Discovery schema 与核心结果 envelope 当前都使用 `schema_version=1`，但通过顶层 `type`（`capabilities` / `command_schema`）区分用途。

- `gemini_translate_batch.py` 需要显式子命令；不带子命令会打印帮助并退出。
- Batch 产物默认写到 `logs/batch_jobs/<package>/`。
- `doctor` 只检查当前 `game_root` / `tl_subdir`、SDK/launcher、TL 模板和 `old/new` / 剧情块形态，外加只读的 `engine_status`（adapter capabilities/locator schema/最新 project snapshot 兼容性/catalog provenance/latest manifest 写回前置），不调用 Gemini，也不会写回 `.rpy`。
- `probe` 会用同步请求做最小 smoke test；每个被抽样的 request row 必须能对应当前 manifest 中的非空 chunk，否则会在调用 Provider 前拒绝并提示重建 package，避免把过期或损坏的请求误判为成功。
- `check` 是干跑校验，不会修改 `.rpy`；它会把当前 manifest、results、目标 item 形状、TranslationPlan/request 绑定、质量规则配置和 check contract version 写入 `last_check_summary.check_fingerprint`，输出 `writeback_gate` / `quality_gate` / `check_status`（文本模式仍保留 `Safety status` 兼容行），并在包目录写入 `check_failures.jsonl` 与 `quality_findings.jsonl`。
- Batch 的 `quality-ack` / `quality-unack` 更新 manifest 中的 `quality_acknowledged_finding_ids` 并重算 `quality_gate.acknowledged_count` 和 `decision`。确认不写入 `quality_findings.jsonl`，不进入 `check_fingerprint`，也不能解除 blocker。`quality-ack <manifest>` 不带选择参数时列出未确认报警摘要。`--finding <id>` 可重复，或用 `--all` 确认全部 warning。重新 `check` 后，匹配不到新 finding 的旧确认自动失效。有关独立保存的同步确认记录，见[耐久 Sync 报警确认](sync_workflow.md#确认耐久-sync-的质量报警)。
- `quality-report` 读取 manifest 当前指向的 `quality_findings.jsonl`，原子写入自包含 HTML；`--html` 可指定输出路径。HTML 会转义 finding 文本、不加载外部资源，并保留当前 warning 确认状态作为只读快照。
- `apply` 默认要求最近一次 `check` 对应当前 manifest/results，且 `writeback_gate.decision` 必须是 `allow`；未 check、results 变化、manifest item 变化、结构 `warn / block` 或质量规则被配置为 blocker 都会拒绝写回。
- `--force` 只绕过“manifest 已经 apply 过”的重复写回保护，不会绕过 stale check、source snapshot、adapter/version、plan/request/hash 校验或 `block`。
- `apply` 写回前会再次校验当前源文本；如果 apply 阶段发现漂移，会拒绝写回并在包目录写入 `apply_failure_report.json` / `failures.jsonl`。
- P1 的 `apply --export-only <PATH>` 复用同一套 check、写回闸门、源复核、adapter plan 与 `render_writeback_plan`，但只把最终字节确有变化的完整文件复制到导出树；导出根按 manifest 绑定的游戏根与已验证真实源路径计算，不硬编码语言目录。它不会修改游戏文件、进度、RAG、`applied_at`、拆分游标或 latest manifest；同 package 存在未决 P2 journal 或 pending receipt 时会结构化拒绝（`APPLY_EXPORT_RECOVERY_REQUIRED`），不会替 P2 回滚文件或补记状态，也不会创建请求的导出目录。
- 首次 `--export-only` 要求目标目录不存在或为空；重复请求只有在同一导出回执、整棵受管树、源快照和门禁仍匹配时才幂等成功。非空目录、回执/树冲突、路径逃逸/重叠根、符号链接/联接、源漂移、stale check 或非 `allow` 门禁都会拒绝；`--force` 不绕过这些检查。`--export-only` 不支持 Durable Sync、revision 或其它非 translation manifest。
- P2 的 `apply --export-dir <PATH>` 把同一份已验证渲染结果同时提交到工作区实际 TL 源文件和导出树：workspace 文件、export payload 与 `apply_export_record.json` 共用一个 `apply_export` journal；全部文件提交后才幂等推进 progress、RAG、latest（条件推进）、manifest 与 receipt。跨磁盘集合不声称瞬时全局原子性，目标是失败可恢复、状态可解释：`prepared` journal 会进入可重放的 `rolling_back` / `rolled_back` 回滚阶段；`committed` journal 与 pending receipt 会在下次 apply 时补记状态；事务外修改会让 recovery fail closed，绝不覆盖。
- P2 导出收据记录 request/文件摘要、workspace 摘要、`apply_identity`、`latest_previous_value` / `latest_target` 与 pending/complete 阶段。重复运行同一 `apply_identity` + 导出根时，所有幂等成功出口都会复核 receipt、workspace target 父路径身份（symlink/junction/reparse）、受管 export 树与 workspace 字节；删/改/增输出或路径身份改变返回 `APPLY_EXPORT_OUTPUT_CHANGED`，不复用旧成功摘要。RAG 步骤返回 error、store 不可用或当前配置关闭 RAG 时，文件保持已提交，但 receipt/manifest 的 `pending_steps=["rag"]` 是权威待办，保持 `APPLY_EXPORT_STATE_PENDING` / `rag_status=blocked_disabled|blocked_no_jobs|error`；配置关闭不会把待办抹成 complete，也没有静默 waive 路径，重新可执行后成功才 complete。latest 游标的所有物理写入口（CLI、`save_manifest(update_latest=True)`、GUI `ProjectState.remember_latest_manifest_path`）都走 `atomic_io` 共享锁服务并对同一 `<latest>.lock` 做读-比较-写；只有当前值仍等于 receipt 记录的前值时才推进，已被其它合法操作推进时保留新值并记录 `retained_newer` 诊断，不回退。latest 锁不做任何自动 stale 抢占：即使 owner PID 可证明已死或记录损坏，也等待到 timeout 并结构化失败；遗弃锁只能人工确认无 writer 后删除。generic `config_store` / `sync_run_store` / usage ledger 锁已改用 kernel 级进程锁（POSIX `flock` / Windows `LockFile`，见 #474）：进程死亡由操作系统自动释放，不再有按年龄抢占或 read-then-unlink 竞态；锁文件释放后保留，不得删除正在使用的锁文件，旧版与新版 writer 不得混跑。pending_steps 在 receipt/manifest 的并集是权威：任一侧 complete 都不能抹除；receipt 写失败时 `last_error` 为 best-effort，CLI 报 `receipt_updated=false` 并保持 pending。
- 机器 envelope 会在 `result.apply` 中区分 `mode=export-only` 的 `status=exported / no-op`，以及 `mode=apply-export` 的 `status=applied_and_exported / no-op`；并给出 `export_root`、`record_path`、`exported_files`、`applied_files`、`actual_applied_files`、`applied_lines`、`recovery_state`、`pending_steps`、`latest_cursor` 与 `state_advancement_status`。失败或待恢复使用稳定的 `EXPORT_ONLY_*` / `APPLY_EXPORT_*` 错误码（含 `APPLY_EXPORT_OUTPUT_CHANGED`、`APPLY_EXPORT_STATE_PENDING`、`APPLY_EXPORT_RECOVERY_REQUIRED`），错误详情包含 `journal_path`、`record_path`、`export_root`、`pending_steps` 与 `recovery_state`。
- 当 `rag.enabled=true` 时，`split` 更接近“静态快照拆包”，不是动态波次式 RAG 工作流；后续包的回灌结果不会自动回流到已经 split 完的旧包。

`translator_config.example.json` 的 `batch.quality_gate` 控制机械质量检查：`rules` 可把每条规则设为 `warning` / `blocker` / `off`，`garbled_phrases` 是已知错乱词黑名单。拉丁词有三个可选列表，作用如下：

| 配置字段 | 豁免的规则 |
| --- | --- |
| `language_allowed_latin_tokens` | 英文残留 `suspicious_english_residue`、英文后缀 `english_suffix_adjacent`、说话人标签 `speaker_label_untranslated` |
| `typography_exempt_latin_tokens` | 中英文间距 `cjk_latin_spacing` |
| 旧 `allowed_latin_tokens` | 上述全部四条规则，保留内建默认词表与旧项目的全局语义 |

每条规则取旧列表与本作用域列表的并集，没有覆盖优先级。匹配不区分大小写；新列表去首尾空白并按大小写无关去重，只接受字符串元素。新字段缺失时保留缺失，显式空列表或非法类型视为空增量；旧字段仍按既有规则处理：非列表视为空增量，列表元素转为非空文本、按原样精确去重，再与内建默认词合并，空列表不移除默认词。旧 manifest 的冻结策略不会因缺少新字段而补空列表，旧摘要保持一致；GUI 读取缺失策略时也不会自动保存空新字段。新任务显式配置的新字段会进入 manifest 冻结策略、策略摘要和 `check_fingerprint`；修改后必须重新 `check`，旧检查会变 stale。每条 finding 记录稳定 `reason_code`、severity / disposition、item ID、文件与行号、原文/译文和证据，GUI 与 CLI 都只把 `disposition=blocker` 计入写回阻断。

例如原文 `My name is Alice.`、译文 `我叫Alice。`，显式将 `suspicious_english_residue` 设为 `warning`：只在 `language_allowed_latin_tokens` 加 `Alice`，仍报告中英文间距；只在 `typography_exempt_latin_tokens` 加 `Alice`，仍报告英文残留。GUI 高级设置的「质量检查策略（JSON）」编辑同一 `batch.quality_gate` 对象。

真实项目校准后，`suspicious_english_residue` 与 `english_suffix_adjacent` 因专名误报
较高而默认 `off`，需要时可按项目显式设为 `warning` / `blocker`；
`cjk_latin_spacing` 等其余首版规则继续默认 `warning`。不要仅为压低英文专名噪声
就把称谓或专名加入全局 `allowed_latin_tokens`，因为该白名单也会屏蔽相同 token 的
间距与词缀检查；按需求选用上述独立作用域。聚合证据见
[真实项目机械质量校准基线](plans/quality_calibration_baseline.md)。

### 提交前估算与异常恢复

`build` 会把当前定价配置下的估算写入 manifest；提交前也可显式复算并查看 token / 成本上限：

```powershell
python gemini_translate_batch.py estimate-cost logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py submit logs/batch_jobs/<package>/manifest.json --max-cost <上限>
```

`estimate-cost` 是估算，不是供应商最终账单；实际 usage 与可用成本应在下载后查看 [模型用量账本](model_usage_ledger.md)。`submit --max-cost` 在估算最大成本超过显式上限时拒绝提交。

提交进程若在“远端 job 已创建、manifest 尚未记入 job”之间中断，再次提交会检测 journal 并阻止可能的重复 job。按提示先恢复：

```powershell
python gemini_translate_batch.py recover-submit logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py status logs/batch_jobs/<package>/manifest.json
```

默认恢复会先验证远端 job，再把 journal 中已创建的 job 写回 manifest。只有已经独立核实远端状态、且明确接受跳过验证风险时才使用 `recover-submit --no-verify`。如果 journal 只记录到上传完成而尚未创建 job，则使用 `submit <manifest> --resume` 继续；`submit --force` 会开始新的提交尝试，不能作为不确定状态下的默认恢复手段。

## 实际模型用量

Batch 下载、同步关键词/订正、普通同步翻译、repair、probe、A/B 与项目分析会把 provider 返回的实际 usage metadata 汇总到当前项目的本地账本。该旁路统计不改变 Batch 状态，也不放宽 `check -> apply` 写回门禁。

```powershell
python gemini_translate_batch.py usage-import logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py usage-report
python gemini_translate_batch.py usage-report --provider gemini --group-by task,stage,model --json
```

- `usage-import` 只读取已下载结果，可重复执行；不会联网或重新调用模型。
- retry / split 使用 provider response identity 和结果 fingerprint 幂等去重；合并 retry 后会展开原始结果 lineage，不把本地合成行算作新调用。
- token 或 cost 未返回时保持未知，不会显示成 0；估算成本与 provider 报告的实际成本分列。
- 账本按 `game_root` 隔离，默认写到 `<game_root>/translation_usage/usage_ledger.json`。

完整字段、过滤器、成本与隐私语义见 [实际模型用量账本](model_usage_ledger.md)。

## Ren’Py 同步修补恢复

`repair <REPORT.jsonl>` 会在派发前输出运行目录，并逐条保存响应和用量。进程中断后，沿用原报告及原有范围、分组和模型参数，追加 `--resume <RUN_DIR>`。下面的命令适用于原运行使用默认参数的情况。

```powershell
python gemini_translate_batch.py repair "<REPORT.jsonl>" --resume "<RUN_DIR>"
```

已保存的响应会在本地重新校验，账本按原运行去重。若上次有已派发但未保存响应的请求，恢复在发起新请求前停止。接受可能重复计费后才追加 `--retry-unknown`。报告、请求身份或目标文件变化时，恢复会拒绝继续。

同步修补沿用原有翻译校验与独立写回入口。存在结果未知的请求时，暂缓本轮写回。发布时翻译文件与结果报表使用同一事务。续跑会先核对当前项目和目标目录，再根据本地事务记录回滚尚未提交的写回。原报告缺失或模型配置无效时，仍可完成回滚。继续生成或写回需要通过原报告和模型配置核验。修补后重新运行 Batch 检查，以更新写回判定。

## 订正流程

订正模式扫描已有 `old/new` / TL 注释译文，先生成预览，显式 apply 后才写回当前译文行：

```bash
python gemini_translate_batch.py build-revisions
python gemini_translate_batch.py submit logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py status logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py download logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py preview-revisions logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py apply-revisions logs/batch_jobs/<package>/manifest.json
```

同步订正模式不走 Batch API；默认只写预览报告，传 `--apply` 才写回：

```bash
python gemini_translate_batch.py sync-revisions --limit 3
python gemini_translate_batch.py sync-revisions --resume <MANIFEST>
python gemini_translate_batch.py sync-revisions --apply
```

Ren’Py 同步订正在日志所示任务目录下保存请求和检查点。每个服务响应及用量在业务校验前保存，续跑使用原 manifest 中的项目、源文件快照、请求、上下文和模型路由。已保存的响应会直接重放，结果和预览丢失后也可从检查点重新生成。首轮响应全部保存后，进度统计仍与订正合同的完整率分开。

如果进程停止时已有请求发出，但尚无已保存的响应，默认停止续跑。确认可能重复计费后，可以显式追加 `--retry-unknown`。已保存的无效响应仍可重放以重建诊断。如需重新请求已返回的块，请新建任务。旧任务没有这套检查点，源文件变化后也需要新建任务。`--resume` 只生成预览，确认后使用 `apply-revisions <MANIFEST>` 写回。

`build-revisions` 会复用 include 过滤、glossary、macro setting、可选 RAG / Story Memory，把已有原文和当前译文送入 Batch。构建时作业模型取冻结的 revision 阶段路由（未配置 `model_routing` 时继承旧 Batch 入口），`--profile` 与阶段路由覆盖会写入 manifest 与请求生成配置。`preview-revisions` 导出 `revision_preview.jsonl` 和 `revision_preview.md`，并对将被写回的修订结果运行共享机械质量规则，生成包目录下的 `quality_findings.jsonl`；合同绑定写回 manifest：结果文件 SHA-256、manifest / 项目身份指纹、涉及源文件的快照指纹、质量 finding 路径与哈希、质量策略/规则版本、preview schema 版本与生成时间。`apply-revisions` 必须找到有效且匹配的 preview 才允许写回，写回前还会在最终候选上重新运行质量规则；质量 warning 不阻止订正写回，配置为 blocker 的规则按 revision 自己的写回门禁拒绝写回。`--force` 只能绕过「已写回」守卫，不能绕过 preview 缺失、结果被替换、项目变化、源文件快照变化、质量规则/策略变化或 blocker。

`apply-revisions` 的终态写在 manifest 的 `revision_apply_state`，固定区分：

- `applied`：全部可写回项已成功写回；
- `no_op`：有效 preview 没有需要修改的内容（不写 `revision_applied_at`）；
- `blocked`：没有发生写回且存在阻断（preview 缺失/过期、适配器写回计划不安全，或全部条目被跳过/源不匹配/校验失败，不写 `revision_applied_at`）；
- `partial`：部分写回、部分跳过/失败（仅真实写回的行计入 applied）。

`build-revisions` 与 `preview-revisions` 支持 `--output json`（`preview-revisions` 的 envelope `status` 复用 `ready / ready_with_warnings / blocked` 门禁结论，`result` 含 `writeback_gate`、`quality_gate` 与 preview 摘要，`artifacts` 给出 preview JSONL/Markdown 与 quality findings 路径）；参数与状态语义见 [Agent / CLI 快速开始](quickstart_agent.md)。`sync-revisions` 只预览时沿用同一 envelope，并在 `result.sync_summary` 提供 `resumed_request_count`（续跑开始前已有首轮响应的分块数）、`checkpointed_request_count`（当前已有首轮响应的分块数）和 `reused_response_count`（本轮重放的响应数，含定点重试）。`--apply` 时沿用 `apply-revisions` 的结果形状。无源条目时返回 `status=no_work`、`reason=no_source_items`。同步任务的 `result.manifest_path` 来自本次任务，Batch 的 latest manifest 指针独立维护。

`revision_applied_at` 只在 `applied` / `partial` 时写入；`no_op` / `blocked` 不会把 final-review finding 错误标记为已应用。

重新运行 `preview-revisions` 会清空旧的 apply 终态（blocked/no_op/partial）并重新打开写回闸门；若此前已真实写回过，旧写回记录会移到 `revision_apply_history`，`revision_applied_at` 不再拦截新的 preview/apply 流程。

阻断的退出语义：preview 校验类阻断（preview 缺失、结果/项目/源快照变化）与 `adapter_writeback_block` 以非零退出码结束；有效 preview 下全部条目被跳过/源不匹配/校验失败时的 `blocked` 以零退出码结束，但 machine envelope 的 `status=blocked` 且 manifest 写有 `revision_apply_blocked_reason`。依赖退出码的自动化应解析 `revision_apply_state` / `status`，不要仅凭零退出码判定写回成功。

普通 translation manifest 的 `check/apply` 使用 `writeback_gate` 强制闸门；revision 预览/写回使用同一 `quality_findings.jsonl` 与 `quality_gate` 数据模型，warning 默认不阻断写回，`disposition=blocker` 才进入 revision 写回门禁。订正写回仍走 `preview-revisions -> apply-revisions` 的独立快照校验。

`sync-revisions` 复用订正 prompt、schema、RAG / Story Memory 注入、预览报告和写回前源快照校验；默认只预览，传 `--apply` 才调用 `apply-revisions` 写回。

## 最终审校（report-only → 人工选择 → 订正预览）

最终审校先以**独立 campaign** 批量发现问题，默认 **report-only**：不调用 autofix，也不直接写 `.rpy`。只有用户明确选择的 findings 才会转成普通 revision manifest，并强制走 `preview-revisions → apply-revisions`；模型不能声称问题已经修复或写回。

最终审校的模型与执行方式取冻结的 `final_review` 阶段路由：campaign manifest 记录 `execution_strategy`（`gemini_batch` / `sync`）与 `model_routing` 快照；无 `model_routing` 的旧 campaign 回退到 manifest 记录的模型并按 `gemini_batch` 处理。v1 配置必须显式把 `routes.final_review.strategy` 配为 `sync` 才会切换执行方式；未显式配置时保持/要求 legacy `gemini_batch`，不会跟随 `defaults.execution_strategy` 静默切换。旧配置迁移仍生成 `gemini_batch`。

```bash
# 构建 campaign：完成度闸门 + 冻结上下文 digest + review units + requests.jsonl
python gemini_translate_batch.py final-review-build
python gemini_translate_batch.py submit logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py status logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py download logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py final-review-ingest-results logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py final-review-status logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py final-review-export logs/batch_jobs/<package>/manifest.json

# 续跑：跳过 digest 未变的 done unit；--force 全部重审
python gemini_translate_batch.py final-review-resume logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py submit logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py status logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py download logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py final-review-ingest-results logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py final-review-status logs/batch_jobs/<package>/manifest.json
# 需要全部重审时，把第一条 resume 改为：final-review-resume <manifest> --force

# Sync 最终审校：build 后逐 unit 同步执行；重复运行按 digest 续跑
python gemini_translate_batch.py final-review-build
python gemini_translate_batch.py final-review-run-sync logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py final-review-status logs/batch_jobs/<package>/manifest.json
# --force 全部重审；--limit N / --dry-run 便于分步执行

# 将明确选择的问题转换为订正候选并立即生成预览（--finding-id 可重复）
python gemini_translate_batch.py final-review-create-revisions logs/batch_jobs/<package>/manifest.json --finding-id <finding-id>
# 确认预览后，仍使用现有安全写回入口
python gemini_translate_batch.py apply-revisions logs/batch_jobs/<revision-package>/manifest.json
```

通用 `status` 必须轮询到远端 job 成功后才能 `download`；pending/running 不是失败，也不能跳过轮询直接下载。`final-review-status` 查看的是 campaign 内 review unit / finding 生命周期，不能替代远端 job 的通用 `status`。`final-review-resume` 若报告 `Units to run: 0`，说明当前 digest 已是最新，不应再次 submit；若有待跑 unit，则必须完整执行 `submit -> status -> download -> final-review-ingest-results`，不能复用 resume 前的 `results.jsonl`。sync campaign 不使用 `submit / status / download`：`final-review-run-sync` 自己逐 unit 执行并落盘；`final-review-resume` 与 `final-review-ingest-results` 遇到 sync package 返回 `FINAL_REVIEW_USE_RUN_SYNC`，续跑统一再次运行 `final-review-run-sync`（`--force` 全部重审）。

全部七个 `final-review-*` 命令都支持 `--output json` 版本化 envelope：`final-review-status` / `final-review-ingest-results` 的 `status` 是 campaign 聚合状态（`pending / running / done / failed / stale`，严格模式下 `failed` 退出 `4`、`stale` 退出 `3`）；`final-review-resume` 用 `rebuilt / no_work` 区分是否需要重新 submit；`final-review-run-sync` 用 `completed / failed / no_work / dry_run` 返回 `run_count / skip_count / deferred_count / done_delta / failed_delta / planned_unit_ids / attempted_unit_ids / campaign_status`（`planned_unit_ids` 为全量待跑、`to_run_unit_ids` 为 limit 后计划执行、`attempted_unit_ids` 为实际发起；`run_count` 是真正发起过的 unit 数；存在失败 unit 时 `failed`，严格模式退出 `4`），系统性失败返回 `FINAL_REVIEW_SYNC_ABORTED`；`final-review-create-revisions` 的 envelope 与 `preview-revisions` 相同。`final-review-status --json` 的裸 JSON 输出仅为兼容保留，自动化请使用 `--output json`。参数细节见 [Agent / CLI 快速开始](quickstart_agent.md)。

同步审校将单元的本地响应和用量保存后，再校验并发布问题报告。中断后，用同一任务包再次运行
`final-review-run-sync`。它会先恢复已保存的响应，再规划后续请求。输入仍匹配且恢复成功的
单元会被跳过，`run_count` 只统计本次实际发起的请求。待恢复期间，状态、导出和订正候选
入口会提示先恢复报告。派发后未保存响应就中断时，普通续跑会停止。
`REVIEW_OUTCOME_UNKNOWN` 的 `error.details.confirmation_token` 只匹配该次派发。
核对可能重复计费的风险后，在原命令追加 `--retry-unknown <CONFIRMATION_TOKEN>`，仅重试该单元。
不能与 `--force` 或 `--dry-run` 合用。重试再次中断需重新取得令牌。若 `deferred_count` 非零，
去掉确认参数后继续。确认过期或请求已变化会返回 `REVIEW_RECOVERY_REFUSED`。

### 启动闸门

- 范围内必须有可审校的已译条目（原文 + 当前译文）。
- 默认 `batch.final_review.require_zero_pending=true`：范围内若仍有未完成翻译，`final-review-build` **拒绝启动**并打印可操作原因（pending 条数、示例文件）。
- 可用 CLI `--allow-pending` 显式覆盖（不推荐；结果可能不完整）。
- 可用现有 include 过滤缩小审校范围。

### 快照与 digest

构建时冻结并哈希：

- 当前译文集合（identity + source + current_translation）
- glossary / macro setting（启用内容）
- 可选 Story Memory / Source Index（仅当启用）
- 可选已启用且可注入的 published Project Analysis fingerprint（无 PA 时允许仅靠其它上下文运行）

每个 review unit 保存 `input_digest`（本 unit 的 `items_digest` + **共享** `context_digest` + model + prompt schema）。`context_digest` 只绑定 glossary / macro / Story Memory / Source Index / 可注入 PA brief 等共享上下文；**不**把全项目 `translations_digest` 塞进 unit，因此改 A 文件不会让 B 文件的已完成 unit 变 stale。全量译文审计摘要仍记在 campaign 级 `snapshot_digest`。构建时会把可注入的简要上下文冻结到 `snapshot.prompt_context`（宏设定 / PA brief / glossary 词条），并写入每条 request 的 user prompt。

以下 resume / ingest 语义仅适用于 `gemini_batch` campaign。`final-review-resume` 会**重新采集 live 共享上下文**（而非只读冻结 snapshot）来判断 skip / stale，只为 pending / stale / failed 重建 `requests.jsonl`；`--force` 才重审全部。有待跑 unit 时会清空 `job_name` / 下载字段，并把旧 `results.jsonl` 改名为 `results.jsonl.pre_resume_*`，避免 `download` 短路复用上一轮结果。`final-review-ingest-results` 在归一化前按 response schema 校验每个 finding：成功（含合法空 findings）→ `done`，并在成功时写回本次 live `input_digest`；JSON 语法、缺 `findings`、字段/枚举/未知 item 或精确重复 finding → `failed`（**不会**记成「零问题 done」）。resume 之后若尚未重新 download，默认**拒绝**用 resume 前的 `results.jsonl`（可用 `--result` 或 `--allow-stale-results` 显式覆盖）。

失败 unit 的 `error` 保留人类可读 detail，并以稳定分类开头：`failed_to_parse_model_json`（JSON 语法 / root 容器）、`missing_findings`（缺 findings 数组）、`schema`（root/finding 形状、必填字段、类型、枚举或未知 item 引用）、`duplicate_item`（同一 item 的同一规范化 finding 完全重复）。detail 只包含 finding 索引、字段名和本地 item 身份，不回显 provider 原文；`final-review-status` 的 `failure_reason_counts` 与 `final-review-ingest-results` 的 `summary.reason_counts`（以及 GUI 状态行）展示同一分类。旧软别名继续兼容：根 `issues`，finding 的 `id` / `identity_v2`、`type`、`detail`、`suggestion`（规范字段优先）；合法空 findings 成功。completion receipt（`complete` / `reviewed_item_count`）仍不是强制合同，未知额外字段按前向兼容忽略；本阶段也不启用宽松 JSON repair。fixture 对比、候选稳定码、unit 级 targeted resume 合约和 receipt 暂缓结论见 [Final Review 结果失败分类 fixture spike](archive/final_review_result_failure_spike.md)。

### 产物布局

```text
logs/batch_jobs/<ts>_<project>_final_review/
  manifest.json          # mode=final_review, report_only=true
  snapshot.json          # context_digest + snapshot_digest + prompt_context + 各层摘要
  review_units.jsonl     # unit 状态 / input_digest / items
  requests.jsonl         # Batch 请求（build / resume 写入）
  results.jsonl          # download 后的模型结果（resume 会作废上一份）
  findings.jsonl         # 审校发现（执行后填充；build 时为空）
  quality_findings.jsonl # 映射到公共 quality finding schema 的派生视图（GUI 复用同一数据模型）
  report.md              # 人类可读报告
```

`findings.jsonl` 是最终审校的语义事实源，保留 `finding_type` / LLM 证据 / 建议译文等字段；`quality_findings.jsonl` 只是把语义 finding 适配到公共 quality finding schema（`quality.llm.*` reason code、severity / disposition / 定位字段），不把文学性结论伪装成确定性机械规则。

### 选择、状态与 GUI

- 不自动修改 `.rpy`，无模型直接声称 `fixed` / `applied`。
- 不把回译抽检当作写回安全闸门。
- 同一译文上的多个 finding 若给出冲突建议，转换会拒绝，要求用户只保留一种建议。
- 转换时重新校验 campaign 完成状态、review unit digest、项目 identity、原文和当前译文；任一已变化就拒绝并要求先续跑最终审校。
- finding 状态只由真实生命周期推进：成功建包为 `candidate`，成功预览为 `previewed`，实际写入该 identity 后才是 `applied`。被二次校验跳过的条目不会误标已写回。
- GUI 位于「订正」页面的「终审」子模式，复用统一的开始 / 继续 / 停止、云端状态和写回交互。报告完成后用“选择问题并生成预览”表格人工勾选，不占用「上下文库」。

最终审校生成的 revision manifest 带有来源 campaign、snapshot digest 和 finding digest；后续预览 / 写回会验证这些 provenance，防止把被编辑或属于其他项目的报告状态写回。

相关配置见 `translator_config.example.json` 的 `batch.final_review`。

## 润色语料导出

`export-revision-corpus` 是只读导出命令（#318 P1 / #320）：把当前项目中全部
revision old/new 对照导出为 JSONL、Markdown 和 manifest，供人工线性通读或
Agent 分批起草润色提案：

```bash
python gemini_translate_batch.py export-revision-corpus
python gemini_translate_batch.py export-revision-corpus --output-dir C:/tmp/corpus
python gemini_translate_batch.py export-revision-corpus --output json
```

- 默认写入 `logs/batch_jobs/<timestamp>_<project>_revision_corpus/`；
  `--output-dir` 可指定其他目录。
- 导出范围与当前配置一致：应用 `include_files` / `include_prefixes` 过滤后
  的 TL 文件；不是无条件导出项目内全部 revision 对。
- 产物：`revision_corpus.jsonl`（权威结构化合同）、`revision_corpus.md`
  （线性通读报告）、`revision_corpus_manifest.json`（项目身份、scanner/schema、
  源快照 digest、范围计数）。
- 每个 item 携带 schema version、`identity_v2` occurrence、文件相对路径、
  locator（行号 / 起止 / ordinal）、speaker（可得时）、原文、现译和
  old/new 快照 digest；重复原文保留不同 occurrence，不按文本去重。
- 文件与 item 顺序跨运行稳定（文件按相对路径排序，item 保持文件内顺序）；
  相同输入、adapter 和配置产生相同 item 集合与 digest。
- 导出前后会重算 TL 文件 digest，扫描期间源文件变化会在 manifest 中标记
  `source_changed_during_scan`，而不是静默混入。
- 只读：不修改 `.rpy`、manifest、glossary 或 RAG；机器输出可用
  `--output json`（envelope 含三个产物路径与 item/file 计数）。

### 导入人工 / Agent 润色提案

权威输入必须是结构化 JSONL；自由格式 Markdown 只能作为伴生审阅报告。导入会把
通过校验的提案转换成标准 `mode=revision` 本地候选包，并立即运行
`preview-revisions`，自身绝不修改 `.rpy`：

GUI 使用显式 staged-selection 两步合同，不把勾选状态藏在界面内：

```powershell
python gemini_translate_batch.py import-revision-proposals C:/review/proposals.jsonl `
  --corpus-manifest C:/review/revision_corpus_manifest.json `
  --stage --output json --strict-exit-codes --non-interactive
python gemini_translate_batch.py confirm-revision-proposals `
  C:/jobs/<stage>/staged_selection.json `
  --selection-file C:/jobs/<stage>/revision_proposal_selection.json `
  --output json --strict-exit-codes --non-interactive
```

`--stage` 只读取并冻结候选，不生成 revision preview；它会写出版本化的
`staged_selection.json`，其中包含每行的 `identity_v2`、原文/现译/建议、reason、
文件、`valid/selectable`、`status`（`valid`、`no_op`、`invalid`、`stale`、
`conflict`）、诊断、初始 `selected` hint、proposal/corpus/source digest、规范化的
`project_identity.game_root/tl_dir` 和 operation identity。重复原文依靠 occurrence identity
区分，重复提案 identity 会把相关候选标为 conflict。`session_status=stale` 只表示项目、
语料或源快照等全局边界失效；单行 stale 保留在候选状态中，不会阻止仍有效的其他候选。
其中 `tl_dir` 若为相对路径，会按同一 `game_root` 解析后再规范化；CLI 的
`legacy.BASE_DIR/TL_DIR`、GUI 的 runtime config 以及 proposal validator 因而得到相同
的 canonical project identity，项目切换仍会使两端的旧 session stale。
GUI 的筛选与“当前筛选中全选有效/清空选择”只产生一个共享核心可读的
`revision_proposal_selection.json`；只有其中 `confirmed=true` 且 identity 集合仍属于
有效候选时，`confirm-revision-proposals` 才会重新校验当前项目并调用现有
`preview-revisions` 合同。项目切换、提案/语料重新导入、任一源文件变化或 digest
变化都会使 staged session stale；invalid/stale/conflict/no-op 永远不能进入写回选择。

旧的直接 CLI 导入（`selected=true` 作为一次明确的文件内选择）仍保持兼容：

```powershell
python gemini_translate_batch.py import-revision-proposals C:/review/proposals.jsonl
python gemini_translate_batch.py import-revision-proposals C:/review/proposals.jsonl `
  --corpus-manifest C:/review/revision_corpus_manifest.json `
  --output json --strict-exit-codes --non-interactive
```

每行 proposal schema v1 至少包含：

```json
{
  "schema_version": 1,
  "occurrence_id": "identity-v2-value",
  "identity_v2": "identity-v2-value",
  "file_rel_path": "chapter01/revisions.rpy",
  "source": "原文",
  "current_translation": "当前译文",
  "proposed_translation": "建议译文",
  "reason": "修改理由",
  "selected": true,
  "disposition": "accepted",
  "producer": {"type": "human", "tool": "optional", "model": "optional"},
  "project_identity": {"tl_dir": "C:/game/tl/schinese"},
  "snapshot_digest": "该条 source/current_translation 的导出摘要",
  "corpus_snapshot_digest": "revision_corpus_manifest.json 的 source.snapshot_digest"
}
```

`source`、`current_translation`、`proposed_translation` 和 `reason` 必须是字符串；
`snapshot_digest` 与 `item_snapshot_digest` 只填一个，或同时填写且必须一致。
`producer.type` 只接受 `human` / `agent`。若 proposal 同目录存在
`revision_corpus_manifest.json`，可省略逐行 `project_identity` 和
`corpus_snapshot_digest`；也可用 `--corpus-manifest` 显式指定，此时 manifest 的
`source.snapshot_digest` 必须是非空字符串。没有配套 manifest
时，每条选中提案必须携带与当前项目匹配的 `project_identity.tl_dir`。未知/重复/冲突
identity、项目或语料快照 stale、
source/current translation 变化、空建议、Ren'Py 标签/变量破坏、adapter 校验失败或
不安全写回计划都不会获得写回资格。

状态固定区分 `staged`、`imported`（内部导入阶段）、`previewed`、`no_op`、
`partial`、`blocked`、`stale`。机器 envelope 同时返回稳定 `status`、结构化候选/计数、
diagnostics、artifacts 和 `suggested_action`；严格退出码下 `partial` 为“需处理”，
`blocked/stale` 为“阻断”。
只有 `previewed/no_op` manifest 能进入 `apply-revisions`，`--force` 不能绕过此闸门，
也不能绕过 preview/result hash、项目身份、源快照或 adapter writeback 校验。
确认失败或 stale 的结果写入独立的 `selection_confirmation_report.json/.md`，不会覆盖
原始 staged-selection 审计报告。报告写入新的 batch package/output 目录，并在
machine envelope 的 artifacts 中返回该目录和报告路径；即使 stage/selection 是复制到
只读位置的输入，也不会向输入目录写文件。

## 项目版本快照与只读 reconciliation

本节对应 `#265` P3 / `#330` 与 P4 / `#354`，增加六个不调用模型、不要求
API Key 的高级命令：

```bash
python gemini_translate_batch.py export-project-snapshot --version-id 1.4.0
python gemini_translate_batch.py reconcile-project-snapshots \
  C:/snapshots/1.3.0/project_snapshot.json \
  C:/snapshots/1.4.0/project_snapshot.json
python gemini_translate_batch.py build-translation-records \
  C:/snapshots/1.3.0/project_snapshot.json C:/batch/base/manifest.json
python gemini_translate_batch.py build-reuse-candidates \
  C:/snapshots/1.3.0/project_snapshot.json \
  C:/snapshots/1.4.0/project_snapshot.json \
  C:/reconciliations/run/reconciliation_report.json \
  C:/records/1.3.0/translation_records.json
python gemini_translate_batch.py import-reuse-decisions \
  C:/reuse/run/reuse_report.json C:/reuse/decisions.jsonl
python gemini_translate_batch.py export-reuse-results \
  C:/reuse/decided/reuse_report.json C:/batch/target/manifest.json
```

- `export-project-snapshot` 复用当前 Ren'Py adapter 的 discovery / inventory /
  coverage / occurrence 结果，输出 `project_snapshot.json` 与
  `unit_occurrences.jsonl`；默认目录为 `logs/project_snapshots/`。
- 快照只保存原文 occurrence、opaque locator、speaker、上下文及 coverage/review
  dependency digest，不保存当前译文；可用 `--coverage-review` 导入并校验已有核对记录。
- `reconcile-project-snapshots` 只读取两个保存的 artifact，输出
  `reconciliation_report.json` 与 `reconciliation_items.jsonl`；默认目录为
  `logs/project_reconciliations/`。
- 匹配报告区分 confirmed lineage、locator/content exact、移动、上下文高置信、
  原文小改、新增、删除与歧义；每个未决目标会以 `ambiguous_target` 独立列出，并用
  共享 ambiguity group ID 连接对应的候选组，候选摘要截断时也不会丢失目标；歧义
  不会自动确认，也没有写回入口。
- 两个命令都支持 `--output json` 及通用机器输出裁剪参数。完整 schema、digest、
  stale 与 P4/P6 边界见 [Engine Adapter 与覆盖审计](engine_adapter.md#p3-项目版本快照)。
- P4 的四个复用命令在 P3 产物之上实现「译文记录 → 复用候选 → 人工决策 →
  结果导出」；`export-reuse-results` 只写 Batch 包内的结果 JSONL，之后仍必须
  `check` → `apply`。细节见
  [P4 译文复用候选与人工确认](engine_adapter.md#p4-译文复用候选与人工确认)。
- 已在两部私有 Ren'Py 项目副本上跑通上述离线命令与写回闸门（含
  `apply --force` 不能绕过 `deny`）；实测摘要见
  [真实项目门禁实测](engine_adapter.md#真实项目门禁实测)。不把历史
  Batch 包套到已经漂移的源树上冻结译文记录。

### Coverage 状态与 review 导入（#424 P6）

```bash
python gemini_translate_batch.py coverage-status --output json
python gemini_translate_batch.py coverage-review-import --file review.json --dry-run
```

`coverage-status` 只读展示 coverage 分类、gate 与未解决候选 locator；
`coverage-review-import` 校验后把 review 安装到
`<game_root>/translation_context/coverage_review.json`，供 Project Analysis 发布、
Final Review readiness 与 doctor 使用。

## 关键词提取流程

关键词提取模式只生成候选报告，不写回 `.rpy` / `glossary.json` / `story_graph.json`：

```bash
python gemini_translate_batch.py build-keywords
python gemini_translate_batch.py submit logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py status logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py download logs/batch_jobs/<package>/manifest.json
python gemini_translate_batch.py export-keywords logs/batch_jobs/<package>/manifest.json
```

同步关键词提取模式不走 Batch API，直接生成候选报告：

```bash
python gemini_translate_batch.py sync-keywords --limit 3
python gemini_translate_batch.py sync-keywords --resume <MANIFEST>
```

`build-keywords` 会复用 include 过滤和 Batch manifest，默认不运行 prepare，按较大 chunk 扫描 TL 文本并要求模型输出 `candidates`、`chunk_summary`、`summary_evidence_item_ids`。构建时作业模型取冻结的 keyword 阶段路由（未配置 `model_routing` 时继承旧 Batch 入口），`--profile` 与阶段路由覆盖会写入 manifest 与请求生成配置。候选项里包含 `source`、`suggested_target`、`category`、`confidence`、`evidence`、`source_item_ids`。如果确实要先刷新 TL 模板，可显式传 `--prepare`。

`export-keywords` 会导出去重后的 `keyword_candidates.jsonl` / `keyword_candidates.md`，隔离待复核项到 `keyword_candidates_review.jsonl` / `keyword_candidates_review.md`（纯文件路径、混入定位信息或无法在引用原文中匹配的候选禁止直接进入词表），并额外导出 chunk 级剧情概要 `keyword_chunk_summaries.jsonl` / `keyword_chunk_summaries.md`。对已保存的 Ren'Py 或 RPG Maker MV 旧/新关键词包可使用只读命令 `review-keywords <manifest> [--output-dir <dir>]` 进行离线复核，零模型调用，不会改动旧检查点、原始 manifest、结果或词表；`--output-dir` 必须独立于原任务包与 MV `source_root` 且不覆盖既有同名报告。报告会标出缺失 chunk row 或无法精确定位的候选 / 概要来源，并从现有 revision corpus 扫描投影中附上术语的首次历史 occurrence、文件/行号、现译和冲突原因。该历史证据只做人工作提示；大小写/复数变体、Ren'Py 插值、多个不同现译、保留不译（原文=译文）、无证据和无法对齐的项目不会被自动锁入 glossary。中文译法只有与整句历史现译完全相等时才作为安全对齐，中文子串命中仍需人工确认。

`sync-keywords` 复用关键词 prompt、schema、候选去重、chunk 概要和 JSONL / Markdown 导出逻辑，适合小范围即时跑报告。

同步关键词在包内 `keyword_checkpoint/` 原子保存每个服务响应，然后校验候选与概要；
最终仍按原请求顺序导出完整 canonical `results.jsonl` 与四份报告。停止后用 `--resume <MANIFEST>`
读取同一冻结包，先恢复有效结果，只把缺失、失败和不完整块放进本轮队列；有效结果不重新请求或校验。
CLI 输出 `Sync keyword queue: total=...; reused=...; pending=...; failed=...; incomplete=...`，
并在待补块保存后输出 `Sync keyword progress: N/M pending blocks processed.`，其中 M 只统计本轮待补块。
已保存记录总数单独输出，可能包含失败记录。每次显式续跑允许不完整块新增一轮修复
（初次请求加至多一次定点重试），保留旧响应；中断后复用未完成修复轮次已保存的响应。
请求发出后中断且没有保存响应时默认阻止恢复；明确核对后可追加
`--retry-unknown` 允许重发，可能重复计费。恢复拒绝请求、路由、原文或 MV 材料身份漂移。
修复前没有检查点的旧包不能恢复尚未保存的结果；`--resume` 不接受 prepare 或范围覆盖参数。

[MV 路线](rpgmaker_mv_sync.md#同步关键词原文索引与已审阅历史)仅开放同步关键词，使用
冻结的 Sync keyword 阶段路由与 Sync Macro；`build-keywords` Batch 不支持 MV。
来源是选中范围的独立原始源，候选 `source_locations` 和概要 `source_locations` /
`evidence_locations` 保留真实文件与类型化 JSON 路径。历史证据仅来自显式独立审阅的
MV 双语 JSONL，缺失／未审阅时标记无可用证据，绝不扫描目标现译或按 Ren'Py 解析 JSON。
同文异处不合并历史 occurrence；字面量方括号按 MV 控制码规则处理。
四份报告、证据约束、去重和下述 glossary 合并审核规则沿用共享实现。

人工确认后，可用 `merge-keywords-to-glossary` 把 `keyword_candidates.jsonl` 中的候选追加进 `glossary.json`（默认写入 `normalize_map`；`source` 与 `suggested_target` 相同时写入 `preserve_terms`）。合并预览会再次展示首次历史译法；有冲突或没有证据的候选默认不勾选/不会被静默自动接受，仍需人工明确确认：

```bash
python gemini_translate_batch.py merge-keywords-to-glossary logs/batch_jobs/<package>/keyword_candidates.jsonl
python gemini_translate_batch.py merge-keywords-to-glossary logs/batch_jobs/<package>/manifest.json --dry-run
python gemini_translate_batch.py merge-keywords-to-glossary logs/batch_jobs/<package>/manifest.json --accept-confidence 0.85 --yes
```

`--yes` 是明确的人工覆盖开关；仅设置 `--accept-confidence` 不会绕过历史证据的歧义、缺失、不可用，或证据与当前候选不一致。旧版 / 手工构造且缺少 `history_evidence` 的候选、以及导出后手工改过 `source` / `suggested_target` 但仍携带旧证据的候选同样按无证据处理。

- 默认逐条 `y/n` 确认；`--accept-confidence` 可半自动接受高置信候选，`--yes` 跳过交互。
- `--min-confidence` 过滤低置信候选；已有 `source` 默认不覆盖，需 `--overwrite` 才改目标译法。
- `--dry-run` / `--preview` 只预览 diff；真实写入前会生成 `glossary.json.bak-<timestamp>` 备份（可用 `--no-backup` 关闭）。

- `sync-keywords` 默认串行（`batch.keyword_extraction.max_in_flight = 1`）。仅对新任务可显式通过配置或 `--max-in-flight <1-32>` 启用有限并发；并发上限会冻结在 `manifest.json` 的 `keyword_settings.max_in_flight` 中，`--resume` 始终遵守原任务绑定且拒绝修改 `--max-in-flight`。同一任务包仍受 `sync_keywords.lock` 互斥保护；遇到 429/`Retry-After`、超时或部分失败时共享冷却并自动降速，取消后仍会落盘已返回的迟到响应，结果按原计划顺序确定性汇总。
- MV 耐久同步翻译（`sync-start`）通过独立的 `rpgmaker_mv.max_in_flight`（或新任务 `--max-in-flight <1-32>`，默认 `1`）控制单运行在途并发，与 `sugarcube.max_in_flight` 互不影响；初始策略冻结在 SQLite `policy_json` 中，单改配置不影响已有运行。直启 MV 还可在[安全暂停](sync_workflow.md#直启-mv-的安全暂停与继续)后显式调整并发与预算，写回与 `check -> apply` 门禁保持不变。离线并发对照脚本见 `scripts/benchmark_sync_concurrency.py`（仅使用本地模拟服务，不承诺线性提速）。
- `build-keywords`、`export-keywords`、`review-keywords`、`sync-keywords` 与 `merge-keywords-to-glossary` 都支持 `--output json` 版本化 envelope（`export-keywords` / `sync-keywords` 的 `artifacts` 覆盖四份候选/概要报告；`review-keywords` 只读核验 Ren'Py / MV 已保存响应，零模型调用并报告去重前后计数、`retry_needed_chunks`、`whole_chunk_retry_requests` 与定位证据统计；`merge-keywords-to-glossary` 的 `status` 区分 `previewed / merged / no_work`）。`sync-keywords` 不读取 latest manifest：`result.manifest_path` 指向本次 sync 包；无源条目时 `status=no_work`、`reason=no_source_items`。注意 `merge-keywords-to-glossary` 的 JSON 模式没有交互通道，必须搭配 `--yes` 或 `--dry-run`，否则返回 `INTERACTIVE_REVIEW_UNSUPPORTED`。参数细节见 [Agent / CLI 快速开始](quickstart_agent.md)。

订正 manifest 的 `mode=revision`，关键词 manifest 的 `mode=keyword_extraction`，普通 `check/apply` 会拒绝处理，避免把非翻译结果误写回 `.rpy`。

## 翻译质量 A/B 实验

`compare-variants` 用同一批 manifest chunk 在**同步模式**下跑多个配置变体，生成并排 Markdown 报告，**不会写回** `.rpy` 或 `glossary.json`。适合比较 Story Memory、RAG、macro setting 等上下文层对译文的影响。

RPG Maker MV 项目及 MV Batch 任务记录尚未开放 `compare-variants`。CLI 在发起模型请求前拒绝，GUI 禁用对应操作。

该实验只覆盖**同步路由**下的变体，不能提供 Sync 与真实 Gemini Batch 之间的成本、排队时间或恢复可靠性对比；新用户 / 新项目默认值的最终决策需要另行实测（#457）。

新 manifest 默认复用其中冻结的 `ab_experiment` 路由（通常为 `primary` 同步模型），不会把 `batch_model` 当作 A/B 模型。只有显式传入 `--model` 时才覆盖该同步路由；LiteLLM 路由可使用带 Provider 前缀的模型名。报告中的 Model / Provider 以实际执行路由为准。

兼容旧包或不完整 manifest 时，如果其中没有可用的同步 `ab_experiment` 路由（路由缺失或被冻结为非同步策略），`compare-variants` 不会执行那条非同步路由，而会按 `--model`、manifest 记录的 Batch 模型、当前 Batch 默认值的顺序重建一次同步 A/B 回退路由。该兼容回退与直接调用内部同步覆盖函数不同；后者会拒绝非同步冻结路由。

图形界面入口见 [GUI 工作台 · 翻译 A/B 对比](gui_workbench.md#翻译-ab-对比)：在「诊断与运行日志」页工具栏打开，通过对话框选择 baseline 与 Story Memory / RAG / 原文索引的强制开/关变体，无需手写 `variants.json`。

```bash
python gemini_translate_batch.py compare-variants logs/batch_jobs/<package>/manifest.json \
  --variants-file experiment_variants.json \
  --limit 3 \
  --offset 0
```

`experiment_variants.json` 示例：

```json
[
  {
    "name": "baseline",
    "overrides": {
      "batch": {
        "story_memory": { "enabled": false }
      }
    }
  },
  {
    "name": "story_memory",
    "overrides": {
      "batch": {
        "story_memory": { "enabled": true }
      }
    }
  }
]
```

- 变体文件至少需要 **2 个**命名变体，以便并排比较。
- `--dry-run` 只重建各变体 prompt 并写报告，不调用翻译 API，也不会触发 RAG / source index / story memory 检索。
- 默认输出到 `logs/experiments/<timestamp>_ab/`，包含 `ab_report.md`、`ab_results.jsonl`、`ab_settings.json`。
- API 用量约为 `chunks × variants` 次同步请求；先用小 `--limit` 试跑。

## Manifest 与 identity v2

Batch `build` 会生成下列 package。普通翻译 `build` 的 `batch_model` 取冻结的 translation 阶段路由模型（`--profile` 与 `model_routing.routes.translation` 覆盖生效），估算、请求生成配置与 `submit` 创建作业使用同一模型；`build-retry` 沿用父 manifest 的冻结路由 / 记录模型，不再读取实时 `BATCH_MODEL`。

```text
logs/batch_jobs/<package>/manifest.json
```

后续 `submit / status / download / check / apply` 默认都围绕这个 manifest 工作。新建的普通翻译、订正和关键词 manifest 会写入 `manifest_version=2` 与 `core_schema_version=2`。

普通翻译和订正 item 的 `id` 使用 identity v2：归一化后的文件相对路径、Ren'Py translate block 名、重复 block occurrence、block 内可翻译单元序号，以及原文 checksum。行号和列位置仍保存在 item 上，但它们只是当前写回 location hint，不再是唯一身份。

这个拆分的含义是：

- `identity` 用于跨 `build / check / apply / repair` 识别同一个翻译单元。
- `location` 是当前文件里的行号、列位置、translate block 等写回定位信息，可能因为插入空行、局部手改或模板刷新而漂移。
- `snapshot` 是写回前校验用的当前源文本或当前译文；即使 identity 能重定位，`check/apply` 和 `apply-revisions` 仍会复核快照，不会盲写。

v2 重定位覆盖普通 translation 和 revision manifest：`check`、`apply`、`preview-revisions` 和 `apply-revisions` 会在处理 v2 结果前重扫当前 TL 文件，用 v2 id 刷新行号和列位置。旧 manifest 保持兼容 fallback：`manifest_version` 缺失或为 `1` 时继续使用 manifest 内原始 location，不做 v2 重定位；`doctor` 会提示本地 `logs/batch_jobs` 中的旧 manifest。

RAG / history store 继续以 `memory_id` 关联记录。升级到 v2 后，已有旧 key 不会立即强制迁移；写入新记录时会先尝试按 `source_checksum` 复用旧记录的 source embedding，避免因为 id 升级就全量重算。如原文大量变动或文件结构重排，仍建议重新 `bootstrap-rag`。

## Golden corpus 测试

Golden corpus 测试使用离线 fixture 和 mock 模型结果验证格式合约，不调用 Gemini，也不需要真实 API key。

```bash
python -m unittest tests.cli.test_batch_golden_corpus.BatchGoldenCorpusTests -q
python -m unittest tests.cli.test_batch_golden_corpus.RevisionGoldenCorpusTests -q
python -m unittest tests.cli.test_batch_golden_corpus.KeywordGoldenCorpusTests -q
```

fixture 位置：

- `tests/fixtures/golden_batch_minimal/`：普通 Batch 翻译的 `build -> check -> apply` 合约。
- `tests/fixtures/golden_revision_minimal/`：`build-revisions -> preview-revisions -> apply-revisions` 合约。
- `tests/fixtures/golden_keyword_minimal/`：`build-keywords -> export-keywords` 合约。

如果有意修改 prompt、manifest、schema 或写回行为，先确认差异合理，再更新 golden 输出：

```powershell
$env:UPDATE_GOLDEN_BATCH = "1"
python -m unittest tests.cli.test_batch_golden_corpus.BatchGoldenCorpusTests -q
Remove-Item Env:UPDATE_GOLDEN_BATCH

$env:UPDATE_GOLDEN_REVISION = "1"
python -m unittest tests.cli.test_batch_golden_corpus.RevisionGoldenCorpusTests -q
Remove-Item Env:UPDATE_GOLDEN_REVISION

$env:UPDATE_GOLDEN_KEYWORD = "1"
python -m unittest tests.cli.test_batch_golden_corpus.KeywordGoldenCorpusTests -q
Remove-Item Env:UPDATE_GOLDEN_KEYWORD
```

CI 会在 Ubuntu 和 Windows 环境下自动运行单元测试，以验证跨平台路径、文件读写及数据格式合约。CI 中的测试仅使用离线 mock，不覆盖真实的 Ren'Py SDK 模板生成和 Gemini 网络请求。


## 结构保护

新建翻译请求默认保护引擎结构 token，恢复后再校验；CLI 与 GUI 使用相同实现和诊断。旧请求不补造映射，结构失败不能绕过写回门禁。规则、制品追溯与兼容边界见[结构 token 保护说明](structure_protection.md)。
