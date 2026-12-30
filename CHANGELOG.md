# 变更日志

本项目从 `v1.0.0` 开始记录面向使用者的发行变化。

## [Unreleased]

`main` 在 `v1.0.0` 之后的开发变化汇总如下；这些内容尚未对应新的稳定发行版，源码中的项目版本号仍会保持 `1.0.0`，直到下一次正式发版统一更新。

### 新增

- **Twine / SugarCube 2.37.3 引擎支持**（#613/#616/#618/#620/#621/#642/#644/#646/#650/#652/#654/#656/#660/#662/#664/#666/#673/#674/#675/#704）：新增资源内嵌单文件 HTML 的离线适配与声明式字节写回、默认文件顺序与可选场景分组请求规划、耐久 Sync 与 Gemini Batch 分包及缺口补译、整轮预算与并发上限、术语表与宏设定预算注入及离线预筛草拟（`sugarcube-keywords` / `sugarcube-macro-draft`）、逐位置 Wiki 标签确认、已入库译文离线查询与定点订正（`sugarcube-query` / `sugarcube-revise`）、导出时内置运行时 UI 汉化、跨段落相似与源对比诊断以及结构化 codex 术语候选导出；见 [SugarCube 工作流](docs/sync_workflow.md#sugarcube-单文件-html)。
- **RPG Maker MV 里程碑 A 扩展与三场景原生验收**（#576/#579/#582/#713/#714/#715/#741/#742）：新增 Gemini 直连 Batch 路线与统一快速开始、MV 自动识别与准备引导、同步关键词与原文索引/已审阅历史库预处理、A4 三场景试点原生验收（记录两项原版限制，完整章节与全游戏仍未验收；见[原生验收报告](docs/plans/issue-567-a4-native-acceptance-2026-12-20.md)）、重复点击事件复用（#715）、单次 Sync 计划复用已校验 Source Index 与分阶段准备耗时报告（#741），以及区分本地上下文与检索证据、标注章节/路线/说话者并隔离菜单噪声（#742）；见 [MV 工作流](docs/rpgmaker_mv_sync.md)。
- **Ren'Py 单次隔离运行与持久化后台队列**（#717–#722, #727–#734）：新增 `project-run-config` 显式目标与全局配置隔离、SQLite WAL 持久化队列与独立后台 Worker（`queue-*`）、隔离预处理与人工译文模板保护（`isolate` / `block`）、串行 Durable Sync 断点续跑与强绑定显式 `run_id` 的批量检查、GUI 项目列表多选入队与「任务中心」（`Ctrl+Shift+Q`）、schema v2 `queue_cost_ledger` 四类费用账本、逐请求预算门禁与未知结果显式确认（全程禁止写回）；见 [CLI 队列说明](docs/quickstart_agent.md#renpy-持久化后台队列718)。
- **同步任务中断恢复**（#581，PR #598–#605/#609/#611/#612/#617/#622–#624/#631/#703）：耐久 `sync-start` 冻结计划与查询检查点、Ren'Py/MV 显式 RAG 与 Source Index 预建校验前回执与确认重试、耐久写回后历史库恢复，以及同步关键词、订正、终审、项目分析与修补检查点与未知结果显式确认；见 [#581 恢复验收](docs/plans/README.md#581-同步任务恢复验收)。
- **直连 OpenAI-compatible 同步增强、有限并发与统一运行预算保护**（#663/#726/#735/#736/#737/#745/#750）：直连 adapter 支持 SSE 流式传输与 HTTP 断开分类；支持同步模型 `reasoning_effort` 配置与原生 DeepSeek 等级校验；关键词提取核对原文证据并防止文件路径误作术语原词；为单次关键词提取和 MV 耐久翻译提供可恢复有限并发（`--max-in-flight`）；统一 Ren'Py/MV/SugarCube 与后台队列的大规模运行预算自动评估与 `--allow-segmented-run` 预检保护；术语匹配支持大小写感知。
- **GUI Fluent 2 外观与进度展示统一**（#589/#606/#608/#610/#614/#615/#619/#626/#630/#635/#638/#639/#640/#647/#689/#692/#705–#712）：采用 Fluent 2 token 与原生标题栏跟随、可折叠 NavigationView 侧栏与 Fluent UI 图标、InfoBar/Toast flyout/WizardTimeline、系统强调色（`gui.accent`）、页面过渡动效、Windows 11 可选 Mica 背景（`gui.backdrop`）、WinUI 3 设置卡片/ToggleSwitch/BreadcrumbBar 与键盘无障碍改进；全部 7 处进度控件入口统一为 `UnifiedProgressSnapshot` 与共用渲染；新增 GUI 内置模型配置迁移以及按当前引擎组织/过滤项目、上下文与高级设置。
- MV Adapter 0.3 新增默认关闭的系统术语／地图显示名支持：通过 `rpgmaker_mv.display_fields` 在 CLI 与 GUI 显式启用，复用耐久 Sync、精确位置范围及安全写回，保护编号参数的原拼写与数量。字段选择和角色绑定材料／检查身份，旧 MV 审阅和计划需重新生成；见[字段配置与范围](docs/rpgmaker_mv_sync.md#系统术语与地图显示名显式启用)。
- MV 耐久 Sync 新增可选的精确 occurrence 范围文件，可将地图内小样本绑定到原始文件／字串摘要；CLI 与 GUI 共用，仍审计完整材料并拒绝范围文件漂移，见[MV 配置](docs/rpgmaker_mv_sync.md#精确位置范围可选)。
- 新增 #570 的 RPG Maker MV 叙事 Adapter 共享核心：显式 core / 插件摘要窗口、独立源 / 目标、物理 occurrence 与独立 coverage，保护消息续行、控制码及 102 / 402 关联，并通过公共 schema 2 输出计划。原创离线材料验证字节保护、漂移拒绝及既有事务恢复，见[核心边界](docs/engine_adapter.md#rpgmaker-mv-a2)。
- MV Adapter 0.2 兼容 core 对越界整数取消索引的 -2 解释，并明确保护反斜杠加 ASCII 空格；保留原参数和控制 token，其他未知语法及结构阻断继续拒绝。旧 MV 范围审阅与计划需按新 Adapter 重新生成。
- #572 接通限定 MV 叙事范围的耐久 Sync、CLI / GUI、引擎与源目标配置、独立覆盖审阅、doctor 和双快照安全写回。新增 `coverage-status --export-dir` 与 GUI 覆盖材料导出；材料／配置漂移拒绝派发和写回。后续 `[Unreleased]` 改动已补齐 MV Gemini 直连 Batch 与 A4 三场景试点原生验收，外部工作包与完整章节／全游戏交付仍未支持或未验收，见 [MV 操作手册](docs/rpgmaker_mv_sync.md)。
- 新增源 JSON 字符串节点写回的 schema 2 核心合同：分开绑定冻结原文和当前目标副本，支持类型化数组路径，只替换选中的字符串 token，并保留未选字节；Sync 计划 reader 支持对应持久化格式，schema 1 输出保持兼容。原创对白 / 选项 / 402 夹具覆盖漂移拒绝、原子回滚与恢复；本阶段未新增 RPG Maker Adapter 或 CLI / GUI 游戏入口，见[核心合同](docs/engine_adapter.md#source-json-writeback-p1)。
- #508 新增 [外部初译工作包（实验 CLI）](docs/external_translation_work.md)：宿主提供译文，工具导出材料、接收部分成果与订正，记录冲突和剩余项，并复用现有 check、预览及事务写回。无需项目模型调用，GUI 提供诊断命令参考；已用原创 fixture 验证串行与独立子代理成果，真实章节质量对照仍待授权样本和预算。
- #431 S1 新增直连 `openai_compatible` Sync 生成 adapter：通过标准库 HTTP 直接调用 Chat Completions，无需安装或导入 LiteLLM；Provider 连接支持 `base_url` / `models_url` / `credential_ref`（none / env / keyring）与非敏感 `extra_headers`，ModelProfile 支持白名单生成参数与 `capability_overrides.structured_output.mode`（`strict_json_schema` / `json_object` / `prompt_only_json`）。GUI「模型与 Provider」页新增 adapter、供应商预设、额外请求头与结构化输出模式；能力探测与连接测试复用同一 `build_sync_backend` 入口。S1 不删除 LiteLLM、不改默认值，final_review 仍限 `gemini_batch`（S3 已解绑）。
- #431 S2 直连 adapter 目录发现与诊断：新增 `profiles-list-models --profile <ID>` 与 GUI「拉取模型列表」，只读请求 `models_url`（或 `base_url + /models`），目录失败/未收录不阻止手填模型 ID，错误使用稳定 `MODEL_CATALOG_*` 机器码；`profiles-probe` 按 profile 声明的 `structured_output_mode` 发送 strict JSON schema 兼容样例，并增强 reasoning token 识别。共享 `openai_compatible_connection` 统一生成与目录路径的凭据、headers、URL 与脱敏合同；`generate_async` 取消语义边界已文档化。目录报告的 `base_url` / `models_url` 统一脱敏（去除 userinfo/query/fragment），且 `base_url` 拒绝 userinfo 与 fragment（凭据只走 `credential_ref` / `Authorization`，这是相对 S1 的有意收紧）。新增 LiteLLM 调用点清点与迁移矩阵文档，S2 不删除依赖、不改默认路径。
- #431 S3 最终审校解绑 `gemini_batch`：`final-review-build` 按冻结的 `routes.final_review.strategy` 记录 `execution_strategy`（只有显式配置 `strategy` 才切换执行方式；未显式配置不会跟随 `defaults.execution_strategy` 静默从 Batch 切到 sync）；新增 `final-review-run-sync`，用冻结 ModelRoutingPlan / TaskRoute 与 `run_sync_request` 逐 unit 执行、复用同一 prompt / response schema / findings 与 report-only 合同，每个 unit 原子落盘，重复运行按 input/context digest 续跑（`--force` 全部重审）。unit 失败按稳定 `sync_<category>` 分类后继续（存在失败 unit 时返回 `status=failed`，严格模式退出 `4`），鉴权/缺依赖/不支持能力等系统性失败返回 `FINAL_REVIEW_SYNC_ABORTED`；Batch 子命令遇到 sync package 返回 `FINAL_REVIEW_USE_RUN_SYNC`，不静默切换执行方式。GUI 最终审校流程与 doctor 命令参考按 `execution_strategy` 分流；旧配置迁移与既有 Batch campaign 行为不变。
- #431 真实 smoke 准备：扩充 [Provider / 执行策略 / 最终审校 Smoke Matrix](docs/provider_smoke_matrix.md)，补齐直连 `openai_compatible`（目录 / `profiles-probe` / 小范围 `sync-start`）与 `final-review-run-sync` 的最短路径、调用预算、稳定机器码、脱敏记录模板和待执行清单；离线合同测试与真实 Provider 证据继续分开记录。
- #487 新增 Ren'Py 字体字形覆盖只读 spike：`font_coverage.py` + `scripts/font_coverage_report.py` 解析静态 `font` 引用与 sfnt cmap，输出 `checked / missing / unavailable / unknown`、稳定 `font.*` reason code 与脱敏证据；动态表达式 / FontGroup / 越界路径 / 空文本样本进入 unknown，不启动游戏、不执行游戏 Python、不替换字体。新增可再分发 Noto 子集 fixture（OFL-1.1）、正反例测试与 doctor / preflight 接入建议。
- #427 S1 新增普通译文逐条审校索引与人工决定日志：`review_index.py` 从 `export-revision-corpus` 的 corpus + 现有 `quality_findings.jsonl`（可选 `translation_records.jsonl`）构建可重建 `review_index.jsonl` / manifest / Markdown，重复 occurrence 通过 `occurrence_id` 保持独立，未匹配 finding 与孤儿决定进入 diagnostics。独立 `review_decisions.jsonl` 支持 `open / ignored / resolved` 生命周期、reviewer 与 binding provenance；重建时 source/target/context/evidence 任一 digest 变化派生 `needs_recheck`，历史保留。新增 `review-index-build` / `review-index-status` / `review-decisions-import` / `review-decisions-export` 离线 CLI 与 JSON envelope；S1 不新增第二翻译库、不触碰 quality-ack/reuse/写回授权，GUI 订正页属 S2。

- 新增启动前预检 `translate-preflight`：只扫描项目并构建共享 TranslationPlan，不调用 Provider/embedding，输出模型/策略、待处理文件/条目/chunk、source snapshot、上下文来源与风险；GUI「翻译」页开始任务前会执行该预检并展示确认框。
- 同步运行页新增旁路实时进度：运行中轮询 `sync-status --latest`，持续刷新请求/条目/结果未知/usage 摘要；停止本机进程或任务结束即停止轮询，不影响耐久运行状态。
- 各任务页（翻译、关键词、订正、项目分析、最终审校）现在显示该阶段实际 resolved ModelProfile、执行方式以及「显式覆盖 / 继承默认」来源。
- #348 P3 统一翻译入口：左导航合并为单一「翻译」，先选 primary ModelProfile，再选该 profile 支持的 ExecutionStrategy（同步 / Gemini Batch）；选择通过 `--profile` 传给 `sync-start` / `build`，已有 run 继续使用冻结路由。旧配置（无 `model_routing`）保持原默认行为，选择器禁用并提示迁移。
- #348 P3 GUI 耐久 Sync 生命周期：`sync-start / sync-status / sync-resume / sync-cancel / sync-derive` 与 `check <RUN>` → `apply <RUN>` 直接接入同步翻译页；「停止」只结束本机进程，取消是独立动作；运行中不读 SQLite、不自行重试，恢复/派生/写回风险提示按公开 snapshot 展示。
- Windows/Linux 同步与 Batch 均支持选择 ModelProfile：新增 Settings「模型与 Provider」页（provider / profile 新增、复制、编辑、删除、诊断，能力覆盖与阶段路由，凭据只保存引用）与 CLI `profiles-show / profiles-validate / profiles-set-default / profiles-set-route`；写回经共享 config store 原子替换并保留未知字段。
- 新增有界能力探测：`profiles-probe`（CLI）与「测试所选 Profile 能力」（GUI）发起**恰好一次**已确认计费的 Provider 请求，分别报告 `auth / sync_generation / structured_output / reasoning / usage`，并以 `declared / unsupported` 报告 Batch / embedding 能力；输出不含凭据值或 Provider 异常正文。
- 新增四类组合验证矩阵文档 [Provider / 执行策略 Smoke Matrix](docs/provider_smoke_matrix.md)，覆盖 Gemini Sync、LiteLLM 内置 Provider、自定义 OpenAI-compatible Provider、Gemini Batch 的命令、离线自动化覆盖和记录口径；`profiles-show --output json --output-file` 可作为脱敏路由诊断摘要（#431 后续已扩充直连 adapter 与最终审校 sync）。
- 明确生成目标只支持简体中文：`generation.target_language`（省略即 `schinese`）。`tl_subdir` / `prepare.language` 只表示 Ren'Py 目录/模板语言。不支持的生成目标在 Sync、Batch、订正、关键词和 A/B 调用模型前以 `generation_target.unsupported` 失败；自定义 TL 目录名仍可用。
- 普通 Sync 可按项目开关消费 Source Index（独立 `RELATED PROJECT CONTEXT` 分区）与 fresh published Project Analysis brief；draft/stale/missing 只报告原因、不注入。Embedding 生产路径统一使用 Gemini / OpenAI-compatible adapters，store 记录 identity，不兼容时拒绝混用并建议重建。
- 为核心 Batch 命令增加版本化 JSON 结果 envelope、严格语义退出码、非交互显式 target、能力发现与命令 schema。
- `sync-revisions` 与 `sync-keywords` 接入同一版本化 JSON envelope：预览/写回分别复用 `preview-revisions` / `apply-revisions` 形状，关键词导出复用 `export-keywords` 的四份报告；sync 包不更新 latest，`manifest_path` 指向本次运行。
- 增加 Project Analysis 的生成、审查、发布与按场景注入生命周期，以及 report-only 最终审校 campaign。
- 增加按项目归集 Batch、同步、订正、关键词与分析调用的实际模型用量账本。
- 增加 Ren'Py Engine Adapter 的稳定扫描/occurrence/coverage 产物和写回计划校验。
- 增加 TyranoScript V600+ 验证 Adapter：严格 `.ks` candidate inventory、原生语言 JSON 双向对账、唯一语义重定位、`lang_set`/多 catalog 完整性审计，以及只写既有 catalog row 的声明式安全计划；CLI/GUI 产品化留待后续阶段。
- 增加提交恢复、成本估算、翻译 A/B 对比、同步预览写回与订正预览写回等完整工作流。
- `check` 新增确定性机械质量检查与 `quality_findings.jsonl`：标签插字、未闭合括号、中英文粘连、可疑英文残留、CJK/拉丁间距、半角标点、glossary 未满足、说话人标签与短感叹词漏译、配置错乱词黑名单等。
- 新增 `quality-report` 和 GUI「导出 HTML 报告」：把当前机械质量报警、最终审校 finding 与 warning 确认状态汇总为可离线搜索、筛选、打印的单文件质量体检报告；导出只读，不修改译文、manifest 或写回门禁。
- #422 `apply` 新增翻译差分文件树导出：P1 `--export-only` 只导出本次字节确有变化的完整文件，不修改游戏树或翻译进度；P2 `--export-dir` 把同一份已验证渲染结果同时写回工作区并导出，workspace/export/receipt 共用一个 `apply_export` journal，提交后才幂等推进 progress、RAG、latest（条件推进）、manifest 与 receipt。严格回滚持久化 `rolling_back`/`rolled_back` 阶段，回滚中断后可重放；事务外修改 fail closed。complete receipt 重放会重新复核两边输出与 workspace target 父路径身份（symlink/junction/reparse），删/改/增或路径身份改变返回 `APPLY_EXPORT_OUTPUT_CHANGED`；RAG 返回 error、store 不可用或配置关闭时，`pending_steps=["rag"]` 是权威待办并保持 `APPLY_EXPORT_STATE_PENDING`（无静默 waive），重新可执行且成功后才 complete；latest 的所有物理写入口（CLI、`save_manifest(update_latest=True)`、GUI `ProjectState.remember_latest_manifest_path`）统一走 `atomic_io` 共享锁服务并在同一 `<latest>.lock` 内做读-比较-写；被其它操作推进时保留新值并报告 `retained_newer`，latest 锁不做自动 stale 抢占，owner 已死/未知/记录损坏都等待 timeout 并结构化失败，遗弃锁只能人工确认无 writer 后删除（generic 配置/同步锁的抢占竞态已在 #474 用 kernel 级进程锁移除，见本节修复条目）。POSIX 下 workspace 根以 `O_NOFOLLOW` 打开并与路径 stat 比对身份，根或父目录在复核前后被替换会稳定返回 `APPLY_EXPORT_OUTPUT_CHANGED`；Windows 窄 TOCTOU 窗口仍按已知限制记录。pending_steps 以 receipt/manifest 并集为权威，任一侧 complete 都不能抹除；receipt 写入失败时 `last_error` 为 best-effort 并报告 pending；P1 `--export-only` 拒绝未决 P2 journal/receipt，不执行 P2 副作用。CLI 机器 envelope、GUI「导出…」目录选择/预览/执行入口、错误码与文档同步更新。
- sync 预览、revision 预览/写回与 final review 统一消费同一套 quality finding schema：共享 normalize / validate / load / filter / digest 工具，各路径生成同一 `quality_findings.jsonl` + `quality_gate` 摘要；final review 仅做 LLM 语义字段到公共模型的适配，不冒充机械规则。
- 同步初译增加局部前后文（`sync.context_before` / `sync.context_after`，默认 30/10，限定同文件与 translate block 边界）、`sync.macro_setting_file` 风格设定注入，以及不依赖 RAG 开关、不受 `top_k_terms` 截断的术语命中（`normalize_map` / 保留词 / 不可翻译词，全部实际命中进入提示词）；上下文构造事实与 macro 指纹写入 manifest 并纳入预览指纹。
- LiteLLM 用户目录缓存不可写（只读 home、沙箱写入受限等）时自动回退到系统临时目录，并在 GUI 日志/状态栏提示缓存不会跨重启保留。
- 新增执行策略无关的翻译计划纯核心 `translation_plan.py`（#346 P1）：D4 共享 chunking 与稳定 chunk/request ID、D1 block 边界局部上下文、D2 词法术语命中、上下文分层组装（required/local/project/retrieval/analysis 五个内容层，排序、去重与逐层预算/丢弃诊断作为组装级记账）、D3 canonical prompt（Batch system/user 形态合并 Sync 独有规则）、plan/prompt/request 三级内容派生指纹与敏感键脱敏；`tests/fixtures/translation_plan_minimal` 冻结 sync 与 gemini_batch 的等价语义合同（同 chunk 的 `prompt_fingerprint` 一致）。改为委托共享实现的既有函数：batch 的 `iter_translation_chunk_ranges` / `hash_key` / `task_text_char_count`，sync 的 `build_sync_local_context` / `retrieve_sync_glossary_hits`；其余生产路径（sync 内联 40/12000 切块、batch 原始切片上下文、batch 词法术语 RAG 门控）留待 #346 P2/P3 切换。
- 同步初译 prompt 中词法术语（`normalize_map` 命中）的渲染顺序改为按键排序的稳定顺序（#346 确定性要求）；配置中同批多个命中且插入序非字典序的项目，glossary 行顺序会与旧版不同，词法注入块内容不变（始终全量）。RAG 开启时 `LOCKED TERMS` 参考列表按 `top_k_terms` 取排序后命中前缀，命中数超过 top_k 时保留的术语集合可能与旧版不同（排序后的字典序首个优先保留）。chunking、hash key 与局部上下文的委托保持行为不变。

### 修复

- 依赖与安全更新（#592/#668/#724）：抬升 `pyasn1>=0.6.5`、`filelock>=4.3.0` 并升级 `litellm==1.101.3`，同步重生成全部哈希锁。
- GUI 启动性能、设置写盘策略与主窗口重构修复（#578/#580/#583/#584/#586/#587/#588/#593/#594/#596）：doctor 统一经 `CliRunner` 执行、Batch 续跑与写回改为结果驱动、设置默认值写盘策略与运行时对齐并收口用户文案至 `user_copy.py`，拆分 `MainWindow` 任务控制器与显式 `TaskState`。
- 可选 LiteLLM 依赖增加 `filelock>=4.2.1` 安全下限，并重新生成全部哈希锁，修复 SQLite / Windows soft-lock 公告导致的依赖审计失败；未新增审计豁免。
- Ren'Py 带 `with` 等 say 附加 clause 的行与生成 TL source marker 正确配对（`# m "…" with vpunch` / `nointeract` / `id confirm` 的从句不再进入原文），task 视图、identity 视图与 revision corpus 对同一 span 的覆盖一致，不再产生空 `unit_id`；无可识别 marker 的既有目标语言行使用稳定 locator 回退身份并在 evidence 标注 `identity_source=locator_fallback`。若项目快照仍收到空 `unit_id`（例如手写 occurrence），`build_project_snapshot` fail closed 并返回稳定 `ADAPTER_UNIT_ID_MISSING` 与文件 / 行 locator，CLI 机器 envelope 可直接解析（#518）。
- 外部初译工作包在绑定预览缺失或损坏时仍可查询状态；源快照未变且无写回证据时可重新检查，已开始写回时保留恢复绑定。参考文件、输出目录和候选版本字段的输入错误返回稳定诊断，不再泄漏异常或误记为持久竞争冲突；已写回包提示使用订正语料。
- 损坏的外部工作包在输出文件预检中返回受控错误并保留原输出，GUI 保持外部命令路由；工作包或项目锁无法取得时返回可处理的锁诊断。
- 外部初译工作包的 `receipts` / `conflicts` / `applied` 与预览引用损坏时返回稳定 `WORK_MANIFEST_INVALID` / `WORK_PREVIEW_CHANGED`，不再泄漏 `INTERNAL_ERROR`；对工作包执行 Provider `submit` 在读取 API Key 前即返回 `WORK_PROVIDER_DISABLED`；共享预览 apply 只读取一次预览制品。

- durable Sync 的 `sync-status` 快照新增只读 `frozen_profile`（profile / adapter / provider / model / embedding profile / execution strategy / source）：优先取 run 启动时冻结的 plan 快照，旧 run 回退到 attempt 记录的 provider/model，缺失时诚实标 `unknown`；CLI 文本与 GUI 运行事实同步显示，失败或降级时能看到真实 Provider/模型（#344 ⑦）。
- `build-revisions` / `build-keywords` 的 Batch 作业模型改为取冻结的 revision / keyword 阶段路由，`manifest.batch_model` 与请求 generation config 使用同一模型；显式 `model_routing` 阶段路由（含 `--profile`）现在真正作用于 Gemini Batch 作业。未配置 `model_routing` 的旧配置仍解析为原 `batch_model`，行为不变（#344）。
- 翻译 `build` 与 `build-retry` 同样接入冻结路由：`build` 的 `batch_model` 取 translation 阶段路由模型（`--profile` / 阶段路由覆盖生效），`build-retry` 沿用父 manifest 的冻结路由或记录模型；估算、请求生成配置与提交使用同一模型，无 `model_routing` 的旧包保持原记录模型与运行时回退（#344）。
- 最终审校 `final-review-build` / `final-review-resume` / `final-review-ingest-results` 改为取冻结的 final_review 阶段路由模型：campaign manifest 的 `model` / `batch_model`、resume 重建请求与结果解析使用同一模型；无 `model_routing` 的旧 campaign 回退到 manifest 记录模型，legacy 入口仍要求 `gemini_batch` 策略（#344 ④）。
- 文档口径同步：同步执行与 Gemini Batch 明确为并列的一等入口，不再把同步描述为仅小范围 / 补译；Sync 仍默认只生成可审查预览，Batch 用于远程排队与成本折扣场景。
- 零待译不再默认等于完成（#424 P6）：新增共享 `evaluate_coverage_completion`。`doctor` 在 `pending=0` 但 coverage 未确认（存在 `unknown` / `parse_error` / inventory invariant / source-change，或状态不是 `ready` / `attention`）时输出 `workflow_state=coverage_unconfirmed`，报告给出 coverage 状态、分类计数、digest 与稳定 reason；`translate-preflight` 以 `COVERAGE_UNCONFIRMED` error risk 阻断启动；Batch `build` / `submit` 以结构化错误 `COVERAGE_UNCONFIRMED` 拒绝，不再返回 `no_work` 成功。取不到 coverage 证据时同样不声明完成：doctor 不给 workflow state，preflight 报 `COVERAGE_EVIDENCE_MISSING` warning，build 以 `coverage.evidence_missing` 拒绝。coverage review 的 policy 硬门禁与 Project Analysis / Final Review 接线属后续切片。
- 新增离线 `coverage-status` 与 `coverage-review-import`（#424 P6 Slice 3a）：前者只读展示 coverage 状态、分类/reason 计数、gate/review 状态与未解决候选 locator；后者校验并原子安装 review 到 `<game_root>/translation_context/coverage_review.json`，pending/stale/invalid 结构化拒绝，支持 `--dry-run`。
- doctor 新增 `engine_status` 块（#424 P6 Slice 3b）：复用同一次 live adapter 扫描，以稳定 `engine.*` reason code 报告 adapter capabilities/protocol、locator 与 candidate schema、最新 `logs/project_snapshots/*/project_snapshot.json` 的 schema/engine/adapter 兼容性、coverage catalog provenance/freshness，以及 `latest_manifest` 的 TranslationPlan fingerprint 与 source identity。`error` 级问题使该块 `blocked`、抑制 workflow state 并让 doctor envelope 返回 `status=blocked`；Durable Sync 与非 Batch strategy 委派给各自 run-store/plan 合同；不调用模型、不写盘。
- GUI 环境检查接入 coverage/review 展示与操作（#424 P6 Slice 3c）：doctor 的 `coverage` 块新增未解决候选 locator 摘要；环境检查摘要显示文本覆盖状态、分类、review/gate 与未解决候选定位，并提供「重新扫描文本覆盖」与「导入核对结果」按钮。导入复用 `run_coverage_review_import` 同一 schema/freshness/policy 合同，pending/stale/invalid 以结构化 code 拒绝；导入在后台线程执行，切换项目后旧结果不刷新当前项目，不修改 `.rpy`。
- GUI 新增引擎 / 快照 / 复用候选只读展示（#424 P6）：上下文库提供「引擎与快照…」「复用候选…」入口。对话框展示当前 engine / adapter capabilities、`logs/project_snapshots/*/project_snapshot.json` 清单，调用现有 `reconcile_project_snapshots` 显示版本 diff（disposition、匹配依据、置信度、base/target locator、候选与证据），并调用 `load_reuse_candidates` 展示已有复用候选的类别、状态、歧义目标、译文来源与证据。导出快照、构建候选、导入决策与结果导出仍只在 CLI，GUI 不重新实现匹配、不写回。
- `translator_config.example.json` 与 GUI 设置 schema / runtime reader 对账（#424 P6）：补齐 prepare 自定义命令与 launcher、batch retry、safety_settings、macro_setting、keyword_extraction、revision 等已受支持的键；新增回归测试确保示例覆盖全部 `ADVANCED_SETTING_FIELDS` 且示例值通过同一 `normalize_for_write` 校验。
- 新增 Ren'Py / TyranoScript 离线端到端 corpus（#424 P6）：`tests/engine_adapters/test_engine_offline_corpus.py` 冻结两个 fixture 的 candidate / occurrence / classification 计数，并断言同一 checkout 内 `inventory_digest` / `coverage_digest` 稳定（不跨 OS 固定 digest，Git CRLF 检出会合法改变源字节），同时验证 coverage package / review template；Ren'Py 的 `build -> check -> apply` 产品路径由既有 golden batch 套件覆盖，Tyrano 保持 adapter 库层 fixture corpus。真实 Ren'Py SDK 运行时的语言切换 / fallback 未在 CI 验证，边界已记录在 `docs/engine_adapter.md`。
- coverage review 硬门禁接入（#424 P6 Slice 2）：独立 review 约定路径为 `<game_root>/translation_context/coverage_review.json`，新增 `evaluate_coverage_gate` 同时校验 live coverage 与 review freshness / policy / unresolved findings。`project-analysis-publish` 在写入 published 前要求 gate confirmed（`--force` 不绕过）；Final Review readiness 在 gate 未确认时拒绝，即使 `pending=0`；doctor 的 `coverage` 块新增 review status / policy / unresolved findings / gate 字段。
- 修复 #486：最终审校 `final-review-ingest-results` 在归一化前按 response schema 校验 root / finding 必填字段、类型与枚举，拒绝未知 item 引用和同一 item 的完全重复 finding（同 item 的不同合法问题仍并存）。失败 unit 写入稳定分类 `failed_to_parse_model_json` / `missing_findings` / `schema` / `duplicate_item`，detail 只含索引、字段与本地 item 身份、不回显 provider 原文；`final-review-status` 与 ingest 的机器输出新增 `failure_reason_counts`，GUI 状态行用同一分类显示失败原因。`issues` / `id` / `type` / `detail` / `suggestion` 软别名继续兼容（规范字段优先），合法空 findings 成功，unit 级 targeted resume 与写回门禁不变；completion receipt 仍未设为强制合同。
- 修复 #474：`exclusive_file_lock` 改为 kernel 级进程锁（POSIX `flock` / Windows `msvcrt.locking`），进程退出或崩溃时由操作系统自动释放，移除了 stale 抢占路径上“重读 owner → `unlink`”的 read-then-unlink 竞态。`config_store`、`sync_run_store` 与 usage ledger 等所有调用方一并受益；锁文件释放后保留（不再删除，避免等待者持有旧 inode），owner JSON 增加 `lock_protocol=os_lock_v1` 仅作诊断，旧的 `stale_after` / `preempt_dead_owner` 参数移除。锁路径为符号链接或非 regular 文件时拒绝；既有文件若不是空文件或本协议/旧版 owner 记录，只参与 kernel 锁而不会被改写或截断；不支持 kernel 锁的文件系统（`ENOLCK` / `ENOTSUP`）按锁失败分类，不泄漏裸 `OSError`。latest 游标服务继续使用独立的非抢占文件锁，保留 #422 的人工清理合同；旧版与新版 writer 的锁协议互不兼容，升级前必须停止所有旧版 writer。
- Ren'Py adapter inventory 支持合法多行字符串：多行三引号与反斜杠续行现在按逻辑语句生成可定位 candidate，locator 记录 `end_line_hint` / `multiline`，TL 中 paired source marker 的译文按现有启发式分类；非法未闭合字符串仍保持 `parse_error`。adapter version 升至 `1.1.3`（#460）。
- Ren'Py TL source marker pairing 不再依赖 candidate 分类：unsupported / unknown 字符串上方合法标记不再级联为 `renpy.source_marker_unpaired`；`old` marker 只配 `new` 行，voice 行不消费 comment marker，没有后继字符串的 quoted comment 仍 fail closed；adapter version 升至 `1.1.4`（#461）。
- canonicalize Ren'Py parse-error evidence：异常文本中的进程内存地址会被规范化，相同输入/规则/adapter 下的 `inventory_digest` 与 `coverage_digest` 跨进程稳定，归因脚本重新输出这两个 digest；adapter version 升至 `1.1.5`（#463）。
- Ren'Py TL 缺少 generated source comment 时，目标语言的 say/narration 字符串不再落到 `unknown`：新增 allowlist reason `renpy.catalog.translation_present_without_marker`，按 Ren'Py 8.5.3 parser 证据分类为 `already_translated` 并记录 `source_marker_missing`；非目标语言/动态 f-string 仍保留 `unknown` / `unsupported`。adapter version 升至 `1.1.6`（#462）。
- Ren'Py quoted comment 分类按 #464 policy：同 translate block 没有任何后继字符串 target 的 `# "…"` 注释归为 `explicitly_excluded` + `renpy.non_player_visible_literal`；仍有后继 target 的 dangling marker 保持 `renpy.source_marker_unpaired` parse_error，孤儿 `old` 行继续保持 parse_error，`old` 行含额外 token 保持 unsupported。adapter version 升至 `1.1.7`（#464）。
- Ren'Py 支持跨行字符串 writeback：adapter 为 multiline occurrence 生成 `multiline_text_span_replace`（`line/start_col` + `end_line/end_col` 半开区间），公共消费者校验跨行 expected fragment hash、越界/重叠/stale 并复用既有 atomic writer；adapter version 升至 `1.1.8`（#471）。
- 生成 Profile 不再强制绑定 embedding profile：RAG / Source Index 关闭时，LiteLLM 内置或自定义 OpenAI-compatible Profile 可以直接启动完整同步初译；对应检索开关开启但仍无 embedding 绑定时，配置投影与只读命令保持可用，真正物化检索/发起 embedding（含 Batch 计划与 apply 后的 store 更新）前以稳定错误拒绝，不会静默借道旧 embedding 配置。
- `translate-preflight` 与 `profiles-probe` 现在会按 `credential_ref.kind=env` 的 `name` 读取命名环境变量，不再只依赖 Provider keyring 或派生的 `<PROVIDER>_API_KEY` 名称，避免把已配置的环境凭据误报为 `CREDENTIAL_UNAVAILABLE`。

- 局部前后文不再把逐句独立的 Ren'Py translate 块当成场景边界；跨批次和补译可以引用同一文件里的已译邻句。同一请求内夹在待译句中间的已译邻句会进入 `CONTEXT BETWEEN`。多行共享翻译块和显式路线/场景标记仍会截断。模型仍然只返回 TARGET ID。

- 空的 Ren'Py 目标模板（`e ""` / `new ""`）不再被标成 `already_translated`。只要注释原文或 `old` 行仍有可译原文，就会进入待译并走现有 preview / check / 安全写回；原文为空或缺少原文证据不会被计为已完成。

- Batch `load_batch_settings()` 现在会把 `embedding_backend` / provider / endpoint / timeout / API key env 写回模块全局变量；配置 `openai_compatible` 后不再仍走 Gemini adapter。
- Embedding task type 在加载时按 provider-neutral 合同校验并持久化为 `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`；空 embedding 输入改为立即报错，避免 zip 错位静默丢记录。
- 明确选择非 Gemini embedding 后端但缺 model/provider 时启动失败；Gemini 解析失败仍可回退，但原因写入 doctor `embedding_load_error`。
- Batch `apply` / 订正写回 / `bootstrap_on_build` 不再对缺 identity 或不兼容的 RAG store 自动重建；只有显式 `bootstrap-rag` 才会清空旧向量。
- Sync/Batch `ContextPolicy` 把 Source Index 字符预算放到独立的 `source_index_char_limit`，不再抬高 `history_char_limit`。

### 变更

- `translate-preflight` 文本输出与 GUI 启动确认框展示成本 / coverage / 已有质量摘要（与 JSON payload 同一来源）：已知成本显示模型、策略、min–max 与计价来源；coverage 显示状态、完成度与分类计数；质量摘要仅在报告匹配当前项目与计划时给出 finding 计数。`unknown` / `stale` / `not_available` 使用明确文案，不显示零成本、免费或「质量通过」。`--output json` 仍只输出原 envelope。质量摘要按执行方式取可验证来源：Batch 读 latest manifest，durable Sync 读最新 run 已完成 `check` 的绑定预览；两者都要求项目与 plan fingerprint 匹配，run 未 check、artifact / 报告摘要不匹配或读取失败时分别显示 `not_available` / `stale` / `unknown`，不把 Batch 报告误当 Sync 结果。
- 「设置 → 模型与 Provider」的「创建 Model Routing 配置」收敛为无旧 `sync.*` / `batch.*` 字段时的空白创建，初始默认与迁移默认对齐为 `gemini_batch`；检测到旧字段时禁用创建并将原因与迁移命令位置显示在页面上，避免静默丢失旧模型、Provider 与阶段路由。无效的 `model_routing`（非对象类型）不再被当作空白：页面阻止保存，可显式移除并在保存后回退旧配置（移除不会修复旧配置本身）。新用户 / 新项目默认值的最终决策仍待真实 Provider smoke 与 A/B（#457）。
- 新用户 / 新项目的默认主模型与执行策略**保持不变**；是否调整默认值将在四类真实 Provider smoke 与 A/B 数据完成后单独决定，不隐藏在本次迁移或 UI 改动中。
- `gemini_translate.py` 兼容入口继续可用，但输出非阻塞弃用提示并给出映射：新任务请使用 `gemini_translate_batch.py sync-start --profile <PROFILE_ID>`，写回改为 `check <RUN>` → `apply <RUN>`。迁移期默认模型、默认 Sync/Batch 策略与旧配置行为均保持不变。

- doctor / Batch banner / GUI 摘要把「目录语言」与「生成目标」分开显示，不再把 `prepare.language` 说成模型会翻成的语言。
- 局部上下文诊断改为 `scene_aware_window`：多行共享翻译块仍截断，逐句独立 block ID 不再截断。夹心已译邻句进入 `CONTEXT BETWEEN`，诊断增加 `context_between_*` / `context_interleaved`。已有 TranslationPlan 的 prompt/request fingerprint 会变化，旧预览需按现有新鲜度合同重新生成后才能写回。

- 普通 Sync 初译改为消费共享 TranslationPlan（#346 P3）：默认 chunk 对齐为 60/18000，Sync/Gemini Batch 共用 canonical system/user prompt、响应 schema、ContextAssembler 与稳定 request/prompt/plan fingerprint；Gemini、LiteLLM 和自定义 OpenAI-compatible Provider 均显式传递 system instruction。缺项/无效响应只生成带 `--T` / `--L` / `--R` lineage 的确定性派生请求，不修改原 plan；sync preview manifest 绑定 plan、request IDs、逐文件 source digest 与既有 adapter writeback/source snapshot 门禁。旧显式 Sync 分块配置与无 plan 的旧 preview manifest 保持兼容。
- Gemini Batch 初译构建改为消费 TranslationPlan（#346 P2）：`build_chunks` 通过 `translation_plan.build_translation_plan` 生成 plan 与 requests，`build_batch_request` 只负责把 `TranslationRequest` 包成 Batch envelope；manifest v2 增加 `translation_plan` 块，chunk 与 `requests.jsonl` 写入 `request_id` / `prompt_fingerprint` / `request_fingerprint` 可审计字段。Batch 初译 prompt 切换为 canonical system/user 形态，词法 glossary（`normalize_map` / `preserve_terms` / `non_translatable_exact`）解除 `RAG_ENABLED` 门控且不再按 `RAG_TOP_K_TERMS` 截断，未开启 RAG 时也会注入命中的本地术语。

- 模型任务在 prepare、创建 package 或发送请求前按活动阶段校验 ModelProfile、ExecutionStrategy、能力与凭据引用；不支持的组合返回稳定机器错误。`doctor` 增加只读模型路由诊断，`model_routing.status` 为 `ok` / `attention`，不改变 doctor 退出码。`submit --model` 只覆盖当前 Batch 阶段并保留冻结快照。GUI LiteLLM 连接测试改用与生产请求相同的 profile resolver/backend factory，路由预检失败显示稳定错误码而不是 JSON 能力失败。
- 同步请求不再用 `sync.model` 覆盖调用方传入的阶段模型。显式 `TaskRoute` / 阶段配置优先，`sync.model` 只作为未单独配置阶段的 primary 回退；一次 run 开始时冻结 `ModelRoutingPlan`，中途改配置或重试不会换 profile。sync 与 translation / keyword / revision / final_review 四类 batch manifest 写入 `model_routing` 快照（仅凭据引用，不含凭据值）。没有 `model_routing` 的旧 manifest 在 probe / resume / execute 时继续使用当时记录的 `model` / `batch_model` / `provider`，不会改用当前运行时模型。
- GUI 异步任务完成时会比对项目路径、配置 digest 和 LiteLLM 连接参数身份；过期结果只做清理，不再覆盖当前界面。
- GUI 改为统一侧边导航与任务页自有状态，项目列表、上下文库、关键词、订正、同步翻译和批量翻译各自展示当前任务结果。
- 同步翻译默认只生成 diff 与 manifest 预览，必须显式确认后才写回；写回时重新校验项目、源快照和预览制品。
- 同步 manifest 增加 `prompt_context` 诊断（局部上下文设置、macro 身份、批次截断统计）；macro 文件的新增、删除或内容变化都会使旧预览无法写回。
- `doctor` 保持只读；初始化工作副本与生成 TL 模板分别使用 `bootstrap-work`、`generate-template`。
- Settings 增加项目列表、扩展、LiteLLM 供应商/凭据与模型目录等分区，并改进未保存设置和项目切换保护。
- CI 增加依赖锁、质量/类型/依赖审计、可选依赖安装、真实 Ren'Py SDK 和 provider 契约检查；PR-Agent 自动审查使用受限权限与固定 action commit。

### 安全与质量边界

- Batch `apply` 改为要求与当前 manifest/results 匹配的最近一次 `writeback_gate.decision=allow`，并在写回前重读源快照；`--force` 不绕过 stale check、源快照或结构阻断。
- `check` 结果拆分为 `writeback_gate`（结构写回安全）与 `quality_gate`（质量报警）；质量报警默认不阻止写回，但不会因 `apply` 成功自动清除，项目配置可把规则提升为 blocker，且配置变化会使旧 check stale。
- revision 预览/写回同样生成质量 findings；warning 不阻止订正写回，配置为 blocker 的机械规则进入 revision 自己的写回门禁。规则或质量策略版本变化会使 sync / revision 旧预览 stale。
- 订正与最终审校候选必须经过 `preview-revisions -> apply-revisions` 的独立 provenance、项目身份和源快照校验。
- `writeback_gate.decision=allow` 仅代表结构性可写回；`quality_gate` 负责机械质量报警，正式交付前仍需人工/LLM 语义审校。

## [1.0.0] - 2026-07-16

首个稳定源码发行版。

### 主要能力

- 提供 Gemini Batch 主工作流：`doctor -> build -> submit -> status -> download -> check -> apply`。
- 使用 manifest / identity v2，在写回前执行 `safe / warn / block` 分级与快照校验。
- 提供可选 PySide6 图形工作台，覆盖项目准备、批量翻译、同步翻译、关键词、订正、上下文库、设置与诊断日志。
- 提供本地 RAG、原文索引、可选 Story Memory、关键词提取与订正流程。
- 支持 Gemini 同步调用以及显式选择的 LiteLLM 同步后端。

### 验证范围

- 核心 Batch 链路已在十万词量级的私有 Ren'Py 项目副本上完整跑通。
- GUI 批量翻译主路径已在数千待译行的私有项目副本上完成烟测。
- LiteLLM + DeepSeek 同步路径已完成小规模真实供应商烟测。
- 自动化测试覆盖 Windows 与 Ubuntu，并单独验证不安装 GUI 依赖时的 CLI 路径。

### 发行边界

- 本版本以源码 ZIP 交付，需要 Python 3.11+，不是零配置安装包。
- 不包含游戏解包、重新打包或完整游戏 QA。
- 批量写回前必须先执行 `check`，仅在结果为 `safe` 时执行 `apply`。
- 同步翻译会直接修改项目副本，不经过 Batch 的 `check -> apply` 闸门。

[Unreleased]: https://github.com/hu-border-collie/renpy-translation-lab/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/hu-border-collie/renpy-translation-lab/releases/tag/v1.0.0
