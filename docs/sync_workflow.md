# 同步翻译工作流

文档地图：[docs/README.md](README.md)

同步执行与 Gemini Batch 都是一等翻译入口，通过 ModelProfile / ExecutionStrategy 选择（见 [模型配置迁移](model_config_migration.md) 与 [Provider / 执行策略 Smoke Matrix](provider_smoke_matrix.md)）。同步路径支持完整项目翻译的耐久执行（逐 chunk 持久化、恢复、取消与派生），也适合小范围即时翻译、补译和局部验证；它与 Batch 共用 TranslationPlan、上下文装配与检查 / 写回合同。

同步命令默认只生成可审查预览，只有显式传入该次预览的 manifest / run 才会写回项目。需要远程排队、成本折扣和可恢复下载时使用 [Batch 工作流](batch_workflows.md)；GUI 用户可直接阅读 [GUI 工作台 · 同步执行（耐久）](gui_workbench.md#同步执行耐久)。

## 前置条件

RPG Maker MV 使用[限定窗口模式](rpgmaker_mv_sync.md)：耐久命令之外还支持 `sync-keywords`、`bootstrap-source-index`、`bootstrap-rag`。它的 `game_root` 是独立目标内容根，另配原始源与支持窗口文件；不使用 Ren'Py 模板、`tl_subdir` 或旧 Sync。检索复用共享核心，原文与独立审阅历史的输入合同见 [MV 预处理](rpgmaker_mv_sync.md#同步关键词原文索引与已审阅历史)；StoryMemory / Project Analysis 注入仍不支持。下列模板与 SDK 前置只适用于 Ren'Py。

1. 使用 Python 3.11+ 安装主依赖；使用 GUI 或 LiteLLM 时再安装对应可选依赖。
2. 在 `translator_config.json` 明确设置当前 `game_root` 与 `tl_subdir`，并用只读环境检查确认项目。同步初译的生成目标当前只支持简体中文；`prepare.language` 只影响 Ren'Py 模板目录：

   ```powershell
   python gemini_translate_batch.py doctor
   ```

3. Gemini 后端需要本地 `api_keys.json` 或 `GEMINI_API_KEY*` 环境变量；LiteLLM 后端需要在操作系统凭据管理器或供应商约定的环境变量中保存凭据。
4. 先备份项目，并用 `include_files` / `include_prefixes` 把第一次运行限制在少量文件。

同步设置来自 `translator_config.json` 的 `sync` 段，主要包括 `backend`、`model`、`chunk_size`、`max_source_chars`、`max_output_tokens`、`timeout_seconds`、`context_before`、`context_after` 和 `macro_setting_file`。完整字段和模型目录见 [安装与本地配置](setup.md#运行模式)。

普通 Sync 初译与 Gemini Batch 初译现在共用 `TranslationPlan`：默认按 60 条 / 18000 原文字符固定 chunk，并从 plan 取得稳定 request identity、分离的 canonical system/user prompt、响应 schema、ContextAssembler 结果和三级 fingerprint。显式写在旧配置中的 `sync.chunk_size` / `sync.max_source_chars` 仍然生效；默认值则已按 #346 D4 与 Batch 对齐。Sync transport 仍保留自己的 `max_output_tokens`、timeout、重试和即时调用语义，这些差异进入 request metadata/fingerprint，不改变模型看到的语义合同。

60/18000 是 #346 D4 冻结的兼容取舍：它保留 Batch 分组，但会让未显式配置的旧 Sync 用户比此前的 40/12000 生成更大的请求。若所选 ModelProfile 声明了较小的 `context_budget_tokens`，Sync 会先以相同固定 chunk、canonical prompt、本地上下文和字符上界估算做不调用 embedding/provider 的 preflight；明显超限时会在任何检索和模型调用前拒绝。真实检索上下文物化后还会做一次精确检查，以覆盖接近预算边界的组合。错误会给出 request、估算预算、模型预算、检查阶段及当前 `chunk_size` / `max_source_chars`。若 profile 未声明预算，运行日志会明确警告无法预检 provider 的 context/output 上限。可在 `translator_config.json` 中调小 `sync.chunk_size` 和/或 `sync.max_source_chars`（旧配置中的较小显式值继续生效），或改用上下文预算更大的模型；preflight 不会静默裁剪或重分原始 plan chunk。

启用 Sync RAG 或 Story Memory 时，构建不可变 TranslationPlan 会在第一次模型调用前，按固定 chunk 顺序完成本次 plan 的全部检索并冻结模型可见上下文。运行日志会先提示这一阶段，并在结束时输出 `retrieval_chunks`、RAG 命中总数与 Story Memory 生效 chunk 数；大项目可能因此出现可见的启动等待，并把 query embedding 额度集中在启动阶段。若启动阶段持续失败，可暂时关闭相应上下文源或缩小 chunk 范围后重试。普通 Sync 在第一次 Provider 调用前还会重扫 source/adapter identity 并校验 plan/root request fingerprint；不匹配时直接拒绝。P3 不引入惰性检索，因为模型调用后再改变 provider 内容会破坏 initial plan 的 prompt fingerprint 与 Sync/Batch 共享语义。

`timeout_seconds` 默认 120 秒，可设为 5–600 秒。它是每一次模型请求的等待上限，不是整次任务的总时限；普通同步翻译、项目分析、同步关键词、同步订正、同步修补和翻译 A/B 对比均读取同一字段。Gemini backend 会把秒转换为 SDK 的毫秒级 `http_options.timeout`，LiteLLM backend 则按秒透传。手工配置超出范围时 runtime 会收敛到最近边界，避免异常值形成无界等待。

选择 LiteLLM 后端时，可通过 `sync.custom_litellm_providers` 注册 OpenAI 兼容但 LiteLLM 未内置的服务（OpenCode Go、中转站、本地 vLLM 等）：每项配置 `id` / `label` / `base_url` / `models_url` / `api_key_env`，请求会改写为 `openai/<模型>` 并逐请求透传 `api_base`，密钥优先使用系统凭据管理器。字段与示例见 [安装与本地配置 · 自定义 OpenAI 兼容 Provider](setup.md#自定义-openai-兼容-providerlitellm-同步)。

不安装 LiteLLM 时，也可以在 `model_routing` 中配置 `adapter: "openai_compatible"` 的 Provider / ModelProfile，由标准库 HTTP 直接调用 Chat Completions；连接字段、生成参数白名单与结构化输出模式见 [安装与本地配置 · 直连 OpenAI-compatible Provider](setup.md#直连-openai-compatible-provider431-s1)。

## Reasoning 与输出预算诊断

同步结果和实际模型用量账本会分别记录 Provider 可提供的 `completion_tokens`、`reasoning_tokens` 与正文输出 Token。正文计数缺失时显示 `unknown`，不会跨 Provider 假定 `completion - reasoning` 就是正文。若空正文/截断同时伴随 reasoning 计数和输出预算耗尽，结果会记录稳定原因码（例如 `reasoning_budget_exhausted`），GUI 摘要会显示 reasoning 预算告警和截断次数。结果、日志和 GUI 只显示计数与原因码，不回显 Provider 异常正文或凭据。

项目没有增加伪装成通用能力的 reasoning 配置。`thinking_level` / `thinking_config` 仍是 Gemini 专属语义：Gemini 原生后端可消费它；LiteLLM 后端不会把该字段发送给 OpenAI-compatible Provider，而是在安全的 `request_metadata.ignored_provider_options` 中记录该能力未应用。未来某个 Provider 若要支持专属 reasoning 参数，应通过显式 capability/provider options 接入并独立测试。

## 错误分类与有界恢复

生产同步入口优先读取 backend 提供的结构化错误分类；只有 Google SDK 未提供分类时才使用状态码、异常类型和窄化的兼容判断。恢复规则固定为：

| 分类 | 行为 |
|---|---|
| `authentication` | 立即失败；不重试、不拆包、不轮换模型 |
| `rate_limit` | 有界退避；Gemini 只使用 Gemini 自己的轮换策略，LiteLLM 可在同一 Provider 的保存密钥集合内尝试下一把 Key |
| `service_unavailable` / `timeout` | 在同一请求上有界重试；耗尽后失败，不用拆包制造更多请求 |
| `invalid_response` | 翻译请求可按现有合同做定点重试/拆包；不会当作网络故障无限重试 |
| `unsupported_capability` / `missing_dependency` | 立即失败，由用户修正 Provider、模型或依赖 |
| 未分类 Provider 错误（`provider_error`） | 不重试，但保留拆包兜底：多行 batch 失败时拆成两半继续，把可能由单行引起的问题隔离，健康行仍可产出；单行仍未解决时按既有合同记录失败 |

LiteLLM 多 Key 轮换只发生在当前 Provider 的凭据集合内，记录形如 `openai#2:key:3f9a2c1b4e` 的**不可逆** identity（密钥 SHA-256 摘要前缀，不含任何原始密钥字符）；不会调用或修改 Gemini keyring。401/403 不会尝试下一把 Key。所有退避与重试均受固定次数和单请求 `timeout_seconds` 约束。

后端错误在 UI 与结果文件中只显示安全摘要（如 `provider request failed [provider_error]`），不回显 Provider 异常正文或凭据。为保留排障线索，backend 会以 `raise ... from exc` 保留原始异常链，翻译流程的本地失败日志（`logs/`）会在未分类 Provider 错误时附上截断的原始消息；这些原始文本不会进入 GUI 或任何结果/manifest 文件。

GUI 的停止操作会使当前 CLI 任务以失败/取消状态收尾；即使子进程在终止竞态中返回 0，也不会接受其迟到成功状态或继续进入 preview/apply 流程。

## 模型结果合同与定点重试

同步翻译、同步订正和关键词提取共用同一条 provider-neutral 校验边界。新请求要求模型返回带名称的 JSON 对象：翻译为 `{"translations":[...]}`，订正为 `{"revisions":[...]}`，关键词为 `{"candidates":[...]}`。旧任务中的裸数组结果仍可读取，但只作为迁移兼容；新提示词和 schema 不再生成裸数组合同。

校验会稳定记录无效 JSON、缺失或重复 ID、未知 ID、缺失字段、字段类型错误、空译文及关键词证据引用未知源 ID 等原因。翻译与订正要求每个请求 ID 恰好出现一次；先返回的有效项会保留，只对缺失或无效 ID 发起定点重试，不会重译已经通过合同的项。关键词没有一对一输出数量，但每个候选必须引用至少一个属于当前请求的证据 ID；非空 `chunk_summary` 也必须通过 `summary_evidence_item_ids` 引用至少一个当前请求 ID。合同失败时会只重试当前关键词 chunk。

普通 Sync 初译的原始 plan chunk 在重试期间保持不变。缺项定点重试生成确定性子请求；无效/不完整响应需要二分时生成 `--L` / `--R` 子请求。子请求保留父 request/plan identity、canonical prompt 与原 chunk 上下文，不会重建或篡改最初的 TranslationPlan。耐久入口把 request、attempt、重试 lineage、退避截止时间、usage outbox 与结果 winner 持久化到 SQLite；进程中断后由 `sync-resume` 从已提交状态继续。

终端、GUI 与 manifest 都会显示首次/最终完整率、定点重试次数和未解决项。同步翻译中最终有效的条目数，只统计同时通过模型合同和本地 adapter 校验、可以进入安全 preview 的条目；关键词没有预期候选数量，因此明确显示完整请求块数与请求块完整率，而不把 chunk 数描述成候选条目数。重试后仍不完整时任务标为 `partial`，同时保留通过合同的结果：同步翻译只为这些结果生成安全 preview；同步订正和关键词报告也会明确显示部分完成。`partial` 不是质量认可，写回前仍须人工审查。

同步 `results.jsonl` 会同时保留审计原始数据和最终合同结果：`response` 始终是首轮 Provider 原始响应，供兼容读取与用量核算；`provider_response_attempts` 为首轮及定点重试逐次记录合同诊断，重试项还保留原始响应；`normalized_response` 是合并首轮与重试后的权威合同结果，校验、preview、导出和 apply 路径均应优先读取它。每行的 `response_semantics` 会显式记录这些字段的角色，避免把首轮缺项误判为最终仍不完整，同时保留已恢复违规的逐次审计信息。

供应商能力是显式策略：Gemini 原生使用 JSON schema；已知支持严格 schema 的 LiteLLM Provider 使用 strict JSON schema，只支持 JSON mode 的 Provider 使用 JSON object；未知或不可靠的端点降级为 prompt-only JSON，并继续经过同一校验与重试边界。使用真实凭据做有界冒烟测试时，可运行：

```powershell
python scripts/run_provider_contract_smoke.py --provider gemini
python scripts/run_provider_contract_smoke.py --provider deepseek
```

脚本每个 Provider 最多发送一次、限制输出 token 和超时；通过后只打印 completion/reasoning/正文 Token 的安全摘要，失败时只打印分类与安全错误文案。未配置对应凭据会跳过，不会修改项目文件。正式项目仍应先用小范围同步任务验证实际翻译/订正 envelope。

## 局部上下文、Macro 与术语命中

同步初译提示词包含三类基础上下文，全部只作参考，模型仍只能返回 TARGET 条目的 ID 与译文：

- **局部前后文**：`sync.context_before`（默认 30）与 `sync.context_after`（默认 10）控制每个请求附带的 `CONTEXT BEFORE/AFTER` 条目预算，与 Batch 默认对齐。窗口取当前文件的对白顺序，待译 TARGET 和已译邻句都可以作为参考；夹在同一请求 TARGET 之间的已译邻句进入 `CONTEXT BETWEEN`。模型仍只能返回 TARGET 的 ID。逐句生成的独立 translate 块不会被当成场景边界。真正的多行翻译块、显式路线/场景标记仍会截断。没有可识别场景信息时退化为文件顺序加预算截断，并在诊断里标记 `scene_boundary_unknown`。设为 0 可关闭对应方向。
- **项目风格设定**：`sync.macro_setting_file`（默认 `macro_setting.md`，相对当前 work）存在时，其文本会进入提示词的 `Setting` 段；文件不存在或未配置时保持向后兼容，提示词不含该段。
- **词法术语命中**：`normalize_map`、`preserve_terms` 与 `non_translatable_exact` 的本地命中不再依赖 `sync.rag.enabled`。即使 RAG 关闭，当前批次实际命中的固定译法与保留/不可翻译规则也会进入提示词；命中不受 `sync.rag.top_k_terms` 截断，全部注入（该配额在 RAG 开启时仍限制 `LOCKED TERMS` 检索列表）。RAG 开启时检索命中照常附加。

`bootstrap-rag` / `bootstrap-source-index` 在使用 `model_routing` 时按批量入口绑定的
embedding profile 校验预建凭据；旧配置仍读取 `batch.rag.embedding_*`。OpenAI-compatible /
LiteLLM 后端不额外要求 Gemini Key；Gemini 后端仍在进入预建前检查 Gemini Key。
兼容接口默认请求 `encoding_format=float`。仅当 LiteLLM 在本地以 `UnsupportedParamsError`
明确拒绝该参数时，去掉编码参数再调用一次；不移除维度、模型或连接信息，也不因服务端错误、
鉴权失败或超时重试。返回结果仍须通过数值向量及 store identity 校验。

每次运行的上下文构造事实会写入 manifest 与预览制品：

- manifest 顶层 `prompt_context`：前后文设置、macro 文件与内容指纹、是否实际注入 macro、批次总数与截断批次数；
- 每个文件的 `prompt_context.batches`：该文件各请求实际的前后文条目数/字符数、预算截断、场景/多行块边界截断标记，以及 `scene_boundary_unknown` 降级诊断。
- manifest 顶层 `translation_plan` / `plan_fingerprint` / `request_ids`：绑定本次初译的共享 plan、稳定请求身份和 prompt/request fingerprint；Gemini、LiteLLM 及自定义 OpenAI-compatible Provider 都接收同一 system/user 分离语义。
- manifest 顶层 `translation_plan_diagnostics` 及各 request summary：记录规范化请求数、上下文层 rank/预算/裁剪/舍弃原因和 capability 估算；GUI「诊断与运行日志」显示非敏感摘要，完整 plan 留在本地 manifest。

`prompt_context` 与文件级上下文诊断都纳入 manifest 指纹。源文件变化或预览制品被修改会直接使旧 manifest 无法通过写前校验；`--apply` 会把当前 macro 文件指纹与 manifest 记录的指纹比对，两者不一致（macro 文件新增、删除或内容变化）即拦截写回——不要强行复用旧预览，应基于当前文件重新生成并审查。未记录 `prompt_context` 的旧 manifest 保持可用。macro 路径限定在当前项目（`game_root`）内，配置指向项目外时会被忽略。

## 预览后写回

### 确认耐久 Sync 的质量报警

Ren’Py 和 RPG Maker MV 执行 `check <RUN>` 后，使用检查返回的 `check_manifest.json` 路径复核报警。
以下命令中的 `<CHECK_MANIFEST.json>` 代表该文件，`<ID>` 代表报告中的 `finding_id`。

```powershell
python gemini_translate_batch.py quality-ack <CHECK_MANIFEST.json> --output json
python gemini_translate_batch.py quality-ack <CHECK_MANIFEST.json> --finding <ID> --output json
python gemini_translate_batch.py quality-unack <CHECK_MANIFEST.json> --all --output json
```

确认和撤销都支持重复传入 `--finding` 或使用 `--all`。决定单独保存在运行目录的
`quality_acknowledgements.json`，保留此文件才能在新进程中恢复确认。检查清单和预览保留生成时的原始字节，
查询当前确认数请读取 `quality-ack` 返回的 `result.quality_gate.acknowledged_count`。
重新检查仅沿用 ID、来源、译文及报警内容仍一致的 warning。确认不会解除 blocker，也不会重新授权已经失效的预览。
旧版本确认后若清单已发生变化，请重新执行 `check <RUN>`，复核新预览后再写回。

### 耐久 Sync（可恢复 CLI）

需要断点恢复、显式取消或机器输出时，使用 Batch 脚本中的耐久入口：

```powershell
python gemini_translate_batch.py sync-start --json
python gemini_translate_batch.py sync-start --profile <PROFILE_ID> --json
python gemini_translate_batch.py sync-status --run-id <RUN> --json
python gemini_translate_batch.py sync-resume <RUN> --json
python gemini_translate_batch.py sync-cancel <RUN> --json
python gemini_translate_batch.py sync-derive <RUN> --preview --json
python gemini_translate_batch.py sync-derive <RUN> --profile <PROFILE_ID> --reuse-accepted-on-model-change --json
python gemini_translate_batch.py sync-derive <RUN> --json
```

`sync-start` 和 `sync-derive` 可使用 `--run-id-file <NEW_JSON_FILE>`，在创建运行后、执行前将 `{"run_id": "..."}` 写到新文件。请在可写目录下选择一个新文件，并为 `--output-file` 使用独立路径。写入失败时命令返回 `SYNC_RUN_ID_FILE_FAILED`，并在错误中提供已创建的运行 ID，此时尚未发送翻译请求。GUI 读取这个 ID 文件后才开始用 `sync-status --run-id <RUN>` 轮询，恢复已知运行时直接使用其 ID。stdout 继续用于机器结果 envelope。

`sync-start --profile <PROFILE_ID>` 只用该 ModelProfile 覆盖本次运行的 translation 路由，不写回配置文件；profile 不存在、是 embedding profile 或与命令策略不兼容时启动前拒绝。

Ren’Py 与 RPG Maker MV 的 `sync-start` 在准备计划时逐条保存 RAG 和原文索引查询响应中的向量字段和可用用量，再校验查询结果。中途停止后，用同一个项目、范围、模型配置和启动参数重新执行 `sync-start`，匹配的响应会在本地重新校验。准备记录独立于正式运行，计划和目标材料保存后才进入正常的同步任务。启用检索时，CLI 会按 `loading`、`querying`、`retrieving`、`freezing` 四阶段输出 `Sync plan phase:` 进度与耗时，并在结果 JSON 的 `result.plan_preparation` 中汇总各阶段耗时与索引加载次数。

如返回 `SYNC_PLAN_QUERY_OUTCOME_UNKNOWN`，服务可能已处理该查询。确认可能重复计费后，以相同启动参数追加 `--retry-unknown-embedding <CONFIRMATION_TOKEN>`。令牌见错误消息或 JSON 的 `error.details.confirmation_token`，只适用于当时待确认的检查点。CLI 的 `result.query_preparation` 统计已保存、已复用及本次新取得的查询数。

`SYNC_PLAN_QUERY_INVALID_RESPONSE` 表示响应已保存，但校验失败。相同参数的重试只会重放本地响应，正式运行会继续暂停。如果确需再次调用供应商，使用新的 `--client-token` 可重新准备整份计划，这会发起新的查询。

Ren’Py 与 RPG Maker MV 的 `sync-resume` 在本地核对项目、源材料、模型和相关配置，然后继续调度原运行里的请求。RAG、原文索引和项目分析沿用启动时保存的参考内容，续跑不调用检索 embedding。恢复过程中如果需要生成定点补请求，也使用原请求中的参考内容。材料或请求配置变化会以 `SYNC_RUN_FRESHNESS_MISMATCH` 拒绝续跑。当 MV 配置了 `rpgmaker_mv.context_metadata_file` 时，其 `context_metadata_digest` 同样绑定到冻结计划并在 `sync-resume` / `check` / `apply` 校验；`check` 会额外运行 `quality.mv.epistemic_leak`（默认 `warning`，可在质量策略 `rules.mv_epistemic_leak` 提升为 `blocker`）。

`sync-status` 接受三种互斥选择器，分别是位置参数 `RUN`、`--run-id <RUN>` 和 `--latest`。`--latest` 只选择含有效 `state.sqlite3` 的 `sync-run-v1-*` 目录。`sync-start` 的非空 `--client-token` 提供幂等启动；同一 token 配合不同 plan/policy 会拒绝，不传或传空值始终新建运行。含 outcome-unknown 的来源运行默认不能派生；确认重复调用/计费风险时使用 `--retry-unknown --ack-duplicate-billing-risk`，或先构造排除 unknown ID 的当前 scope 再使用 `--exclude-unknown`。

查询时，`response_failures` 按尝试列出请求 ID、尝试 ID、原因和只读重解析状态。响应正文无法解析（`invalid_json`，包括带 Markdown 围栏的 JSON）、正文为空（`empty_response`）和有明确输出上限停止信号（`truncated_output`）均归入 `invalid_structured_response`。这三类尝试保留已有用量并终止当前请求，恢复时不会自动重发或拆分。能解析的空对象仍走原有结构校验。连接中断或超时导致调用结果未知时，按上面的结果未知规则处理。

`response_chars` 是原正文字符数，`parse_position` 从 0 开始，无法确定的位置和截断状态用 `null`，未识别的停止原因用 `unknown`。未闭合 JSON 不能证明截断，token 数也不能证明实际计费。请核对供应商用量和输出上限，再决定是否新建任务重试。

新解析失败只保存脱敏诊断和已有用量，不额外保存正文。对本地已有回执，查询会尝试只读解析已有文本（`parsed` 或 `failed`）。缺少可用原文时显示 `unavailable`，仅有旧版 JSONDecodeError 时无法确定失败阶段。重解析只检查 JSON 语法，不修改历史分类、不接受译文、不重复记账，也不提供写回授权。写回仍需通过匹配的 `check` 和显式 `apply`。

`sync-status` 快照包含只读 `frozen_profile`（`profile_id` / `label` / `adapter` / `provider` / `model` / `embedding_profile_id` / `execution_strategy` / `source`）：优先来自 run 启动时冻结的 plan 快照；旧 run 没有快照时回退到 attempt 记录的 provider/model；两者都没有时 `source=unknown` 且不显示假值。CLI 文本输出与 GUI 运行事实都会显示该 Provider/模型，失败或降级时不再只能看到错误分类。

快照的 `progress.usage.total_tokens` 与[模型用量账本](model_usage_ledger.md)共用归一化逻辑，
兼容 Gemini REST 的 `totalTokenCount`、SDK 的 `total_token_count` 和 OpenAI-compatible 的
`total_tokens`；仅在组成计数足以确定总量时推导总量，并计入 Gemini 明确报告的思考 Token。
缺失或无效计数保持 `null`，明确报告的零仍为零。GUI 使用同一公开快照展示已知 Token；
读取状态不会改写原始 usage 回执或重新调用模型。

终态只代表执行器不再调度，并不授权写回。耐久路径固定为：

```powershell
python gemini_translate_batch.py check <RUN> --output json --strict-exit-codes
python gemini_translate_batch.py apply <RUN> --output json --strict-exit-codes
```

`check` 离线读取冻结的 target shape 与耐久 `results.jsonl`，复用现有结构/质量门禁，并在 `writeback_gate=allow` 时生成绑定 diff。执行 `apply` 时会复核 run manifest、results、targets、check manifest、质量配置与源文件。重复执行仍经过同一套校验。已写回的脚本会保持原样，命令返回 `already_applied`。

如果 Ren’Py 写回后的同步 RAG 更新中断，可重新执行 `apply <RUN>` 继续更新。
写回状态独立保存，重复执行仍使用原先绑定的检查预览。恢复会覆盖写回后尚未开始
embedding 的文件，并复用匹配的向量及已保存的批次响应。供应商返回的向量字段和可用用量会在校验前写入本地检查点。
匹配的响应可离线重放。校验失败的批次会保留回执，该文件的更新仍待恢复，向量不会进入正式历史库。

耐久 Sync 的历史库更新在派发前保存批次记录。已派发但未保存响应时，该批次的结果为未知。重新执行 `apply <RUN>` 会报告结果未知，已写回的脚本保持原样。确认可能重复计费后，将日志所列令牌或 JSON 的 `result.apply.rag_recovery.confirmation_token` 传给同一运行：

```powershell
python gemini_translate_batch.py apply <RUN> --retry-unknown-rag <CONFIRMATION_TOKEN> --output json --strict-exit-codes
```

一次确认仅允许重试当前匹配的批次。再次派发但仍无响应时会生成新令牌；旧令牌返回 `SYNC_RAG_RETRY_CONFIRMATION_STALE`。如果还有未派发的其他批次，之后可用普通 `apply <RUN>` 继续。历史库仍有结果未知的批次时，JSON 保留脚本的写回状态，`--strict-exit-codes` 返回 `3`。

若已有回执但响应校验失败，确需重新请求时，先确认可能重复计费，再在相关任务停止后将日志指明的 `.receipt.json` 文件移出历史库下的 `.sync-rag-checkpoints` 目录。执行同一条 `apply <RUN>` 时，其他批次的检查点可继续复用。

JSON 结果中的 `result.apply.rag_recovery` 给出待恢复的文件数 `pending_files`、本次从检查点恢复的向量数 `resumed_embeddings`，有结果未知批次时还给出 `unknown_batches` 及第一个待确认批次的令牌。
如果在恢复前重新执行 `check <RUN>`，已完整写回的任务会保留原预览。JSON 中的
`check.history_recovery_pending=true` 和 `next_action=apply` 指示可以继续恢复；
此时写回门禁为 `deny`，严格退出码为 `3`。后续 `apply <RUN>` 会复核原检查绑定和
已写回的内容。仅续接历史库时，现行质量策略、词汇表或宏设置的改动不影响恢复。
脚本一旦偏离已写回版本，本次恢复会拒绝执行。
全部写回及后续处理完成后，重查返回 `already_applied`，严格退出码为 `0`。
此时保留原预览，写回门禁为 `deny`。

耐久执行器把一次 attempt 严格绑定为一次 Provider 调用，因此会显式关闭普通 Gemini Sync 在单次调用内部进行的 API Key 轮换，也不会在 adapter 内部隐藏 timeout 重试。鉴权或凭据配置失败会按该 attempt 的稳定分类落库；修正凭据后应使用 `sync-derive` 创建新 run，新 run 可复用旧 run 已成功且仍通过校验的结果。这个限制不影响普通非耐久 Sync 的既有 Key 轮换行为。

LiteLLM adapter 显式关闭 LiteLLM 和底层 SDK 的自动重试；重试由共享请求服务或耐久执行器
统一计次。传输断开后的 SDK 重发不能隐藏在同一次 attempt 内。某一请求达到次数上限后，
执行器继续检查后续待处理请求，各项预算与写回门禁保持有效。

这些 `sync-*` 命令支持 `--output text|json`、`--strict-exit-codes`、`--non-interactive`、`--fields`、`--compact`、`--output-file`；仅这些新命令额外提供 `--json` 作为 `--output json` 的同义写法。`completed_with_errors` 的严格退出码为 `3`，`cancelled/failed` 为 `4`，选择器、freshness 与 schema 错误为 `5`，run busy 为 `6`。

启动前可先运行 `translate-preflight --strategy sync --profile <ID> --output json`：它只扫描项目并构建共享计划，不调用 Provider/embedding，输出条目/chunk 数、上下文来源、运行预算评估（`run_budget`）、成本 / coverage / 已有质量摘要与风险。文本模式在 counts 后打印预算与三行摘要；`--output json` 仍只输出 envelope。未知价格不显示为 0，stale / 缺失质量报告不显示为通过。质量摘要按执行方式取可验证来源：Batch 读 latest manifest，durable Sync 读最新 run 已完成 `check` 的绑定预览；两者都要求项目与 plan fingerprint 匹配。GUI 的「开始」会先跑该命令并展示同一 payload 的确认框。运行中 GUI 会按本次运行 ID 查询 `sync-status --run-id <RUN>` 来刷新公开快照。

#### 运行预算自动评估与预检保护（#745）

Ren'Py、RPG Maker MV、SugarCube 直启、`sync-derive`、队列与 GUI 共用同一核心评估逻辑（`execution/sync_run_budget.py`）：

- **区分单次超时与整轮时限**：`sync.timeout_seconds`（默认 120 秒）仅限制单次模型请求；`max_elapsed_seconds`（默认 3600 秒）是从首次派发计时的整轮墙钟总时限。`max_total_attempts_per_run`（默认 100 次）限制整轮初次、重试与拆分请求总数。
- **默认值、覆盖来源与冻结值**：覆盖优先级为命令行（`--max-total-attempts` / `--max-elapsed-seconds` / `--max-in-flight`）> 引擎段（`sugarcube.*` 或可选 `rpgmaker_mv.*`）> 共享 `sync.*` > 内置默认（`100` 次 / `3600` 秒 / 并发 `1`）；队列在未显式配置时使用 `queue_auto`，但**绝不自动扩大**用户已设定的尝试、时限或费用上限。预检和运行快照会分别列明默认值、覆盖来源与实际冻结值。
- **初次运行与补译派生**：对 `translate-preflight --strategy sync --derive-from <RUN>` 或 `sync-derive <RUN>`，会按当前源快照与复用校验扣除已完全复用的根请求（不重复计入最少请求数），保留部分复用但仍有缺口的请求，并据此计算重试余量（默认按待派发请求数的 10% 向上取整）。
- **检索前的复用估算**：补译前先检查来源运行的完整性和终态。启用检索时，ID 相同的请求仍可能因参考内容变化而无法复用。预检以 `reuse_provisional` 标记暂估结果，展示无法复用时的首轮请求数。若预算仅在复用成功时够用，请先调整预算或选择 `--allow-segmented-run`。检索后按完整请求与译文校验结果重新计算。关闭检索时直接按实际复用量计算。
- **并发与历史延迟估算**：只读扫描最近有效运行中已成功请求的真实耗时，结合 `max_in_flight` 估算最小/中位/保守耗时范围；同一模型和提供方的成功样本少于 5 次时，项目历史耗时仅作提示，不据此阻断。
- **阻断与显式分段**：在付费检索/embedding 和正文派发之前预检。尝试上限确定低于最少请求数，或历史样本充足时估算耗时确定超出整轮时限，会以 `SYNC_RUN_BUDGET_EXHAUSTED` 阻断并给出可操作建议值（此时不产生任何付费调用，也不创建运行目录）。如需按当前上限分批推进，须显式传入 `--allow-segmented-run`；执行器不会自动扩大上限，耗尽后会以 `run_policy.max_attempts` / `run_budget_exhausted.time` / `run_budget_exhausted.cost` 停机并保留已验收结果，随后可使用 `sync-derive <RUN>` 复用结果续译。修改 `sync.max_total_attempts_per_run` / `sync.max_elapsed_seconds` 或 `rpgmaker_mv.*` 不会破坏已有 MV 运行的 freshness 校验或结果复用。

#### 直启 MV 的安全暂停与继续

在另一个终端对同一项目的明确运行 ID 执行以下命令。所有调度进程须使用支持暂停的版本。

```powershell
python gemini_translate_batch.py sync-pause <RUN> --json
python gemini_translate_batch.py sync-status <RUN> --json
```

- `pause_requested` 表示停止登记新派发和重试。已登记派发的请求仍按正常规则验收成功、失败或未知回执。单请求退避和 429 共享冷却分别保存，继续时两者都要满足。使用 `--json --strict-exit-codes` 时，成功返回 `pause_requested` 或 `paused` 的退出码均为 0。等到 `paused`，执行租约已经释放，可以关闭原终端。
- 若执行进程先退出，等租约过期后再次执行 `sync-pause`。只准备、尚未登记派发的尝试保留原编号。已派发但缺少回执的尝试记为 `outcome_unknown`，可能已计费，继续时不会自动重发。重复请求暂停不会取消任务。
- `sync-cancel` 会取消运行，不能原地继续。结束本机进程可能丢失在途回执。队列暂停由队列控制器负责。直启暂停不适用于队列、其他引擎或无法辨别来源的旧版带令牌运行。

读取 `result.dispatch_control.generation` 后，按需调整总量并继续。示例中的 `<GENERATION>` 替换为刚读到的值。也可以只执行 `sync-resume <RUN>` 沿用当前策略。

```powershell
python gemini_translate_batch.py sync-resume <RUN> --pause-generation <GENERATION> --max-in-flight 2 --max-elapsed-seconds 7200 --max-total-attempts 200 --json
```

并发允许 1 至 32。时限从首次派发起算，**暂停期间仍计时**。尝试次数包含先前准备、派发与重试的次数。显式设置的新总次数须覆盖已用及待派发、待重试的请求。预算不足或版本过期时不派发，重新查询后再决定。竞争执行者会收到 `SYNC_RUN_BUSY`。不调整单次超时、费用上限、模型、已冻结请求或项目配置。

`result.policy` 显示当前策略，`budget_usage` 显示已用与剩余量，`policy_history` 按继续版本列出时间和相对初始策略的累计覆盖值。原策略留在运行记录中。已验收译文不会重发，冻结参考不会重新检索。完成后仍须 `check` 并审阅，再按写回门禁执行 `apply`。

#### 冻结上下文增量派生与五层兼容性校验（#746）

`sync-resume` 继续保持严格校验：源材料、模型、推理强度、配置或计划指纹任一变化均以 `SYNC_RUN_FRESHNESS_MISMATCH` 拒绝续跑。源运行到达终态后，如需在调整模型、推理强度或运行策略后复用已有译文与冻结检索层，使用 `sync-derive`：

- **只读预览**：`sync-derive <RUN> --preview [--profile <PROFILE_ID>] [--output json]` 不调用翻译或 embedding 接口，不创建新运行目录，按五层（`source_and_text`、`structure_protection`、`glossary_and_context`、`model_and_params`、`run_policy`）分别报告可复用译文、模型/参数变更待确认条目、可复用冻结检索分块、需重新检索或重新翻译的条目及原因。`--preview` 不能与 `--run-id-file` 同用。
- **区分内容与模型配置**：修改模型、Profile、`reasoning_effort`、思考配置或生成参数不会破坏内容与检索层兼容性，但默认不会静默沿用旧模型译文；显式传入 `--reuse-accepted-on-model-change`（或在 GUI 预览框勾选）后，会沿用通过当前适配器复验的已验收译文，仅对其余条目以新配置发起请求，原运行记录不会被修改。仅修改运行策略（`timeout_seconds`、`max_total_attempts_per_run`、`max_elapsed_seconds`、`max_in_flight`）时，可直接复用兼容译文与冻结检索层。
- **冻结检索层复用与按范围失效**：兼容分块直接恢复源运行中已冻结的 `retrieval` / `analysis` 参考文本与诊断，完全复用时新增 embedding 请求为 0；可用 `--no-reuse-frozen-context` 显式关闭。源文件、分块范围、术语、结构保护或检索依赖（embedding 配置、RAG / 原文索引库摘要、剧情记忆图谱、已发布项目分析、MV `context_metadata_digest` / `reviewed_history_digest`）变化时按受影响范围失效。启用检索时，旧运行缺少 `derive_compatibility.json` 就无法核对外部库的实际内容，即使配置相同也须重新检索和翻译。未使用检索的运行仍可复用通过校验的译文。启用项目分析时，预览和派生会按文件与行号重新渲染局部标签及路线摘要，按提示词的字符上限比较，只有内容变化或无法验证的分块才失效。
- **结果未知与损坏快照保护**：派生前若来源运行含 `outcome_unknown`，预览会标注 `decision_required=true`，实际派生会在任何付费检索之前拒绝执行，直到显式传入 `--exclude-unknown`（配合排除 unknown ID 的当前 scope）或 `--retry-unknown --ack-duplicate-billing-risk`。预览中的 `outcome_unknown.in_scope_count` 表示当前范围内仍有多少条结果未知。若该值大于零，带 `--exclude-unknown` 的预览和执行都会返回 `SYNC_RUN_OUTCOME_UNKNOWN`。源运行完整性、计划指纹、请求或兼容清单摘要损坏时均以 `SYNC_RUN_STORAGE_ERROR` 拒绝执行。多次派生（`Run0 -> Run1 -> Run2`）会持续保留原始尝试追溯信息（`reused_from_attempt_id` 与 `reuse_provenance`）。新派生运行仍须经过完整 `check -> apply` 写回门禁。

GUI「翻译」页使用同一服务边界：按所选 ModelProfile/执行方式传 `--profile`，启动调用 `sync-start`，完成后自动 `check <RUN>` 生成绑定预览，确认后 `apply <RUN>` 写回；「继续 / 查看最新任务」先 `sync-status --latest` 再按 `next_action` 恢复或检查，「取消任务」单独调用 `sync-cancel`，「停止」只结束本机进程。新建或派生运行已发布 ID 时，GUI 会按该 ID 查询运行记录。点击「复用结果新建任务」会先执行只读 `sync-derive <RUN> --preview --output json`，展示五层兼容状态、可复用译文与冻结检索分块数；当模型/推理强度或生成参数已变更时提供默认不勾选的显式沿用复选框，存在 `outcome_unknown` 时，仅当当前范围已移除所有 `outcome_unknown` 条目才启用 `--exclude-unknown`，否则排除选项与确认按钮保持禁用，直到缩小范围或显式选择重复计费重试（`--retry-unknown --ack-duplicate-billing-risk`）。页面不读取 `state.sqlite3`，也不自行重试或修改 freshness 判定。详见 [GUI 工作台 · 同步执行（耐久）](gui_workbench.md#同步执行耐久)。

### SugarCube 单文件 HTML

在 `translator_config.json` 选择 `engine: "sugarcube"`，设置项目的 `game_root`，并填写 `sugarcube.source_html` 和 `sugarcube.output_html`。两条路径都在项目目录内，相对路径以 `game_root` 为基准。输出路径应指向新的独立 HTML。可选的 `sugarcube.candidate_ids` 使用覆盖清单中的候选 ID 限定试译范围，留空时使用经覆盖审阅的可译候选。

#### 逐位置确认 Wiki 标签

无引号的显式 Wiki 链接标签可能在运行时求值。通过其他字面文本检查且目标是已知静态 passage 的歧义标签会记为 `sugarcube.wiki_label.ambiguous_expression`。需要本地化某个静态按钮时，先用 `coverage-status --export-dir <DIR>` 导出，打开 `sugarcube_wiki_literal_review.json`。`pending_by_display_text` 按显示文字分组，每个位置附有 passage、目标及邻近原始 HTML，便于对照真实页面。

复制整个 `confirmation_template` 到项目内的 `translation_context/confirmed_wiki_literals.json`，然后把已核实的单个 `location` 对象追加到 `locations`。模板会带上当前已确认的位置。逐个核实同名按钮，保留对象里的 passage ID、原文标签、区间和完整链接 SHA-256。区间从去掉 UTF-8 BOM 后的整个 HTML 开头计数，以 Unicode 字符为单位，起点从零算，终点为开区间。给 `sugarcube.confirmed_wiki_literals_file` 填入该路径，再导出覆盖材料，按新候选 ID 核对试译范围并导入新的覆盖审阅。

标签变更仍只写标签本身，目标、setter 和相邻内容保留原字节。源 HTML SHA-256 或记录与原链接不符、清单格式错误、位置重复或冲突时，流程会拒绝整份清单。删除一条位置可撤销确认。增删确认后，旧覆盖审阅、冻结的 Sync 或 Gemini Batch 计划以及旧 `check` 均失效，`apply --force` 也必须通过门禁。原项目可继续留空该设置，已有覆盖审阅需要按更新后的分类重新导出核对。

#### 请求与运行设置

正文支持单行内多组边界明确、互不嵌套的 `//`、`''`、`__`、`==`、`^^` 或 `~~`，同一行可混用不同格式。单组格式包裹整行时译内部文字，句中使用时整句作为一个条目。普通正文里的引号和撇号，即使在 HTML 中写成实体，也可随译文自然调整。格式定界符、变量、模板引用及其他受保护实体须按原顺序保留。行首 `\>` 提示只提取后面的文字，原前缀和空白随源 HTML 保留。嵌套、未闭合、跨行及与 URL 斜杠有歧义的格式仍需人工复核。提取规则更新导致旧覆盖审阅或运行绑定失效时，重新导出并审阅覆盖清单，再创建 Sync 运行或生成 Batch 包。

目标 passage 在源故事中已知时，Wiki 链接可提取完整的静态引号字符串、含常见标点的纯正文，以及有明确自然语言说明的句尾括号标签。显式标签若也可能是求值表达式（例如裸单词 `Continue`、`East - West` 或 `routeName or "Ready"`），会留给覆盖审阅。已确认是固定文字的标签可在故事源中使用完整引号字符串，例如 `[["Continue"->Next]]`。原分隔符、目的地和 setter 随源 HTML 保留。`<<link>>` 支持紧贴宏名的引号标签、带转义引号的标签以及带单个变量目的地的字面标签。写回保留原外层引号和目的地。

`<<link>>` 外的 `<<replace>>…<</replace>>` 在宏边界明确时作为一个整体保留，周围的静态正文和选项仍可提取。覆盖报告标记保留块，导出保留块内的选择器及载荷原字节。缺失闭合或与其他宏交错时，整页仍列为不支持。

如果 `<<link>>` 内的 `<<replace>>` 使用单个静态 `#id`，其内容仅为一次对已知 passage 的字面 `<<include>>`，适配器可以保留无法定位的替换块，并继续提取周围的静态正文和选项。动态选择器、复杂载荷及运行时拼接的文案仍需复核。采用更新后的提取规则时，先重新生成并审阅覆盖清单，再创建新运行。

边界明确的 `<<switch>>` 支持提取 `<<case>>` 和末尾 `<<default>>` 中的正文与选项。同一个 `<<case>>` 可以列出多个匹配值。请求记录每个条目的互斥分支归属及先前匹配条件。导出保留选择表达式、匹配值、各宏标签和首个分支前的文字原字节。分支交错或宏边界不明确时，整页留给覆盖审阅。

新建运行默认按原始 HTML 的文件顺序切块（`sugarcube.request_grouping` 为 `file_order`），一个请求可以包含多个 passage。将该设置改为 `scene` 可使用场景分组。两种方式都会保留原文的条件分支、选项触发关系和有预算上限的只读参考。新请求将待译条目放在 `targets`，对应的 `occurrence_id` 是允许回传的目标。邻接文字和跳转预览放在只读区。已有运行续跑时使用保存的请求，缩小目标的子请求会将不再待译的原目标保留为只读参考。

请使用资源已内嵌的单文件导出。检查会拦截搬移后会失效的静态 HTML 和 CSS 相对资源路径，例如 `href="theme.css"`。运行前可以用 `doctor` 查看拦截原因。模型配置的 `context_budget_tokens` 限制每个请求的输入估算，请求还要在模型总窗口内留出输出空间。单条文本仍超限时，启动会在调用模型前报错。

首次启动前，预检会显示初始请求数、单次运行尝试上限、重试余量和时限。`sugarcube.max_total_attempts_per_run` 默认 100，初始请求、重试和拆分后发送的请求都占用额度。初始请求数超限时，预检和直接 `sync-start` 都会在发出请求前拦截，提示把配置至少设为初始请求数加 10%（向上取整）的值。刚好用满上限时，预检提示没有重试余量。

`sugarcube.max_elapsed_seconds` 默认 3600，从运行首次发送请求起按实际经过时间计时，暂停也会消耗时限。到期后停止派发新请求。两个预算均填写正整数，新建和派生运行保存当时的配置，续跑沿用原运行的预算。

在 `translator_config.json` 的 `sugarcube` 对象中填写 `"max_in_flight": 3`，即可让运行同时派发最多 3 个请求。此设置接收正整数，默认 1。预检的文本和 JSON（`run_budget.max_in_flight`）都会显示生效值。`sync-start` 与 `sync-derive` 为新运行保存当前并发上限，`sync-resume` 使用原运行已保存的上限。

生成请求使用项目的 `glossary_file`（默认项目内的 `glossary.json`）。只匹配当前批待译文本，命中的保留词和免译词先于既有译名填入只读术语区。可在 `sugarcube` 对象中填写 `"glossary_input_budget": 512`。默认 512 个输入估算单位，填 0 可关闭注入。术语需要空间时，先让出离待译目标最远的跨 passage 普通只读行，再考虑较远的同 passage 行。目标、引用、同动作或同分支证据和紧邻行受保护。预检的文本和 JSON（`glossary`）会报告命中、占用、让出的行和截断的术语。续跑使用已冻结的请求。派生时，能通过原有复用校验的译文继续复用，未解决目标使用派生时的术语表。

覆盖审阅通过后，可用 `sugarcube-keywords` 离线预筛术语。命令只扫描已审阅的可见条目，按不同 passage 数排序，保留条目 ID、passage 和少量原句证据。首版针对有大小写的原文做保守预筛，候选至少出现在两个 passage，单词还需要句中证据。候选默认待定。命令不需要 API Key，省略输出路径时会在当前项目的 `translation_context` 创建带时间戳的候选 JSONL。

```powershell
python gemini_translate_batch.py sugarcube-keywords --candidates-jsonl <NEW_CANDIDATES.jsonl>
python gemini_translate_batch.py sugarcube-keywords --codex-only --candidates-jsonl <NEW_CODEX_CANDIDATES.jsonl>
python gemini_translate_batch.py merge-keywords-to-glossary <CANDIDATES.jsonl>
```

交互式审定可填写译名、保留原文、跳过或维持待定。也可在 JSONL 里填写 `decision`（`translate`、`preserve`、`skip`、`pending`），翻译时同时填写 `suggested_target`，然后加 `--dry-run --yes` 查看合并预览。确认后去掉 `--dry-run` 写入并备份现有术语表。空译名维持待定，保留原文须明确选择。预览会用项目的 `sync.macro_setting_file` 提示冲突。

对于图鉴、词典等结构化条目，可在 `translator_config.json` 的 `sugarcube` 对象填写 `codex_index_passages`（索引 passage ID 或名称）和 `codex_entry_passages`（直接选定的条目 passage ID 或名称），再运行 `sugarcube-keywords --codex-only`；也可用可重复的 `--codex-index` / `--codex-entry` 在命令行临时指定范围。结构化导出只读取选定索引及其静态指向的条目和直接选定条目，保留单次出现的词头、独立条目标识（`entry_id`）、源位置、索引标签及释义中明示的别名关系与证据（`alias_relations`）。同名不同义条目按各自 `entry_id` 独立保留，不会自动跨条目合并，也不会向范围外扩散或自动推断隐含关系。无法静态定位的链接和导航标签不会产出候选；所有导出结果默认待定，审定表和合并预览会提示同名多条目冲突，沿用 `--dry-run` 预览与显式确认流程。

可通过 `sync.macro_setting_file` 提供项目级角色口吻、称呼和世界观设定，默认为项目内的 `macro_setting.md`。路径须解析到当前项目内。宏设定和术语共用装填顺序，分别有预算。宏设定使用 `sugarcube.macro_setting_input_budget`，默认每请求 512 个输入估算单位，填 0 可关闭。超出宏预算或装不进剩余窗口时整段跳过，预检报告原因、所需额度、实际占用及两项合计让位。已创建运行使用保存的设定，派生时未解决目标读取当前文件。

完成覆盖审阅和术语审定后，可以全程离线草拟、编辑和发布宏设定。默认从最多三个代表性 passage 提取审定称呼、口吻原句和明确陈述的世界观原句。世界观原句需结合剧情核对。可重复传入 `--passage ID_OR_NAME` 指定最多三个 passage。草稿默认保存在 `translation_context/sugarcube_macro_setting.draft.md`。也可给这三个命令传入相同的 `--draft`，在项目内另选 Markdown 草稿。

```powershell
python gemini_translate_batch.py sugarcube-macro-draft
python gemini_translate_batch.py sugarcube-macro-preview
python gemini_translate_batch.py sugarcube-macro-publish --review-sha256 <RECEIPT>
```

编辑草稿后运行预览，查看与当前文件的完整差异及使用翻译预检同一计量得出的估算单位。超额会显示所需、上限及超出量，并阻止发布。确认差异后，用预览给出的回执发布。草稿、目标文件或预算变化后须重新预览；发布时原文件会备份到同目录。运行完整 `translate-preflight` 可继续核对正式翻译请求中宏设定的装填情况。

SugarCube 的 Gemini Batch 先做离线预检和本地封包。下面三个命令无需 API Key。

```powershell
python gemini_translate_batch.py translate-preflight --strategy gemini_batch --output json
python gemini_translate_batch.py sugarcube-batch-build --output-dir <NEW_DIR>
python gemini_translate_batch.py sugarcube-batch-verify <NEW_DIR>/manifest.json
```

预检和封包都可加 `--profile <GEMINI_PROFILE_ID>`，省略时沿用项目 Batch 路由。分包命令使用 SugarCube 项目及其显式清单；`check` 和 `apply` 也接受该项目的耐久 Sync 运行。GUI 在「翻译」页的 Gemini Batch 模式及「诊断与运行日志」提供同一组操作。

`sugarcube.batch_max_requests` 和 `sugarcube.batch_max_enqueued_tokens` 默认分别为 600 和 10,000,000。预检按冻结输入估算每 2.4 个序列化字符为 1 个排队 token，实际以项目配额为准。费用区间用输入估算和冻结输出上限计算。分包沿用冻结请求顺序，保留原提示词、schema 和生成限制。旧包继续使用原提示词、请求键和目标集合验证与导入。构包需要已确认的覆盖审阅，清单记录源、范围、上下文指纹和分包摘要。源 HTML 或审阅范围改变后重新构包。

短按钮的译文同时出现显著扩张和段落句式时，`check` 会报告 `quality.choice.label_paragraph`。CLI 与工作台显示同一报警。默认允许审阅后写回，可把 `batch.quality_gate.rules.choice_label_paragraph` 设为 `blocker` 阻断正式导出。

若要把存档、读档、重启和侧栏无障碍标签等内置界面转为简体中文，将 `sugarcube.localize_builtin_ui` 设为 `true`（默认 `false`）。该选项支持官方标准的 SugarCube 2.37.3 Twine 2 导出，自定义或缺失的运行时会给出检查阻断原因。设置只在预览和独立译版中使用。变更设置后重新运行 `check`、核对浏览器预览，再执行 `apply`。原始 HTML 保持不变。 [SugarCube 2.37.3 官方发布](https://github.com/tmedwards/sugarcube-2/releases/tag/v2.37.3)

SugarCube Sync 和 Gemini Batch 的 `check` 会在质量报告中列出 `quality.sugarcube.body_mismatch`。规则只检查较长的有效正文，要求两处原文明显不同。完全相同的译文仍按跨页相邻同序或同页互斥分支判定。跨页近似译文还可由附近另一对同序匹配佐证，两组位置不能重叠。报告列出两处的 passage、行号、分支和对照原文。近似匹配另列对照译文、可见文字相似度及佐证 ID，供人工判断哪处需要订正。

近似检查按源文件顺序在前 128 个已校验位置内查找，忽略占位符和标点。仅比较原译文各不超过 1,024 字符、译文至少含 24 个字母或汉字的候选。两对译文的相似度均须达到 65%，其中一对至少达到 80%。重复模板、多重匹配、孤立交换或相距过远的错配可能无法报告，零报警不能证明语义正确。

该诊断始终作为报警，既有写回门禁照常生效。`check --output json` 的 `artifacts.quality_findings` 给出报告路径。

使用同一父清单逐包操作，编号从 1 开始。每个父任务允许一个活动分包。上包进入终态后可提交下一包。远端操作使用冻结 Gemini 配置的凭据，接续时应保留原上传凭据和包目录。

```powershell
python gemini_translate_batch.py submit <NEW_DIR>/manifest.json --part 1
python gemini_translate_batch.py status <NEW_DIR>/manifest.json --local
python gemini_translate_batch.py status <NEW_DIR>/manifest.json --part 1
python gemini_translate_batch.py download <NEW_DIR>/manifest.json --part 1
python gemini_translate_batch.py check <NEW_DIR>/manifest.json --output json
python gemini_translate_batch.py apply <NEW_DIR>/manifest.json
```

提交前复核源 HTML、覆盖审阅和全部分包摘要。回执丢失时，对同一包运行 `recover-submit <MANIFEST> --part N`。如果远端列表暂时看不到唯一匹配的任务，稍后重复恢复。查询确认已保存上传且尚未产生 job 时，才用 `submit <MANIFEST> --part N --resume` 继续。`status --local` 查看保存的进度，无需访问 Gemini。

下载会在包目录 `batch-state/` 保留原始 JSONL、摘要和各包 `unresolved.json`。即使远端显示成功，失败、缺失或不符合目标 ID 的请求仍会留在未解决清单。下载和入库可重复执行，已落库结果与用量按原请求去重。

中断后先查看 `status <PARENT> --local`，再用 `sugarcube-batch-collect <PARENT>` 恢复回执、轮询并回收已完成分包。取消、过期和失败的任务也会先尝试收回可下载结果。未到终态、网络暂时失败或建单结果未知时，继续查询或恢复回执。确认从未建单的分包可以用 `--skip-unsubmitted` 关闭，把这些目标留给补译。

```powershell
python gemini_translate_batch.py sugarcube-batch-collect <PARENT>
python gemini_translate_batch.py sugarcube-batch-retry <PARENT>
python gemini_translate_batch.py submit <RETRY_MANIFEST> --part 1
python gemini_translate_batch.py sugarcube-batch-collect <PARENT>
python gemini_translate_batch.py sugarcube-batch-sync <PARENT>
python gemini_translate_batch.py check <PARENT> --output json
python gemini_translate_batch.py apply <PARENT>
```

`sugarcube-batch-retry` 将当前缺口放进父任务目录里的小 Batch，使用最新术语和宏设定。命令返回子清单路径，逐包提交时使用它，收回结果时继续使用父清单。少量缺口可直接用 `sugarcube-batch-sync` 显式启动耐久 Sync，沿用项目并发、次数和时限设置。进程中断后重跑同一命令会续跑冻结队列。若结果未知，确认可能重复付费后可加 `--retry-unknown`。已接受的译文继续保留。

父任务覆盖完整后，`check` 生成绑定预览。打开预览核对后再执行 `apply`。写回门禁会再次验证源 HTML、结果和预览摘要，只生成 `sugarcube.output_html` 指定的独立 HTML。

```powershell
python gemini_translate_batch.py doctor
python gemini_translate_batch.py coverage-status --export-dir <COVERAGE_DIR>
python gemini_translate_batch.py coverage-review-import --file <REVIEW_JSON>
python gemini_translate_batch.py translate-preflight --strategy sync
python gemini_translate_batch.py sync-start
python gemini_translate_batch.py check <RUN>
python gemini_translate_batch.py apply <RUN>
```

完成覆盖审阅后再导入相应 JSON。运行与检查产物保存在项目的 `logs/sync_runs/`。检查通过后，打开返回的 HTML 预览，核对正文、选项和状态差分，再执行 `apply`。检查清单绑定结果、源快照、译版预览和输出路径。结构阻断、配置为阻断的质量问题或绑定对象发生变化时，写回停止。输出经过原子落盘，重复应用会复核已写出的 HTML。

#### 定点订正已入库译文

这组离线命令可使用耐久 Sync 运行 ID、运行目录或 SugarCube Batch 父清单。查询可以组合精确的 passage 名称或 ID、`candidate_id`、原文子串和当前译文子串。结果按源 HTML 中的位置排列，JSON 还返回每条译文的修订历史。

```powershell
python gemini_translate_batch.py sugarcube-query <RUN_OR_PARENT> --passage "Canal Crossing" --source-contains "ferry" --output json
python gemini_translate_batch.py sugarcube-query <RUN_OR_PARENT> --translation-contains "渡船"
python gemini_translate_batch.py sugarcube-revise <RUN_OR_PARENT> --candidate-id <ID> --translated-text "渡船即将启航。" --reason "统一用语" --dry-run
python gemini_translate_batch.py sugarcube-revise <RUN_OR_PARENT> --patch corrections.json
python gemini_translate_batch.py check <RUN_OR_PARENT> --output json
python gemini_translate_batch.py apply <RUN_OR_PARENT>
```

同一条单项命令去掉 `--dry-run` 即可保存。补丁使用 UTF-8 JSON 数组或每行一个对象的 JSONL。每条填写 `candidate_id` 和 `translated_text`，也可附上 `reason`。补丁可先加 `--dry-run` 预览，`--output-file` 必须指向与补丁不同的文件。同一对象出现重复字段，或任一 ID 无效、重复、未译或在范围外时，整批拒绝。修订历史记录修改前后的译文、人工来源、原因与时间。要恢复旧译文，把历史中的旧文本作为一次新修订提交。

保存实际变更后，旧检查和它绑定的 HTML 预览立即失效，`apply --force` 也会被拦下。重新运行 `check` 进行完整的结构和机械质量校验，确认 `writeback_gate.decision` 为 `allow` 后，打开新预览核对改动，再执行 `apply`。已有正式译版时，先将 `sugarcube.output_html` 改为项目内尚未使用的文件名，再执行检查和导出。原始 HTML、已存在的译版和提供商入库记录均受保留。定点订正入口目前仅提供 Core 和 CLI。

如果进程中断且运行仍可恢复，使用 `sync-resume <RUN>`。次数或时限耗尽后，通过 `sync-status <RUN>` 确认运行已结束，调整预算，再用 `sync-derive <RUN>` 派生。保持源 HTML、覆盖审阅范围、请求分组和模型配置一致。相同冻结请求内经复核的已接受译文会复用，模型只接收剩余目标。最终对收齐全量结果的派生运行执行 `check`、审阅绑定预览、再 `apply`。单条结构失败也可使用这一流程补译。 [适配方案](plans/twine-sugarcube-adapter.md)

## 旧版兼容入口（gemini_translate.py）

### 1. 生成预览

> 迁移期说明：新 GUI 任务与需要恢复/取消/机器输出的场景应使用上面的耐久入口
> （`sync-start` → `check <RUN>`）。下面保留 `gemini_translate.py` 兼容入口的行为说明，
> 它不持久化可恢复 run。

```powershell
python gemini_translate.py
```

命令会扫描当前项目的待译项、调用同步模型，并在 `logs/sync_runs/<run>/` 生成：

- `manifest.json`：绑定当前项目、TL 目录、源文件快照、预览制品哈希和 adapter 写回计划；
- `preview.diff`：供人工逐项审查的差异；
- 预览候选文件与只读 coverage 证据。

manifest 同时记录本次运行的局部上下文、macro 与术语命中诊断（见[局部上下文、Macro 与术语命中](#局部上下文macro-与术语命中)），用于复现和解释每个请求的上下文构造。

默认命令不会修改 `.rpy`，终端会打印本次 manifest 和 diff 的绝对路径。若模型结果合同仍有未解决项，或部分文件未通过 adapter 写回计划校验，运行结果会标为 `partial`；无效项不会进入可写回预览，已经通过合同与 adapter 校验的项仍会保留。

同步预览只对通过结构校验的候选运行机械质量规则，并在包目录生成与 Batch 一致的 `quality_findings.jsonl`。manifest 的 `summary.quality_gate` 记录质量门禁摘要，顶层持久化 finding 路径、规则版本、策略 digest 与 glossary 内容 digest；这些字段进入预览指纹，质量规则/策略或 glossary 变化会使旧预览在 `--apply` 时拒绝写回。普通 `warning` 不阻止同步写回，但项目配置为 `blocker` 的规则会像 Batch 一样阻止 `--apply`；正式交付前仍须按报告逐条复核。

只有明确需要运行配置中的 prepare 步骤时才使用：

```powershell
python gemini_translate.py --prepare
```

`translator_config.json` 的 prepare 自定义命令属于可执行本地配置；不要对来源不明的配置使用 `--prepare`。

### 2. 审查预览

写回前至少确认：

- `preview.diff` 中的原文、译文、占位符、Ren'Py 标签和说话人均正确；
- manifest 属于当前项目和本次运行，不是其他游戏或旧任务；
- 没有未理解的 `preview_failures`；
- 译文已经过必要的术语、语气和机械质量检查。

同步预览通过结构校验也不代表内容质量合格。与 Batch 的 `writeback_gate=allow` 一样，结构安全和翻译质量是两件事。

### 3. 显式写回

```powershell
python gemini_translate.py --apply logs/sync_runs/<run>/manifest.json
```

`--apply` 不会重新调用模型。写回前会重新核对当前项目、TL 目录、TranslationPlan 指纹/request IDs、plan 的逐文件 source digest、每个源文件快照、预览制品哈希、质量 finding 报告哈希和 adapter 计划；项目切换、源文件变化、plan/预览制品被修改或质量规则/策略版本变化都会阻止写回。当前生产 Sync 路径只注册 Ren'Py adapter；公共 `WritebackPlan` 合同会稳定序列化 `engine` 与 `adapter_version`，apply 会逐文件、逐字段与 TranslationPlan source identity 对照，错误仅报告这些非敏感标识的 expected/actual。遇到阻断时不要强行复用旧 manifest，应基于当前文件重新生成并审查预览。没有 `translation_plan` 字段的旧 preview manifest 继续走 legacy 校验路径，并在 CLI/GUI 明确提示：旧 source/artifact/quality/adapter 校验仍生效，但缺少新的 plan/request freshness 绑定。

`--prepare` 与 `--apply` 不能同时使用。旧的 `gemini_translate.py` 预览入口仍面向人类阅读；需要稳定机器合同或断点恢复时使用上面的耐久 `sync-*` 命令。

## Gemini 与 LiteLLM 数据边界

- **Gemini 同步**：本工具从本机通过 Google `google-genai` SDK 直接调用 Gemini API。本项目没有自建中转服务，也不会上传整个 `api_keys.json` 文件；但 API 调用必然会把认证信息发送到 Google，并把待译文本、提示词以及当前 Sync 已启用的 glossary、macro、RAG、Source Index 或 Published Project Analysis 上下文发送给 Gemini。Embedding 可显式选择 Gemini 或 OpenAI-compatible/LiteLLM 后端；没有 Gemini Key 时，只要配置了其它有效 Embedding backend，同步 RAG / Source Index 仍可工作。
- **LiteLLM 同步**：本工具从本机调用 LiteLLM Python SDK，再按所选 Provider / API Base 访问供应商。本项目不提供自建 LiteLLM 代理；待译文本、提示词和必要上下文会发送到所选供应商。凭据保存在操作系统凭据管理器或环境变量中，不写入 `translator_config.json`。
- **本地产物**：manifest、diff、模型结果摘要、用量账本与日志保存在本机；它们可能包含私有游戏文本，不应提交到公开仓库或发给无权访问者。

免费与付费服务的数据使用、日志、训练和保留政策可能不同，也可能随供应商更新。处理敏感、保密或无权发送的游戏文本前，应先核对所用账号层级和供应商当前条款；Gemini 可参考 [Additional Terms](https://ai.google.dev/gemini-api/terms) 与 [Data Logging and Sharing](https://ai.google.dev/gemini-api/docs/logs-policy)，LiteLLM 则以实际 Provider 的政策为准。

## 与 Batch 的关键差异

| 维度 | 同步 CLI | Gemini Batch |
|---|---|---|
| 调用方式 | 进程内逐批即时请求 | 远程异步 job |
| 默认写回 | 只生成 preview，显式 `--apply` | `download -> check -> apply` |
| 安全合同 | sync manifest + 源快照 + 制品哈希 + adapter 计划 | manifest/results identity + 最近一次 `writeback_gate=allow` + 写回前复核 |
| 状态恢复 | 旧入口复用 preview；耐久入口提供 通用的 `sync-resume/status/cancel/derive`，直启 MV 另有 `sync-pause` | `status` / `download` / submit recovery / retry package |
| 机器输出 | 耐久 `sync-*` 支持版本化 JSON；旧入口为文本 | 核心命令支持版本化 JSON envelope |
| 费用语义 | 供应商同步计费，无 Batch 折扣 | Gemini Batch 定价；提交前可 `estimate-cost` |

两条路径都不能代替完整游戏 QA。写回后仍应运行 Ren'Py lint、机械质量检查，并进行人工/LLM 语义审校。


## 结构保护

新建翻译请求默认保护引擎结构 token，恢复后再校验；CLI 与 GUI 使用相同实现和诊断。旧请求不补造映射，结构失败不能绕过写回门禁。规则、制品追溯与兼容边界见[结构 token 保护说明](structure_protection.md)。
