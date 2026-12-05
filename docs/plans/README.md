# 当前工作与技术合同

这里只维护当前工作、仍有效的工程合同和复现工具。日常操作从[文档地图](../README.md)开始；
已收口的实验、旧路线研究和历次盘点统一查[历史资料](../archive/README.md)。

下列任务沿用 **2026-10-27，`main@30fe96d`** 的盘点，并补入 **2026-11-29，`main@1d1056f`** 的 #581 验收记录。
合并工程、离线检查、语义审阅和原生游戏验收分别判断。

## 当前工作

| 跟踪 | 已有基础与剩余工作 |
| --- | --- |
| [#581 同步任务管理](https://github.com/hu-border-collie/renpy-translation-lab/issues/581) | 终审、项目分析、订正、修补及翻译恢复已分批交付。部分向量任务仍缺派发后结果未知的保护。见[同步任务恢复验收](#581-同步任务恢复验收)。 |
| [#567 MV 与 Komorebi 交付](https://github.com/hu-border-collie/renpy-translation-lab/issues/567) | A1–A3、A4 离线增量及限定显示字段／预处理已由 #568、#571、#573–#576 合并；产品路线及新增 Batch 合同见[MV Batch / 耐久 Sync](../rpgmaker_mv_sync.md)。原生补证、完整章节与全游戏交付仍未验收。 |
| [#565 Komorebi 调查](https://github.com/hu-border-collie/renpy-translation-lab/issues/565) | 离线调查与独立 101＋7 试点已交付；原生可达、显示、存读档和验收回填待完成。core 版本声明冲突继续保留，以实际材料摘要固定窗口。 |
| [#272 引擎研究与选型](https://github.com/hu-border-collie/renpy-translation-lab/issues/272) | 具体 MV 实施已归 #567；研究收口与线上选型回填仍待处理。其他引擎没有全量重查，不按旧评级自动立项。 |
| [#147 Story Graph 试点](https://github.com/hu-border-collie/renpy-translation-lab/issues/147) | 保持低优先级。出现现有 glossary／原文索引难解决的关系、称呼或口吻问题后，再做最小确认图谱对照；不是 #567 的前置。 |

当前交付的材料：

- [#565 调查](issue-565-komorebi-survey-2026-10-23.md)及[脱敏元数据](issue-565-materials/README.md)：已合并的离线范围与独立清单。
- [#567 A4 离线试点](issue-567-a4-offline-pilot-2026-10-25.md)：101＋7 真实结果、Agent 审阅和安全写回；原生部分后置。
- [#567 B0 范围盘点](issue-567-b0-scope-audit-2026-10-25.md)及[材料说明](issue-567-b0-materials/README.md)：只读范围与脱敏汇总；C0 为候选范围，发行与完整章节分母尚未验收。

### #581 同步任务恢复验收

基线为 2026-11-29 的 [`main@1d1056f`](https://github.com/hu-border-collie/renpy-translation-lab/commit/1d1056ffe3eb076d844e7df24396e55b3ba5cd04)，包含 PR #611。下表依据已合并代码和仓库离线回归记录恢复边界。已保存的响应、通过校验的结果、正式发布的产物和获准写回的脚本各有独立条件。真实供应商和游戏验收留在各自任务中。

#### 各入口的恢复范围

| 入口及归属 | 已验证的行为与依据 | 待验收或保留的边界 |
| --- | --- | --- |
| 耐久 `sync-start`／`sync-resume`，复用 #347 | Ren’Py 续跑沿用冻结请求、检索参考和材料绑定，已提交的成功结果可跨进程复用。MV 已审阅范围复用耐久执行器和双快照写回校验。 [PR #603](https://github.com/hu-border-collie/renpy-translation-lab/pull/603) · [PR #573](https://github.com/hu-border-collie/renpy-translation-lab/pull/573) · [执行器中断回归](../../tests/execution/test_durable_sync_subprocess_recovery.py) · [Sync 流程回归](../../tests/execution/test_durable_sync_workflow.py) | 通用任务身份、存储协议和故障注入合同仍待从翻译计划及译文条目中抽出。 |
| Ren’Py `sync-start` 计划检索，已接入 | 首次建计划的检索响应与用量在校验前保存。强制退出后可离线重放，旧版仅保存的向量可继续用。没有保存响应的已派发请求须用匹配的确认令牌重试。 [PR #604](https://github.com/hu-border-collie/renpy-translation-lab/pull/604) · [PR #609](https://github.com/hu-border-collie/renpy-translation-lab/pull/609) · [查询恢复回归](../../tests/execution/test_durable_sync_workflow.py) | 此证据覆盖耐久 `sync-start` 的 Ren’Py 查询。Batch 建包仍通过常规查询接口调用 embedding。 [Batch 查询入口](../../gemini_translate_batch.py) |
| Ren’Py 同步 RAG 历史库，部分接入 | 写回后按批保存向量。已保存响应和用量可离线重放，无效批次保留回执。历史库更新未完成时，`apply <RUN>` 只续接待处理的历史库工作，已写回脚本保持原样。 [PR #599](https://github.com/hu-border-collie/renpy-translation-lab/pull/599) · [PR #611](https://github.com/hu-border-collie/renpy-translation-lab/pull/611) · [恢复合同](../sync_workflow.md#耐久-sync可恢复-cli) · [写回与历史库回归](../../tests/execution/test_durable_sync_workflow.py) | 派发时尚未持久记录尝试。若进程在保存响应前退出，下一次更新可能重发该批次。 |
| Ren’Py Batch 历史库，部分接入 | 已校验的批次向量从检查点恢复，后续批次中断时保留原有正式历史库。 [PR #601](https://github.com/hu-border-collie/renpy-translation-lab/pull/601) · [Batch RAG 回归](../../tests/cli/test_batch_rag.py) | 校验前的响应和用量、派发记录与结果未知的重试确认仍待接入。 |
| Ren’Py 原文索引，复用正式库中的向量 | `bootstrap-source-index` 按批入库。再次构建按原文及 embedding 元数据复用匹配向量。 [PR #66](https://github.com/hu-border-collie/renpy-translation-lab/pull/66) · [索引回归](../../tests/context_engine/test_source_index.py) | 该入口仍通过正式库逐批保存校验结果。独立响应检查点及整库发布边界仍待验收。 |
| MV 原文索引／已审阅历史库，部分接入 | 保存校验通过的批次。后续批次中断后可继续，核对材料、范围、审阅输入和模型，完整构建后才标 `ready`。 [PR #576](https://github.com/hu-border-collie/renpy-translation-lab/pull/576) · [MV 预处理回归](../../tests/execution/test_mv_preprocessing.py) | 仍需校验前保存响应和用量，并覆盖结果未知的重试确认。MV 历史库由显式审阅语料预建。 [MV 工作流](../rpgmaker_mv_sync.md) |
| `sync-keywords`，部分接入公共检查点 | Ren’Py 和 MV 同步提取可按请求保存并恢复响应。中断在已派发但未保存响应时，须确认后再重发相应请求。 [PR #591](https://github.com/hu-border-collie/renpy-translation-lab/pull/591) · [PR #602](https://github.com/hu-border-collie/renpy-translation-lab/pull/602) · [关键词续跑回归](../../tests/cli/test_sync_keyword_resume.py) | 关键词保有自己的打包、修补轮次和进度规则。早期没有检查点的任务缺少可恢复响应。 |
| Ren’Py 同步终审，已交付结果恢复 | 保存待发布响应后再汇总单元和 findings。进程在两类产物写入之间退出，下一次可从本地恢复 finding。 [PR #598](https://github.com/hu-border-collie/renpy-translation-lab/pull/598) · [终审发布回归](../../tests/quality_review/test_final_review_sync.py) | 使用终审自己的 campaign 检查点。派发前记录和结果未知时的重试确认仍待接入。 |
| 项目分析同步生成，已交付草稿恢复 | 已保存的生成响应按请求重放，草稿写盘失败可本地重建。用量可按稳定回执去重，正式发布继续由审阅流程控制。 [PR #600](https://github.com/hu-border-collie/renpy-translation-lab/pull/600) · [分析恢复回归](../../tests/quality_review/test_project_analysis_llm.py) | 使用分析自己的请求和草稿检查点。派发后尚无本地响应的窗口仍待接入结果未知保护。 |
| Ren’Py `sync-revisions`，已接入公共检查点 | 冻结请求及材料，重放校验前保存的响应并本地重建预览。已派发但未保存响应时须显式确认重试。 [PR #602](https://github.com/hu-border-collie/renpy-translation-lab/pull/602) · [同步订正续跑回归](../../tests/cli/test_sync_revision_resume.py) | 仍需把已有订正用量、进度和兼容性证据纳入通用验收。 |
| Ren’Py `repair`，已接入公共检查点 | 可冻结修补报告、路由和写回前内容，重放已保存响应并恢复中断的多文件发布。结果未知时须显式确认重试。 [PR #605](https://github.com/hu-border-collie/renpy-translation-lab/pull/605) · [修补发布回归](../../tests/cli/test_repair_resume.py) | 恢复使用原修补任务与写回日志，通用任务状态仍待收口。 |
| 旧 `gemini_translate.py`，保留兼容 | 可生成或应用原有的同步预览。需要断点续跑时使用耐久 `sync-*` 入口。 [兼容入口说明](../sync_workflow.md#1-生成预览) | 旧入口无通用任务恢复。 |
| `compare-variants`、`probe`、`profiles-probe`，暂缓接入 | 分别用于对照实验、抽样请求冒烟和模型能力探测。复用各自的抽样、参数或诊断合同。 [A/B 与 probe](../gui_workbench.md#翻译-ab-对比) · [模型探测代码](../../providers/model_capability_probe.py) | 这些入口按单次诊断使用。若出现需要续跑的批量诊断，再为该入口确定恢复范围。 |
| 关系分析，复用向量缓存 | 按模型、维度、任务类型和输入复用磁盘缓存，已有使用缓存而不加载供应商客户端的回归。 [缓存实现](../../relation_analyzer/common.py) · [关系分析回归](../../tests/relation_analyzer/test_relation_analyzer.py) | 当前证据仅覆盖向量缓存，整次分析任务的状态和产物恢复仍待评估。 |

#### 对照 #581 的 15 个条目

| Issue 条目 | 状态与剩余验收 |
| --- | --- |
| 实施 · 通用内核、存储协议和故障注入夹具 | **部分完成。** `SyncResponseCheckpoint` 和耐久执行器已有复用点。通用 task/run/unit/request/attempt 协议、统一测试夹具和非翻译调用方迁移待补。 [响应检查点](../../execution/sync_response_checkpoint.py) · [耐久执行器](../../execution/durable_sync_executor.py) |
| 实施 · 终审一致性、Ren’Py RAG、项目分析即时保存 | **部分完成。** 终审和分析已保存响应，Ren’Py 同步 RAG 已保存批次响应。Ren’Py Batch 历史库仍只保存校验通过的向量。 |
| 实施 · 关键词、向量、分析、终审、订正接入公共机制 | **部分完成。** 关键词和订正复用公共检查点。向量、分析和终审仍有各自的存储及发布路径，需核对通用生命周期的覆盖。 |
| 实施 · 兼容现有向量和关键词检查点 | **部分完成。** 向量批次有匹配与损坏后复用回归，计划查询兼容旧向量记录，关键词支持已有请求记录。迁移到通用层后的兼容性仍待复测。 [向量检查点回归](../../tests/context_engine/test_embedding_checkpoint.py) · [关键词检查点回归](../../tests/execution/test_keyword_checkpoint.py) |
| 实施 · 登记兼容入口、修补、查询及诊断的接入边界 | **范围已登记。** 上表覆盖旧同步 CLI、repair、计划查询、A/B、probe、模型探测和关系分析缓存，兼容入口及诊断按表中范围验收。 |
| 实施 · CLI／GUI、帮助、文案、文档和测试 | **部分完成。** 已交付入口有各自的使用及恢复说明。统一公开进度、恢复动作和失败语义后，需逐入口对照验证。 [CLI 快速开始](../quickstart_agent.md) · [工作台](../gui_workbench.md) |
| 验收 · 中断后只调用仍缺且允许执行的请求，用量去重 | **部分完成。** 耐久翻译、关键词、订正、修补和计划查询已有相关续跑回归，项目分析已有稳定用量回执。剩余向量入口需要补齐结果未知保护和用量去重证据。 |
| 验收 · 派发前、无响应、未校验、校验后、多文件发布断点 | **部分完成。** 耐久执行器、查询、写回后 RAG 更新、终审和修补已有真实子进程中断回归。其余入口仍需按各自派发与发布边界补证。 |
| 验收 · 终审 finding 写盘中断后可恢复 | **已验证。** PR #598 的子进程在产物写入之间退出。续跑使用本地响应恢复 finding，避免静默跳过。 |
| 验收 · RAG 与分析保留先前结果，发布状态真实 | **部分完成。** 同步／Batch 历史库、MV 预建和项目分析已有中断恢复证据。Ren’Py 原文索引仍按批写入正式库，整库发布的目标边界待定。 |
| 验收 · 无效响应可重放，发布失败可离线重建 | **部分完成。** 查询、同步 RAG、订正和修补覆盖保存后校验，终审和分析覆盖离线恢复发布。Batch 历史库及 MV 向量任务的无效响应仍待保存。 |
| 验收 · 绑定漂移、制品损坏及缺失 | **部分完成。** 翻译、查询、订正、修补和 MV 预建已有输入变化或检查点损坏的局部回归。各入口的绑定字段及拒绝／迁移行为仍需统一核对。 |
| 验收 · 结果未知默认不重发，重试预算、取消、并发和用量 | **部分完成。** 耐久执行器已有预算、租约与取消竞态回归。计划查询、订正和修补有各自确认机制。同步 RAG、Batch 历史库、MV 预建、终审和分析仍有派发后无本地响应的缺口。 [执行器回归](../../tests/execution/test_durable_sync_executor.py) · [运行存储回归](../../tests/execution/test_sync_run_store.py) |
| 验收 · 旧 run／检查点兼容与写回安全 | **部分完成。** 已有计划查询和向量检查点兼容证据，耐久写回继续核对 `check`、绑定预览和快照。通用层迁移后需重跑兼容及写回验收。 [Ren’Py 写回回归](../../tests/execution/test_durable_sync_workflow.py) · [MV 写回回归](../../tests/execution/test_mv_durable_sync.py) |
| 验收 · CLI／GUI 一致，范围矩阵有实现与验证证据 | **部分完成。** 入口范围及当前证据已记录，仍需统一已保存、已校验、结果未知及已发布的计数和恢复动作，再按入口复核。 |

优先补 **Ren’Py 同步 RAG 的结果未知保护**。先持久记录派发，再调用供应商。强制退出在派发之后、回执写盘之前时，重复 `apply <RUN>` 应报告该批结果未知，并在用户确认可能重复计费前阻止重发。验收同时覆盖已有回执离线重放、仅重试确认的批次、历史库发布，以及已写回脚本保持原样。

## 本地设计方案

| 方案 | 状态与实施顺序 |
| --- | --- |
| [GUI 进度展示统一方案](gui-progress-unification.md) | P0（合同与共用渲染）、P1（翻译主流程）与 P2（批量远端等待、订正/终审、项目分析、SDK/项目扫描/字体/扩展/LiteLLM 安装等全部 7 处控件入口）均已实现。 |
| [GUI Fluent Design 外观改造方案](gui-fluent-redesign.md) | P0（#608 清理硬编码色值）、P1（#610 Fluent 2 token 与标题栏）、P2（#614/#615/#619 NavigationView 侧栏导航与图标）、P3（#638 InfoBar、写回检查呈现、Toast flyout、WizardTimeline 与细进度条）与 P4（#639 `gui.accent`、#640 页面进入动效、Windows 11 可选 Mica 背景 `gui.backdrop`）已全部实现。 |
| [Twine SugarCube 引擎适配方案](twine-sugarcube-adapter.md) | 2.37.3 支持离线适配、请求规划、耐久 Sync 和 Gemini Batch。逐位置确认的配置、覆盖审阅和撤销行为见 [Wiki 标签确认](../sync_workflow.md#逐位置确认-wiki-标签)。 |

## 已重评的旧建议

原 11 类宏观建议已重新取舍：8 类撤出独立待办，仅以下 3 类条件保留。
详细依据和当时的验证记录见[10-27 重评记录](../archive/audits/plan_inventory_2026-10-27.md#3-原-11-类建议的实质重评)。

| 条件候选 | 再立项需要的证据 |
| --- | --- |
| 字体检查的引擎对应接入 | 先证明可复用检查能减少实际人工工作，并冻结静态检查的支持／未知边界；Ren'Py spike 不直接等于 MV 接入。 |
| 撤销成功写回 | 出现独立副本和现有事务恢复无法满足的真实撤销需求，再定义持久备份、外部编辑冲突与后续状态。 |
| RAG 热点优化 | 当前真实任务的性能剖析表明检索或持久化成本显著；不以旧合成基准直接换库。 |

场景窗口、术语审核合并、结构保护、退出协调、请求隔离和多轮实验已有交付。
工作包 GUI、固定自动流水线与额外执行路线不作为默认欠项。
Translator++ 生产 bridge、OpenRouter Batch、终审 Agent Loop 保持暂缓；结论与失败记录见[归档实验](../archive/README.md#已收口实验)。

## 技术合同

这些路径供实现和测试持续引用，保留稳定。历史设计中的 target 或阶段顺序不代替现行操作手册。

| 合同 | 用途与现行入口 |
| --- | --- |
| [Engine Adapter P0](engine_adapter_contract.md) | occurrence、coverage、版本与写回基础合同；当前支持范围见[Engine Adapter](../engine_adapter.md)。 |
| [#202 Settings](issue-202-settings-page-contract.md) | 页面、coordinator 与宿主写盘所有权；当前分层见[架构](../architecture.md)。 |
| [#347 → #348 交接](issue-347-to-348-handoff.md) | 耐久执行器接缝与职责；操作见[Sync 工作流](../sync_workflow.md)。 |
| [#348 Model Routing](issue-348-model-routing-config-contract.md) | 配置、兼容和迁移事务；操作见[模型配置迁移](../model_config_migration.md)。 |
| [#422 apply／export](issue-422-p2-apply-export-contract.md) | 双写事务、回执与恢复；操作见[Batch 工作流](../batch_workflows.md)。 |
| [#427 普通审校](issue-427-review-index-contract.md) | index、决定、提案与 needs_recheck；操作见[GUI 工作台](../gui_workbench.md)。 |
| [#431 S1 直连](issue-431-openai-compatible-contract.md) | 连接、凭据和结构化生成合同。 |
| [#431 S2 目录／诊断](issue-431-openai-compatible-s2-contract.md) | 目录失败、诊断机器码、脱敏和取消。 |
| [#431 S3 Sync 终审](issue-431-final-review-sync-contract.md) | Sync 终审分流与 legacy Batch 默认。 |
| [#488 预检](issue-488-preflight-summary-contract.md) | freshness、unknown 和派发前摘要；操作见[Batch 工作流](../batch_workflows.md)。 |

公共 JSON 的 schema 2、独立源／目标和数组路径已交付；详见[核心 API](../engine_adapter.md#source-json-writeback-p1)及[原创夹具](../../tests/fixtures/source_json_writeback/README.md)。

## 复现与维护参考

| 文档 | 保留原因 |
| --- | --- |
| [字体覆盖只读工具](renpy_font_coverage_spike.md) | 已交付 API／脚本的支持范围、reason code 与 fixture；不代表游戏显示验收。 |
| [coverage block 归因](renpy_coverage_block_attribution.md) | 原创归因工具和已修问题的复现；#470 真实归因已完成，精确引擎语义 unknown 仍保留。 |
| [质量校准手册](issue-364-calibration-runbook.md)与[历史基线](quality_calibration_baseline.md) | 测试夹具和校准脚本仍引用；数据保持旧白名单口径，当前策略见[Batch 工作流](../batch_workflows.md)。 |
| [维护路线](maintainability_roadmap.md) | 保留已完成的两轮范围及停止条件；后续只按具体问题选择切片。 |
| [#509 原创材料](issue-509-materials/README.md) | 冻结实验输入和字节摘要保留原路径；结果已转入[往返实验记录](../archive/experiments/issue-509-translatorpp-roundtrip-2026-10-21.md)。 |

更新功能时修改现有手册；更新任务状态时修改本页。新合同或有独立数据的实验才单列文稿，
日常讨论、状态补记和阶段汇报优先并入既有条目；已收口快照转入[归档索引](../archive/README.md)。
